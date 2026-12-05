"""HAF-style hierarchical action flow extension for LeRobot SmolVLA."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
)
from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


ACTION_DIM = 20
MAX_ACTION_DIM = 32
NUM_STAGES = 3

ARCH_CHOICES = ("single", "haf", "haf_full", "haf_nocache")
CROSS_STAGE_ATTN_CHOICES = ("full", "causal")
TIME_SAMPLING_CHOICES = ("independent", "shared")
STAGE_LOSS_REDUCTION_CHOICES = ("mean", "sum")

# Physical action layout inside the 20D target:
# left: pos 0..2, rot 3..8, grip 9; right: pos 10..12, rot 13..18, grip 19.
# Indices 20..31 are unused projection padding and remain zero in all staged models.
STAGE_ACTIVE_INDICES: dict[str, tuple[tuple[int, ...], ...]] = {
    "haf": (
        (0, 1, 2, 10, 11, 12),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18),
        tuple(range(ACTION_DIM)),
    ),
    "haf_full": (
        tuple(range(ACTION_DIM)),
        tuple(range(ACTION_DIM)),
        tuple(range(ACTION_DIM)),
    ),
    "haf_nocache": (
        (0, 1, 2, 10, 11, 12),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18),
        tuple(range(ACTION_DIM)),
    ),
}

# Non-overlapping newly introduced physical channels at each stage (for diagnostics and 1:1:1 reweighting).
NEW_STAGE_INDICES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 10, 11, 12),
    (3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18),
    (9, 19),
)


def use_stage_cache_for_arch(arch: str) -> bool:
    if arch not in ARCH_CHOICES or arch == "single":
        raise ValueError(f"Expected staged architecture in {ARCH_CHOICES[1:]}, got {arch!r}")
    return arch != "haf_nocache"


def build_stage_masks(arch: str, max_action_dim: int = MAX_ACTION_DIM) -> Tensor:
    """Return float32 mask tensor of shape (3, max_action_dim) with extra dims 20..31 zeroed."""
    if arch not in STAGE_ACTIVE_INDICES:
        raise ValueError(f"Unknown staged architecture {arch!r}")
    masks = torch.zeros((NUM_STAGES, max_action_dim), dtype=torch.float32)
    for stage_idx, indices in enumerate(STAGE_ACTIVE_INDICES[arch]):
        masks[stage_idx, list(indices)] = 1.0
    return masks


def build_channel_weights(arch: str, channel_reweight: bool) -> Tensor:
    """Return (3, ACTION_DIM) loss weights per stage.

    When channel_reweight is True for cumulative masks, active XYZ dims get 1/3,
    rot dims get 1/2, and gripper dims get 1.0 so total updates across 3 stages are 1:1:1.
    Inactive coordinates retain weight 1.0 (zero-velocity supervision).
    """
    weights = torch.ones((NUM_STAGES, ACTION_DIM), dtype=torch.float32)
    if not channel_reweight:
        return weights
    active = build_stage_masks(arch)[:, :ACTION_DIM]
    counts = active.sum(dim=0).clamp(min=1.0)
    return torch.where(active > 0, 1.0 / counts[None, :], weights)


class HAFVLAFlowMatching(VLAFlowMatching):
    """Cumulative multi-stage flow-matching action expert with cross-stage KV caching."""

    def __init__(
        self,
        config,
        *,
        arch: str = "haf",
        init_seed: int = 17,
        cross_stage_attn: str = "full",
        stage_heads: bool = False,
        rtc_processor=None,
        _skip_base_init: bool = False,
    ):
        if _skip_base_init:
            nn.Module.__init__(self)
            return
        if cross_stage_attn not in CROSS_STAGE_ATTN_CHOICES:
            raise ValueError(f"Unsupported cross_stage_attn={cross_stage_attn!r}")
        super().__init__(config, rtc_processor=rtc_processor)
        self.haf_arch = arch
        self.use_stage_cache = use_stage_cache_for_arch(arch)
        self.cross_stage_attn = cross_stage_attn
        self.stage_heads = bool(stage_heads)
        self._configure_stage_modules(init_seed=init_seed)

    def _configure_stage_modules(self, *, init_seed: int) -> None:
        expert_dim = self.vlm_with_expert.expert_hidden_size
        self.stage_emb = nn.Embedding(NUM_STAGES, expert_dim)
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        with torch.no_grad():
            self.stage_emb.weight.copy_(
                0.01 * torch.randn(self.stage_emb.weight.shape, generator=gen, dtype=torch.float32)
            )
        self.stage_emb.weight.requires_grad = True
        self.register_buffer(
            "stage_masks",
            build_stage_masks(self.haf_arch, self.config.max_action_dim),
            persistent=False,
        )
        if self.stage_heads:
            for p in self.action_out_proj.parameters():
                p.requires_grad = False
            self.stage_out_proj = nn.ModuleList([copy.deepcopy(self.action_out_proj) for _ in range(NUM_STAGES)])
            for head in self.stage_out_proj:
                for p in head.parameters():
                    p.requires_grad = True
            self.stage_layer_emb = nn.Parameter(
                torch.zeros((self.vlm_with_expert.num_vlm_layers, NUM_STAGES, expert_dim), dtype=torch.float32)
            )
            self.stage_layer_emb.requires_grad = True

    def project_stage_output(self, suffix_out: Tensor, stage_idx: int) -> Tensor:
        out_f32 = suffix_out.to(dtype=torch.float32)
        if self.stage_heads:
            return self.stage_out_proj[stage_idx](out_f32)
        return self.action_out_proj(out_f32)

    @classmethod
    def from_vla_flow_matching(
        cls,
        base_model: VLAFlowMatching,
        *,
        arch: str = "haf",
        init_seed: int = 17,
        cross_stage_attn: str = "full",
        stage_heads: bool = False,
    ) -> HAFVLAFlowMatching:
        """Upgrade a strictly loaded VLAFlowMatching module in-place without reallocating VLM weights."""
        if arch not in STAGE_ACTIVE_INDICES:
            raise ValueError(f"Unsupported HAF architecture {arch!r}")
        if cross_stage_attn not in CROSS_STAGE_ATTN_CHOICES:
            raise ValueError(f"Unsupported cross_stage_attn={cross_stage_attn!r}")
        haf_model = cls(
            base_model.config,
            arch=arch,
            init_seed=init_seed,
            cross_stage_attn=cross_stage_attn,
            stage_heads=stage_heads,
            _skip_base_init=True,
        )
        nn.Module.__init__(haf_model)
        haf_model.config = base_model.config
        haf_model.vlm_with_expert = base_model.vlm_with_expert
        haf_model.state_proj = base_model.state_proj
        haf_model.action_in_proj = base_model.action_in_proj
        haf_model.action_out_proj = base_model.action_out_proj
        haf_model.action_time_mlp_in = base_model.action_time_mlp_in
        haf_model.action_time_mlp_out = base_model.action_time_mlp_out
        haf_model.fake_image_token = base_model.fake_image_token
        haf_model.global_image_token = base_model.global_image_token
        haf_model.global_image_start_token = base_model.global_image_start_token
        haf_model.add_image_special_tokens = base_model.add_image_special_tokens
        haf_model.image_end_token = base_model.image_end_token
        haf_model.prefix_length = base_model.prefix_length
        haf_model.rtc_processor = base_model.rtc_processor
        haf_model.haf_arch = arch
        haf_model.use_stage_cache = use_stage_cache_for_arch(arch)
        haf_model.cross_stage_attn = cross_stage_attn
        haf_model.stage_heads = bool(stage_heads)
        haf_model.set_requires_grad()
        haf_model._configure_stage_modules(init_seed=init_seed)
        return haf_model

    def is_self_attn_layer(self, layer_idx: int) -> bool:
        vwe = self.vlm_with_expert
        return "cross" not in vwe.attention_mode or (
            vwe.self_attn_every_n_layers > 0 and layer_idx % vwe.self_attn_every_n_layers == 0
        )

    def embed_stage_suffix(self, x_s: Tensor, timestep: Tensor, stage_idx: int, *, add_stage_emb: bool = True) -> Tensor:
        action_emb = self.action_in_proj(x_s)
        device = action_emb.device
        dtype = action_emb.dtype
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        ).to(dtype=dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        if add_stage_emb:
            stage_vec = self.stage_emb.weight[stage_idx].to(dtype=action_time_emb.dtype, device=device)
            action_time_emb = action_time_emb + stage_vec[None, None, :]
        return action_time_emb

    def encode_prefix(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
    ) -> tuple[Tensor, dict[int, dict[str, Tensor]]]:
        """Compute image/language/state prefix KV cache once per chunk (keeps state_proj differentiable)."""
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, prefix_kv = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        return prefix_pad_masks, prefix_kv

    def forward_expert_with_caches(
        self,
        suffix_embs: Tensor,
        prefix_pad_masks: Tensor,
        prefix_kv: dict[int, dict[str, Tensor]],
        stage_idx: int,
        action_kv_list: list[dict[int, dict[str, Tensor]]] | tuple[dict[int, dict[str, Tensor]], ...] = (),
        action_valid_masks: list[Tensor] | tuple[Tensor, ...] = (),
        current_valid_mask: Tensor | None = None,
        capture_action_kv: bool = False,
        allow_kv_grad: bool = False,
    ) -> tuple[Tensor, dict[int, dict[str, Tensor]] | None]:
        """Run action expert over [prefix, cached_stage_0, ..., cached_stage_{k-1}, current_stage].

        Even layers (is_self_attn_layer=True) run joint self-attention across prefix, earlier cached
        action stages, and current stage tokens. Odd layers (cross-attention) attend strictly to
        prefix_kv[:prefix_len], matching SmolVLMWithExpertModel.forward_cross_attn_layer.
        """
        vwe = self.vlm_with_expert
        batch_size, horizon = suffix_embs.shape[:2]
        device = suffix_embs.device
        prefix_len = prefix_pad_masks.shape[1]

        if len(action_kv_list) != len(action_valid_masks):
            raise ValueError("action_kv_list and action_valid_masks must have matching lengths")

        if current_valid_mask is None:
            current_valid_mask = torch.ones((batch_size, horizon), dtype=torch.bool, device=device)

        # Build suffix-internal attention mask (causal within current stage, matching upstream SmolVLA).
        suffix_att_masks = torch.ones((batch_size, horizon), dtype=torch.bool, device=device)
        suffix_att_2d = make_att_2d_masks(current_valid_mask, suffix_att_masks)

        prefix_2d = prefix_pad_masks[:, None, :].expand(batch_size, horizon, prefix_len)
        key_mask_parts = [prefix_2d]
        for prev_mask in action_valid_masks:
            if self.cross_stage_attn == "causal":
                prev_2d = suffix_att_2d & prev_mask[:, None, :]
            else:
                prev_2d = prev_mask[:, None, :] & current_valid_mask[:, :, None]
            key_mask_parts.append(prev_2d)
        key_mask_parts.append(suffix_att_2d)
        full_self_att_mask = torch.cat(key_mask_parts, dim=2)

        # Fixed RoPE offsets per stage prevent episode-tail length from shifting stage coordinates.
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        step_offsets = torch.arange(horizon, device=device, dtype=torch.long)[None, :]
        position_ids = prefix_offsets + stage_idx * horizon + step_offsets
        cross_position_ids = step_offsets.expand(batch_size, horizon)

        models = [vwe.get_vlm_model().text_model, vwe.lm_expert]
        model_layers = vwe.get_model_layers(models)
        head_dim = vwe.vlm.config.text_config.head_dim
        attention_interface = vwe.get_attention_interface()

        captured_kv: dict[int, dict[str, Tensor]] | None = {} if capture_action_kv else None
        hidden_states = suffix_embs

        for layer_idx in range(vwe.num_vlm_layers):
            expert_layer = model_layers[1][layer_idx]
            if expert_layer is None:
                continue
            if self.stage_heads:
                layer_stage = self.stage_layer_emb[layer_idx, stage_idx].to(
                    dtype=hidden_states.dtype, device=device
                )
                hidden_states = hidden_states + layer_stage[None, None, :]

            if self.is_self_attn_layer(layer_idx):
                normed = expert_layer.input_layernorm(hidden_states)
                normed = normed.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
                q_shape = (*normed.shape[:-1], -1, expert_layer.self_attn.head_dim)
                q = expert_layer.self_attn.q_proj(normed).view(q_shape)
                k = expert_layer.self_attn.k_proj(normed).view(q_shape)
                v = expert_layer.self_attn.v_proj(normed).view(q_shape)

                q = apply_rope(q, position_ids)
                k = apply_rope(k, position_ids)

                if capture_action_kv:
                    captured_kv[layer_idx] = {
                        "key_states": k if allow_kv_grad else k.detach(),
                        "value_states": v if allow_kv_grad else v.detach(),
                    }

                k_parts = [prefix_kv[layer_idx]["key_states"]]
                v_parts = [prefix_kv[layer_idx]["value_states"]]
                for prev_kv in action_kv_list:
                    k_parts.append(prev_kv[layer_idx]["key_states"])
                    v_parts.append(prev_kv[layer_idx]["value_states"])
                k_parts.append(k)
                v_parts.append(v)

                all_k = torch.cat(k_parts, dim=1)
                all_v = torch.cat(v_parts, dim=1)
                att_out = attention_interface(full_self_att_mask, batch_size, head_dim, q, all_k, all_v)
            else:
                # Odd cross-attention layers attend strictly to VLM prefix_kv with 0..H-1 query RoPE.
                normed = expert_layer.input_layernorm(hidden_states)
                normed = normed.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
                q_shape = (*normed.shape[:-1], -1, expert_layer.self_attn.head_dim)
                q = expert_layer.self_attn.q_proj(normed).view(q_shape)

                pref_k = prefix_kv[layer_idx]["key_states"]
                pref_v = prefix_kv[layer_idx]["value_states"]
                k_flat = pref_k.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).view(*pref_k.shape[:2], -1)
                v_flat = pref_v.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).view(*pref_v.shape[:2], -1)
                cross_k = expert_layer.self_attn.k_proj(k_flat).view(
                    *k_flat.shape[:-1], -1, expert_layer.self_attn.head_dim
                )
                cross_v = expert_layer.self_attn.v_proj(v_flat).view(
                    *v_flat.shape[:-1], -1, expert_layer.self_attn.head_dim
                )

                q = apply_rope(q, cross_position_ids)
                att_out = attention_interface(prefix_2d, batch_size, head_dim, q, cross_k, cross_v)

            if att_out.dtype != expert_layer.self_attn.o_proj.weight.dtype:
                att_out = att_out.to(expert_layer.self_attn.o_proj.weight.dtype)
            out_emb = expert_layer.self_attn.o_proj(att_out)
            out_emb = (out_emb.float() + hidden_states.float()).to(dtype=out_emb.dtype)
            after_first_residual = out_emb.clone()
            out_emb = expert_layer.post_attention_layernorm(out_emb)
            out_emb = expert_layer.mlp(out_emb)
            out_emb = (out_emb.float() + after_first_residual.float()).to(dtype=out_emb.dtype)
            hidden_states = out_emb

        hidden_states = models[1].norm(hidden_states)
        return hidden_states, captured_kv

    def compute_haf_loss(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        actions: Tensor,
        action_valid: Tensor,
        *,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        time_sampling: str = "independent",
        stage_loss_reduction: str = "mean",
        channel_reweight: bool = False,
        cache_noise_std: float = 0.0,
        cache_dropout: float = 0.0,
        cache_mask_padded: bool = False,
        training: bool = True,
        _allow_grad_before_detach: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Compute 3-stage cumulative flow-matching loss and non-leaked diagnostics."""
        if time_sampling not in TIME_SAMPLING_CHOICES:
            raise ValueError(f"Unsupported time_sampling={time_sampling!r}")
        if stage_loss_reduction not in STAGE_LOSS_REDUCTION_CHOICES:
            raise ValueError(f"Unsupported stage_loss_reduction={stage_loss_reduction!r}")

        bsize, horizon, max_dim = actions.shape
        device = actions.device
        prefix_pad_masks, prefix_kv = self.encode_prefix(images, img_masks, lang_tokens, lang_masks, state)

        detached_prefix_kv = {
            layer_idx: {
                "key_states": entry["key_states"].detach(),
                "value_states": entry["value_states"].detach(),
            }
            for layer_idx, entry in prefix_kv.items()
        }

        if noise is None:
            if time_sampling == "shared":
                shared_noise = self.sample_noise(actions.shape, device)
                noises = [shared_noise, shared_noise, shared_noise]
            else:
                noises = [self.sample_noise(actions.shape, device) for _ in range(NUM_STAGES)]
        elif noise.ndim == 3:
            noises = [noise, noise, noise]
        elif noise.ndim == 4 and noise.shape[0] == NUM_STAGES:
            noises = [noise[0], noise[1], noise[2]]
        else:
            raise ValueError(f"Unexpected noise shape {tuple(noise.shape)}")

        if time is None:
            if time_sampling == "shared":
                shared_t = self.sample_time(bsize, device)
                times = [shared_t, shared_t, shared_t]
            else:
                times = [self.sample_time(bsize, device) for _ in range(NUM_STAGES)]
        elif time.ndim == 1:
            times = [time, time, time]
        elif time.ndim == 2 and time.shape[0] == NUM_STAGES:
            times = [time[0], time[1], time[2]]
        else:
            raise ValueError(f"Unexpected time shape {tuple(time.shape)}")

        channel_weights = build_channel_weights(self.haf_arch, channel_reweight).to(
            device=device, dtype=torch.float32
        )
        valid_2d = action_valid.to(device=device, dtype=torch.bool)
        valid_3d = valid_2d.unsqueeze(-1).to(dtype=torch.float32)
        stage_valid_mask = valid_2d if cache_mask_padded else torch.ones((bsize, horizon), dtype=torch.bool, device=device)

        action_kv_list: list[dict[int, dict[str, Tensor]]] = []
        action_valid_masks: list[Tensor] = []

        total_stage_sum = torch.zeros((), device=device, dtype=torch.float32)
        diag: dict[str, float] = {}
        new_channel_num = 0.0
        new_channel_den = 0.0
        valid_frames_count = float(valid_2d.sum().item())
        den_per_stage = valid_frames_count * ACTION_DIM

        t_clean = torch.zeros((bsize,), dtype=torch.float32, device=device)

        for stage_idx in range(NUM_STAGES):
            m_full = self.stage_masks[stage_idx].to(device=device, dtype=actions.dtype)[None, None, :]
            t_s = times[stage_idx]
            eps_s = noises[stage_idx]
            t_exp = t_s[:, None, None]

            x_s = m_full * ((1.0 - t_exp) * actions + t_exp * eps_s)
            u_s = m_full * (eps_s - actions)

            suffix_embs = self.embed_stage_suffix(x_s, t_s, stage_idx)
            suffix_out, _ = self.forward_expert_with_caches(
                suffix_embs,
                prefix_pad_masks,
                prefix_kv,
                stage_idx=stage_idx,
                action_kv_list=action_kv_list,
                action_valid_masks=action_valid_masks,
                current_valid_mask=stage_valid_mask,
                capture_action_kv=False,
            )
            v_s = self.project_stage_output(suffix_out, stage_idx)
            sq_err = F.mse_loss(v_s[..., :ACTION_DIM], u_s[..., :ACTION_DIM].to(dtype=torch.float32), reduction="none")
            weighted_sq_err = sq_err * channel_weights[stage_idx][None, None, :]
            stage_num = (weighted_sq_err * valid_3d).sum()
            total_stage_sum = total_stage_sum + stage_num

            with torch.no_grad():
                stage_mse = (sq_err * valid_3d).sum().item() / max(1.0, den_per_stage)
                diag[f"stage{stage_idx}_loss"] = float(stage_mse)
                new_idx = list(NEW_STAGE_INDICES[stage_idx])
                new_sq = (sq_err[..., new_idx] * valid_3d).sum().item()
                new_den = max(1.0, valid_frames_count * len(new_idx))
                diag[f"stage{stage_idx}_new_loss"] = float(new_sq / new_den)
                new_channel_num += new_sq
                new_channel_den += valid_frames_count * len(new_idx)

            if self.use_stage_cache and stage_idx < NUM_STAGES - 1:
                clean_input = m_full * actions
                if training and cache_noise_std > 0.0:
                    clean_input = clean_input + m_full * (cache_noise_std * torch.randn_like(actions))

                cache_ctx = torch.enable_grad() if _allow_grad_before_detach else torch.no_grad()
                with cache_ctx:
                    clean_embs = self.embed_stage_suffix(clean_input, t_clean, stage_idx)
                    _, clean_kv = self.forward_expert_with_caches(
                        clean_embs,
                        prefix_pad_masks,
                        detached_prefix_kv,
                        stage_idx=stage_idx,
                        action_kv_list=action_kv_list,
                        action_valid_masks=action_valid_masks,
                        current_valid_mask=stage_valid_mask,
                        capture_action_kv=True,
                        allow_kv_grad=_allow_grad_before_detach,
                    )
                if _allow_grad_before_detach and clean_kv is not None:
                    clean_kv = {
                        l_idx: {
                            "key_states": kv["key_states"].detach(),
                            "value_states": kv["value_states"].detach(),
                        }
                        for l_idx, kv in clean_kv.items()
                    }

                cache_mask = stage_valid_mask
                if training and cache_dropout > 0.0:
                    keep_example = (torch.rand((bsize, 1), device=device) >= cache_dropout)
                    cache_mask = cache_mask & keep_example

                action_kv_list.append(clean_kv)
                action_valid_masks.append(cache_mask)

        diag["new_channel_loss"] = float(new_channel_num / max(1.0, new_channel_den))
        if stage_loss_reduction == "mean":
            numerator = total_stage_sum / NUM_STAGES
        else:
            numerator = total_stage_sum
        denominator = valid_2d.sum() * ACTION_DIM
        return numerator, denominator, diag

    def denoise_stage_step(
        self,
        prefix_pad_masks: Tensor,
        prefix_kv: dict[int, dict[str, Tensor]],
        x_t: Tensor,
        timestep: Tensor,
        stage_idx: int,
        action_kv_list: list[dict[int, dict[str, Tensor]]],
        action_valid_masks: list[Tensor],
    ) -> Tensor:
        suffix_embs = self.embed_stage_suffix(x_t, timestep, stage_idx)
        suffix_out, _ = self.forward_expert_with_caches(
            suffix_embs,
            prefix_pad_masks,
            prefix_kv,
            stage_idx=stage_idx,
            action_kv_list=action_kv_list,
            action_valid_masks=action_valid_masks,
            current_valid_mask=None,
            capture_action_kv=False,
        )
        return self.project_stage_output(suffix_out, stage_idx)

    def sample_actions(
        self,
        images: list[Tensor],
        img_masks: list[Tensor],
        lang_tokens: Tensor,
        lang_masks: Tensor,
        state: Tensor,
        noise: Tensor | None = None,
        return_stage_outputs: bool = False,
        **kwargs,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Run 3-stage cumulative Euler sampling from noise (t=1) to clean actions (t=0)."""
        bsize = state.shape[0]
        device = state.device
        horizon = self.config.chunk_size
        max_dim = self.config.max_action_dim

        if noise is None:
            noises = [self.sample_noise((bsize, horizon, max_dim), device) for _ in range(NUM_STAGES)]
        elif noise.ndim == 3:
            noises = [
                self.sample_noise((bsize, horizon, max_dim), device),
                self.sample_noise((bsize, horizon, max_dim), device),
                noise.to(device=device, dtype=torch.float32),
            ]
        elif noise.ndim == 4 and noise.shape[0] == NUM_STAGES:
            noises = [noise[s].to(device=device, dtype=torch.float32) for s in range(NUM_STAGES)]
        else:
            raise ValueError(f"Unexpected noise shape {tuple(noise.shape)}")

        prefix_pad_masks, prefix_kv = self.encode_prefix(images, img_masks, lang_tokens, lang_masks, state)

        num_steps = self.config.num_steps
        dt = -1.0 / num_steps
        t_clean = torch.zeros((bsize,), dtype=torch.float32, device=device)
        full_valid = torch.ones((bsize, horizon), dtype=torch.bool, device=device)

        action_kv_list: list[dict[int, dict[str, Tensor]]] = []
        action_valid_masks: list[Tensor] = []
        stage_outputs: list[Tensor] = []

        for stage_idx in range(NUM_STAGES):
            m_full = self.stage_masks[stage_idx].to(device=device, dtype=torch.float32)[None, None, :]
            x_t = m_full * noises[stage_idx]
            for step in range(num_steps):
                t_val = 1.0 + step * dt
                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=device).expand(bsize)
                v_t = self.denoise_stage_step(
                    prefix_pad_masks,
                    prefix_kv,
                    x_t,
                    t_tensor,
                    stage_idx=stage_idx,
                    action_kv_list=action_kv_list,
                    action_valid_masks=action_valid_masks,
                )
                x_t = m_full * (x_t + dt * v_t)

            stage_outputs.append(x_t)
            if self.use_stage_cache and stage_idx < NUM_STAGES - 1:
                clean_embs = self.embed_stage_suffix(x_t, t_clean, stage_idx)
                _, clean_kv = self.forward_expert_with_caches(
                    clean_embs,
                    prefix_pad_masks,
                    prefix_kv,
                    stage_idx=stage_idx,
                    action_kv_list=action_kv_list,
                    action_valid_masks=action_valid_masks,
                    current_valid_mask=full_valid,
                    capture_action_kv=True,
                )
                action_kv_list.append(clean_kv)
                action_valid_masks.append(full_valid)

        final_actions = stage_outputs[-1]
        if return_stage_outputs:
            return final_actions, stage_outputs
        return final_actions


class HAFSmolVLAPolicy(SmolVLAPolicy):
    """Policy wrapper around HAFVLAFlowMatching keeping SmolVLAPolicy preprocessing/API."""

    @classmethod
    def from_smolvla_policy(
        cls,
        base_policy: SmolVLAPolicy,
        *,
        arch: str = "haf",
        init_seed: int = 17,
        cross_stage_attn: str = "full",
        stage_heads: bool = False,
    ) -> HAFSmolVLAPolicy:
        policy = copy.copy(base_policy)
        policy.__class__ = cls
        policy.model = HAFVLAFlowMatching.from_vla_flow_matching(
            base_policy.model,
            arch=arch,
            init_seed=init_seed,
            cross_stage_attn=cross_stage_attn,
            stage_heads=stage_heads,
        )
        return policy

    @torch.no_grad()
    def predict_action_chunk_with_stages(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> tuple[Tensor, list[Tensor]]:
        """Return unpadded (B, H, 20) Stage-3 chunk and all 3 stage outputs."""
        self.eval()
        batch = self._prepare_batch(batch)
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        final_actions, stage_outputs = self.model.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise, return_stage_outputs=True
        )
        orig_dim = self.config.action_feature.shape[0]
        return final_actions[:, :, :orig_dim], [s[:, :, :orig_dim] for s in stage_outputs]


def compute_stage_revisions(unnorm_stages: list[Tensor]) -> dict[str, float]:
    """Measure cross-stage revision magnitudes in unnormalized physical units (metres / Frobenius)."""
    s1, s2, s3 = [s[0].detach().float() for s in unnorm_stages]
    pos_idx = [0, 1, 2, 10, 11, 12]
    rot_idx = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
    pos_s1_s2 = torch.linalg.norm(s2[:, pos_idx] - s1[:, pos_idx], dim=-1).mean().item()
    pos_s2_s3 = torch.linalg.norm(s3[:, pos_idx] - s2[:, pos_idx], dim=-1).mean().item()
    rot_s2_s3 = torch.linalg.norm(s3[:, rot_idx] - s2[:, rot_idx], dim=-1).mean().item()
    return {
        "pos_s1_s2_m": float(pos_s1_s2),
        "pos_s2_s3_m": float(pos_s2_s3),
        "rot_s2_s3_frob": float(rot_s2_s3),
    }


def metadata_for_arch(
    arch: str,
    *,
    num_steps: int,
    stage_loss_reduction: str = "mean",
    time_sampling: str = "independent",
    tail_mode: str = "clamp",
    channel_reweight: bool = False,
    cache_noise_std: float = 0.0,
    cache_dropout: float = 0.0,
    cross_stage_attn: str = "full",
    stage_heads: bool = False,
) -> dict[str, Any]:
    """Return structured checkpoint metadata describing architecture, masks, time, and solver."""
    if arch == "single":
        return {
            "arch": "single",
            "time_convention": "t=0_clean_t=1_noise",
            "solver": {"method": "euler", "num_steps": int(num_steps), "total_nfe": int(num_steps)},
            "tail_mode": tail_mode,
        }
    return {
        "arch": arch,
        "num_stages": NUM_STAGES,
        "use_stage_cache": use_stage_cache_for_arch(arch),
        "cross_stage_attn": cross_stage_attn,
        "stage_heads": bool(stage_heads),
        "stage_active_indices": [list(idxs) for idxs in STAGE_ACTIVE_INDICES[arch]],
        "new_stage_indices": [list(idxs) for idxs in NEW_STAGE_INDICES],
        "time_convention": "t=0_clean_t=1_noise",
        "time_sampling": time_sampling,
        "stage_loss_reduction": stage_loss_reduction,
        "tail_mode": tail_mode,
        "channel_reweight": bool(channel_reweight),
        "cache_noise_std": float(cache_noise_std),
        "cache_dropout": float(cache_dropout),
        "solver": {
            "method": "euler",
            "num_steps": int(num_steps),
            "total_nfe": int(NUM_STAGES * num_steps + (2 if use_stage_cache_for_arch(arch) else 0)),
        },
    }
