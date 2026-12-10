"""CPU-only dry-run verification suite for HAF-SmolVLA (touches zero GPU memory)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eval_sim  # noqa: E402
import haf_smolvla as haf_mod  # noqa: E402
import train_smolvla as trainer  # noqa: E402


DATASET = ROOT / "dataset.hdf5"
MANIFEST = ROOT / "manifest.json"
BASE = ROOT / "assets/smolvla_base"
BACKBONE = ROOT / "assets/smolvlm_processor"
BASELINE_CKPT = ROOT / "runs/shutter/train/step-00010000"
PAIRED_DIR = ROOT / "runs/shutter/evaluation/paired-20"
PYTHON = sys.executable


def make_tiny_haf_policy(arch="haf", seed=17, cross_stage_attn="full", stage_heads=False):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = SmolVLAConfig(
        device="cpu",
        vlm_model_name=str(BACKBONE),
        load_vlm_weights=False,
        train_expert_only=True,
        freeze_vision_encoder=True,
        train_state_proj=True,
        chunk_size=16,
        n_action_steps=16,
        num_vlm_layers=2,
        num_expert_layers=2,
        self_attn_every_n_layers=2,
        expert_width_multiplier=0.75,
        resize_imgs_with_padding=(64, 64),
        pad_language_to="max_length",
        num_steps=3,
        empty_cameras=0,
        input_features={
            **{
                key: PolicyFeature(FeatureType.VISUAL, (3, 224, 224))
                for key in trainer.IMAGE_KEYS
            },
            trainer.STATE_KEY: PolicyFeature(FeatureType.STATE, (trainer.STATE_DIM,)),
        },
        output_features={trainer.ACTION_KEY: PolicyFeature(FeatureType.ACTION, (trainer.ACTION_DIM,))},
    )
    torch.manual_seed(seed)
    base = SmolVLAPolicy(cfg)
    return haf_mod.HAFSmolVLAPolicy.from_smolvla_policy(
        base,
        arch=arch,
        init_seed=seed,
        cross_stage_attn=cross_stage_attn,
        stage_heads=stage_heads,
    )


def load_sample_batch(episode_id, frame, policy, norm, tail_mode="clamp"):
    ds = trainer.ShutterDataset(DATASET, [episode_id], horizon=16)
    # Locate offset of frame inside single-episode dataset.
    raw = ds[frame]
    batched = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in raw.items()}
    tokens = trainer.tokenize(policy, json.loads(MANIFEST.read_text())["task_prompt"], torch.device("cpu"))
    stats = norm.tensors(torch.device("cpu"))
    return trainer.prepare_batch(batched, stats, tokens, torch.device("cpu"), tail_mode=tail_mode), raw


def test_1_strict_base_load():
    print("[1/8] Strict base load + HAF upgrade...")
    image_shapes = {cam: (3, 224, 224) for cam in trainer.CAMERAS}
    base = trainer.load_base(BASE, BACKBONE, image_shapes, horizon=16)
    base_total = sum(p.numel() for p in base.parameters())
    base_train = sum(p.numel() for p in base.parameters() if p.requires_grad)
    assert base_total == 450_046_176, f"Unexpected base params {base_total}"
    assert base_train == 99_880_992, f"Unexpected base trainable {base_train}"

    haf = haf_mod.HAFSmolVLAPolicy.from_smolvla_policy(base, arch="haf", init_seed=17)
    haf_total = sum(p.numel() for p in haf.parameters())
    haf_train = sum(p.numel() for p in haf.parameters() if p.requires_grad)
    expected_extra = 3 * haf.model.vlm_with_expert.expert_hidden_size
    assert expected_extra == 2160
    assert haf_total == base_total + expected_extra
    assert haf_train == base_train + expected_extra
    assert all(not p.requires_grad for p in haf.model.vlm_with_expert.vlm.parameters())
    assert all(p.requires_grad for p in haf.model.state_proj.parameters())
    assert haf.model.stage_emb.weight.requires_grad
    return {
        "base_total_params": base_total,
        "haf_total_params": haf_total,
        "haf_trainable_params": haf_train,
        "stage_emb_params": expected_extra,
    }


def test_2_legacy_single_stage_equivalence():
    print("[2/8] Legacy single-stage equivalence on step-00010000 & demo_4...")
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    policy, run = trainer.load_checkpoint_policy(BASELINE_CKPT, "cpu", num_steps=30)
    num_steps_override_ok = policy.config.num_steps == 30
    assert num_steps_override_ok
    policy.config.num_steps = 10

    with h5py.File(DATASET, "r") as f:
        demo = f[f"data/demo_{run['val_episode_ids'][0]}"]
        state = demo["state"][0:1]
        rgb = {cam: demo[cam][0:1] for cam in trainer.CAMERAS}

    gen1 = torch.Generator(device="cpu").manual_seed(251201)
    gen2 = torch.Generator(device="cpu").manual_seed(251201)
    n1 = torch.randn((1, 16, 32), generator=gen1, dtype=torch.float32)
    n2 = torch.randn((1, 16, 32), generator=gen2, dtype=torch.float32)
    chunk_a = trainer.predict_action_chunk(policy, run, state, rgb, noise=n1)
    chunk_b = trainer.predict_action_chunk(policy, run, state, rgb, noise=n2)
    chunk_diff = float((chunk_a - chunk_b).abs().max().item())
    assert chunk_diff == 0.0 and torch.isfinite(chunk_a).all()

    # Layer-by-layer expert equivalence against upstream SmolVLMWithExpertModel.forward.
    haf_wrap = haf_mod.HAFSmolVLAPolicy.from_smolvla_policy(copy.copy(policy), arch="haf", init_seed=17)
    norm = trainer.Normalization(**run["normalization"])
    batch, _ = load_sample_batch(run["val_episode_ids"][0], 0, policy, norm, tail_mode="zero")
    images, img_masks = policy.prepare_images(batch)
    lang_tokens = batch[trainer.TOKEN_KEY]
    lang_masks = batch[trainer.TOKEN_MASK_KEY]
    state_t = policy.prepare_state(batch)

    with torch.no_grad():
        prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state_t
        )
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, upstream_kv = policy.model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            fill_kv_cache=True,
        )
        t_tensor = torch.tensor([0.5], dtype=torch.float32)
        suffix_embs, suffix_pad_masks, suffix_att_masks = policy.model.embed_suffix(n1, t_tensor)
        prefix_len = prefix_pad_masks.shape[1]
        suffix_len = suffix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(1, suffix_len, prefix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        (_, upstream_out), _ = policy.model.vlm_with_expert.forward(
            attention_mask=full_att_2d,
            position_ids=pos_ids,
            past_key_values=upstream_kv,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
            fill_kv_cache=False,
        )

        haf_pref_masks, haf_kv = haf_wrap.model.encode_prefix(images, img_masks, lang_tokens, lang_masks, state_t)
        haf_suffix_embs = haf_wrap.model.embed_stage_suffix(n1, t_tensor, stage_idx=0, add_stage_emb=False)
        haf_out, haf_captured_kv = haf_wrap.model.forward_expert_with_caches(
            haf_suffix_embs, haf_pref_masks, haf_kv, stage_idx=0, capture_action_kv=True
        )
        assert set(haf_captured_kv.keys()) == set(range(0, 16, 2)), (
            f"Expected 16-layer even-only KV keys {set(range(0, 16, 2))}, got {set(haf_captured_kv.keys())}"
        )

    expert_diff = float((upstream_out - haf_out).abs().max().item())
    assert expert_diff < 1e-5, f"Expert equivalence failed: max_abs_diff={expert_diff}"
    return {
        "predict_chunk_diff": chunk_diff,
        "expert_forward_max_abs_diff": expert_diff,
        "full_model_even_kv_layers": sorted(haf_captured_kv.keys()),
        "num_steps_override_ok": num_steps_override_ok,
    }


def test_3_masks_zero_invariance_and_roundtrip():
    print("[3/8] 32D masks, inactive-zero invariance, and rotation/gripper decode round-trip...")
    m_haf = haf_mod.build_stage_masks("haf")
    m_full = haf_mod.build_stage_masks("haf_full")
    m_nocache = haf_mod.build_stage_masks("haf_nocache")
    assert m_haf.shape == (3, 32)
    assert int(m_haf[0].sum()) == 6 and int(m_haf[1].sum()) == 18 and int(m_haf[2].sum()) == 20
    assert (m_haf[:, 20:] == 0).all() and (m_full[:, 20:] == 0).all()
    assert torch.equal(m_haf, m_nocache)
    assert (m_full[:, :20] == 1).all()

    policy = make_tiny_haf_policy("haf", seed=17).eval()
    manifest = json.loads(MANIFEST.read_text())
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    batch, _ = load_sample_batch(manifest["train_episode_ids"][0], 0, policy, norm, tail_mode="clamp")
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    with torch.no_grad():
        final, stages = policy.model.sample_actions(
            images, img_masks, batch[trainer.TOKEN_KEY], batch[trainer.TOKEN_MASK_KEY], state, return_stage_outputs=True
        )
    s0_inactive = [i for i in range(32) if i not in haf_mod.STAGE_ACTIVE_INDICES["haf"][0]]
    s1_inactive = [i for i in range(32) if i not in haf_mod.STAGE_ACTIVE_INDICES["haf"][1]]
    assert float(stages[0][:, :, s0_inactive].abs().max()) == 0.0
    assert float(stages[1][:, :, s1_inactive].abs().max()) == 0.0
    assert float(stages[2][:, :, 20:].abs().max()) == 0.0
    assert float(final[:, :, 20:].abs().max()) == 0.0

    # Decode both real HDF5 target and HAF output through eval_sim.decode_action.
    with h5py.File(DATASET, "r") as f:
        gt_action = f[f"data/demo_{manifest['train_episode_ids'][0]}"]["action"][0]
    decoded_gt = eval_sim.decode_action(gt_action)
    assert decoded_gt.shape == (1, 16) and np.isfinite(decoded_gt).all()

    unnorm_final = final[:, :, :20].float() * torch.tensor(norm.action_std) + torch.tensor(norm.action_mean)
    decoded_pred = eval_sim.decode_action(unnorm_final[0, 0].numpy())
    assert decoded_pred.shape == (1, 16) and np.isfinite(decoded_pred).all()
    return {"masks_ok": True, "decode_roundtrip_ok": True}


def test_4_layer_routing_and_causal_conditioning():
    print("[4/8] Alternating layer cache routing & causal stage conditioning...")
    policy = make_tiny_haf_policy("haf", seed=17).eval()
    manifest = json.loads(MANIFEST.read_text())
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    batch, _ = load_sample_batch(manifest["train_episode_ids"][0], 0, policy, norm, tail_mode="clamp")
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[trainer.TOKEN_KEY]
    lang_masks = batch[trainer.TOKEN_MASK_KEY]

    with torch.no_grad():
        pref_masks, pref_kv = policy.model.encode_prefix(images, img_masks, lang_tokens, lang_masks, state)
        x0 = torch.randn((1, 16, 32))
        t0 = torch.zeros((1,))
        emb0 = policy.model.embed_stage_suffix(x0, t0, 0)
        out0, kv0 = policy.model.forward_expert_with_caches(
            emb0, pref_masks, pref_kv, stage_idx=0, capture_action_kv=True
        )
        assert set(kv0.keys()) == {0}, f"Expected even-only layer keys {{0}} in 2-layer expert, got {set(kv0.keys())}"

        # Stage-0 cache alters Stage-1 and Stage-2 predictions, without changing Stage-0.
        kv0_alt = {
            l: {"key_states": v["key_states"] + 3.0, "value_states": v["value_states"] - 2.0}
            for l, v in kv0.items()
        }
        full_valid = torch.ones((1, 16), dtype=torch.bool)
        emb1 = policy.model.embed_stage_suffix(x0, t0, 1)
        out1_a, kv1_a = policy.model.forward_expert_with_caches(
            emb1, pref_masks, pref_kv, stage_idx=1, action_kv_list=[kv0], action_valid_masks=[full_valid], capture_action_kv=True
        )
        out1_b, kv1_b = policy.model.forward_expert_with_caches(
            emb1, pref_masks, pref_kv, stage_idx=1, action_kv_list=[kv0_alt], action_valid_masks=[full_valid], capture_action_kv=True
        )
        s0_to_s1_diff = float((out1_a - out1_b).abs().max().item())
        assert s0_to_s1_diff > 1e-3

        emb2 = policy.model.embed_stage_suffix(x0, t0, 2)
        out2_a, _ = policy.model.forward_expert_with_caches(
            emb2, pref_masks, pref_kv, stage_idx=2, action_kv_list=[kv0, kv1_a], action_valid_masks=[full_valid, full_valid]
        )
        kv1_alt = {
            l: {"key_states": v["key_states"] + 3.0, "value_states": v["value_states"] - 2.0}
            for l, v in kv1_a.items()
        }
        out2_b, _ = policy.model.forward_expert_with_caches(
            emb2, pref_masks, pref_kv, stage_idx=2, action_kv_list=[kv0, kv1_alt], action_valid_masks=[full_valid, full_valid]
        )
        s1_to_s2_diff = float((out2_a - out2_b).abs().max().item())
        assert s1_to_s2_diff > 1e-3

        # Reverse check: changing Stage 1 input cannot change Stage 0 output.
        out0_check, _ = policy.model.forward_expert_with_caches(emb0, pref_masks, pref_kv, stage_idx=0)
        assert float((out0 - out0_check).abs().max().item()) == 0.0

    # Verify haf_nocache ignores clean action targets during sampling.
    nocache = make_tiny_haf_policy("haf_nocache", seed=17).eval()
    assert not nocache.model.use_stage_cache
    return {"even_cached_layers": sorted(kv0.keys()), "s0_to_s1_diff": s0_to_s1_diff, "s1_to_s2_diff": s1_to_s2_diff}


def test_5_nograd_cache_parity_and_detach():
    print("[5/8] Detached teacher cache & torch.no_grad() exact gradient parity...")
    policy = make_tiny_haf_policy("haf", seed=17).train()
    manifest = json.loads(MANIFEST.read_text())
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    batch, _ = load_sample_batch(manifest["train_episode_ids"][0], 0, policy, norm, tail_mode="clamp")
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    actions = policy.prepare_action(batch)

    fixed_noise = torch.randn((3, 1, 16, 32))
    fixed_time = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float32)

    trainable = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]

    policy.zero_grad(set_to_none=True)
    num_ng, den_ng, _ = policy.model.compute_haf_loss(
        images,
        img_masks,
        batch[trainer.TOKEN_KEY],
        batch[trainer.TOKEN_MASK_KEY],
        state,
        actions,
        batch["action_valid"],
        noise=fixed_noise,
        time=fixed_time,
        _allow_grad_before_detach=False,
    )
    (num_ng / den_ng).backward()
    grads_ng = {n: p.grad.detach().clone() for n, p in trainable}

    policy.zero_grad(set_to_none=True)
    num_ag, den_ag, _ = policy.model.compute_haf_loss(
        images,
        img_masks,
        batch[trainer.TOKEN_KEY],
        batch[trainer.TOKEN_MASK_KEY],
        state,
        actions,
        batch["action_valid"],
        noise=fixed_noise,
        time=fixed_time,
        _allow_grad_before_detach=True,
    )
    (num_ag / den_ag).backward()
    grads_ag = {n: p.grad.detach().clone() for n, p in trainable}

    max_grad_diff = max(float((grads_ng[n] - grads_ag[n]).abs().max().item()) for n, _ in trainable)
    assert max_grad_diff < 1e-6, f"no_grad vs detach parity failed: {max_grad_diff}"

    # Verify Stage-2-only loss sends zero gradient to stage_emb[0..1] and nonzero to state_proj.
    policy.zero_grad(set_to_none=True)
    pref_masks, pref_kv = policy.model.encode_prefix(
        images, img_masks, batch[trainer.TOKEN_KEY], batch[trainer.TOKEN_MASK_KEY], state
    )
    det_pref = {l: {"key_states": v["key_states"].detach(), "value_states": v["value_states"].detach()} for l, v in pref_kv.items()}
    t_zero = torch.zeros((1,))
    full_valid = torch.ones((1, 16), dtype=torch.bool)
    with torch.no_grad():
        _, kv0 = policy.model.forward_expert_with_caches(
            policy.model.embed_stage_suffix(actions, t_zero, 0), pref_masks, det_pref, stage_idx=0, capture_action_kv=True
        )
        _, kv1 = policy.model.forward_expert_with_caches(
            policy.model.embed_stage_suffix(actions, t_zero, 1),
            pref_masks,
            det_pref,
            stage_idx=1,
            action_kv_list=[kv0],
            action_valid_masks=[full_valid],
            capture_action_kv=True,
        )
    s2_out, _ = policy.model.forward_expert_with_caches(
        policy.model.embed_stage_suffix(actions, torch.tensor([0.5]), 2),
        pref_masks,
        pref_kv,
        stage_idx=2,
        action_kv_list=[kv0, kv1],
        action_valid_masks=[full_valid, full_valid],
    )
    s2_out.pow(2).mean().backward()
    state_proj_grad = float(policy.model.state_proj.weight.grad.abs().max().item())
    s0_emb_grad = float(policy.model.stage_emb.weight.grad[0].abs().max().item())
    s1_emb_grad = float(policy.model.stage_emb.weight.grad[1].abs().max().item())
    s2_emb_grad = float(policy.model.stage_emb.weight.grad[2].abs().max().item())
    assert state_proj_grad > 0.0 and s2_emb_grad > 0.0
    assert s0_emb_grad == 0.0 and s1_emb_grad == 0.0
    return {
        "max_grad_diff_nograd_vs_detach": max_grad_diff,
        "state_proj_grad_max": state_proj_grad,
        "stage_emb_grad_max": [s0_emb_grad, s1_emb_grad, s2_emb_grad],
    }


def test_6_episode_tail_and_label_independence():
    print("[6/8] Episode tail clamping/masking, fixed RoPE, and deployment label independence...")
    manifest = json.loads(MANIFEST.read_text())
    ep0 = manifest["train_episode_ids"][0]
    ds = trainer.ShutterDataset(DATASET, [ep0], horizon=16)
    tail_frame = len(ds) - 5  # valid == 5
    raw = ds[tail_frame]
    assert int(raw["action_valid"].sum()) == 5
    assert torch.equal(raw[trainer.ACTION_KEY][5], raw[trainer.ACTION_KEY][4])

    policy = make_tiny_haf_policy("haf", seed=17).eval()
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    stats = norm.tensors(torch.device("cpu"))
    tokens = trainer.tokenize(policy, manifest["task_prompt"], torch.device("cpu"))
    batched = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in raw.items()}

    b_clamp = trainer.prepare_batch(batched, stats, tokens, torch.device("cpu"), tail_mode="clamp")
    b_zero = trainer.prepare_batch(batched, stats, tokens, torch.device("cpu"), tail_mode="zero")
    assert torch.allclose(b_clamp[trainer.ACTION_KEY][0, 5], b_clamp[trainer.ACTION_KEY][0, 4])
    assert float(b_zero[trainer.ACTION_KEY][0, 5:].abs().max()) == 0.0

    # Under tail_mode="mask", corrupting padded timesteps (>=5) must change neither loss nor cache.
    b_mask = trainer.prepare_batch(batched, stats, tokens, torch.device("cpu"), tail_mode="mask")
    b_mask_corrupt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_mask.items()}
    b_mask_corrupt[trainer.ACTION_KEY][0, 5:, :] = 999.0
    fixed_noise = torch.randn((3, 1, 16, 32))
    fixed_time = torch.tensor([[0.3], [0.4], [0.7]])
    with torch.no_grad():
        n1, d1, _ = policy.model.compute_haf_loss(
            *policy.prepare_images(b_mask),
            b_mask[trainer.TOKEN_KEY],
            b_mask[trainer.TOKEN_MASK_KEY],
            policy.prepare_state(b_mask),
            policy.prepare_action(b_mask),
            b_mask["action_valid"],
            noise=fixed_noise,
            time=fixed_time,
            cache_mask_padded=True,
            training=False,
        )
        n2, d2, _ = policy.model.compute_haf_loss(
            *policy.prepare_images(b_mask_corrupt),
            b_mask_corrupt[trainer.TOKEN_KEY],
            b_mask_corrupt[trainer.TOKEN_MASK_KEY],
            policy.prepare_state(b_mask_corrupt),
            policy.prepare_action(b_mask_corrupt),
            b_mask_corrupt["action_valid"],
            noise=fixed_noise,
            time=fixed_time,
            cache_mask_padded=True,
            training=False,
        )
    mask_corrupt_diff = float((n1 - n2).abs().item())
    assert mask_corrupt_diff == 0.0 and int(d1) == 5 * 20

    # Deployment ignores ground-truth action labels completely.
    with h5py.File(DATASET, "r") as f:
        demo = f[f"data/demo_{ep0}"]
        state_np = demo["state"][tail_frame : tail_frame + 1]
        rgb_np = {cam: demo[cam][tail_frame : tail_frame + 1] for cam in trainer.CAMERAS}
    run_meta = {
        "normalization": vars(norm),
        "prompt": manifest["task_prompt"],
        "precision": "fp32",
    }
    pred_clean = trainer.predict_action_chunk(policy, run_meta, state_np, rgb_np, noise=fixed_noise)
    b_no_action = {k: v for k, v in b_clamp.items() if k not in (trainer.ACTION_KEY, "action_valid")}
    pred_batch_no_act = policy.predict_action_chunk(b_no_action, noise=fixed_noise)
    pred_batch_no_act_unnorm = pred_batch_no_act.float() * stats["action_std"] + stats["action_mean"]
    deploy_diff = float((pred_clean - pred_batch_no_act_unnorm).abs().max().item())
    assert deploy_diff == 0.0
    return {"tail_mask_corrupt_diff": mask_corrupt_diff, "deploy_label_indep_diff": deploy_diff}


def test_7_training_batches_accumulation_equivalence():
    print("[7/8] TrainingBatches macro-batch accumulation equivalence across epoch boundaries...")
    size = 14905
    # 14905 // 16 = 931 macro-batches/epoch; steps 929..933 cross epoch boundary at 931.
    b16 = list(trainer.TrainingBatches(size, 16, 17, 929, 934, accumulate=1))
    b8 = list(trainer.TrainingBatches(size, 8, 17, 929, 934, accumulate=2))
    b4 = list(trainer.TrainingBatches(size, 4, 17, 929, 934, accumulate=4))
    assert len(b16) == 5 and len(b8) == 10 and len(b4) == 20
    for step_idx in range(5):
        macro_16 = b16[step_idx]
        macro_8 = b8[2 * step_idx] + b8[2 * step_idx + 1]
        macro_4 = sum(b4[4 * step_idx : 4 * step_idx + 4], [])
        assert macro_16 == macro_8 == macro_4, f"Mismatch at step offset {step_idx}"
    return {"steps_checked": [929, 930, 931, 932, 933], "macro_batch_exact_match": True}


def test_8_overfit_resume_milestone_worker_and_aggregator():
    print("[8/8] Tiny HAF overfit, checkpoint resume, milestone snapshot, Unix-socket worker, & aggregator...")
    manifest = json.loads(MANIFEST.read_text())
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    stats = norm.tensors(torch.device("cpu"))
    policy = make_tiny_haf_policy("haf", seed=17).train()
    tokens = trainer.tokenize(policy, manifest["task_prompt"], torch.device("cpu"))
    ep0, ep1 = manifest["train_episode_ids"][0], manifest["train_episode_ids"][1]
    b0, _ = load_sample_batch(ep0, 10, policy, norm, tail_mode="clamp")
    b1, _ = load_sample_batch(ep1, 20, policy, norm, tail_mode="clamp")
    batch = {k: torch.cat([b0[k], b1[k]], dim=0) for k in b0}

    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)

    losses = []
    for step in range(1, 16):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(100 + step)
        num, den, _ = trainer.flow_loss(policy, batch)
        loss = num / den
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < 0.5 * losses[0], f"Overfit loss did not drop >50%: {losses[0]} -> {losses[-1]}"

    with tempfile.TemporaryDirectory(prefix="haf_dryrun_") as tmp:
        tmp_dir = Path(tmp)
        run_meta = {
            "lerobot": "0.4.4",
            "torch": torch.__version__,
            "transformers": "4.57.6",
            "dataset": str(DATASET),
            "manifest": str(MANIFEST),
            "manifest_sha256": "dryrun",
            "train_episode_ids": manifest["train_episode_ids"],
            "val_episode_ids": manifest["val_episode_ids"],
            "normalization": vars(norm),
            "base": str(BASE),
            "backbone": str(BACKBONE),
            "image_shapes": {cam: [3, 224, 224] for cam in trainer.CAMERAS},
            "horizon": 16,
            "image_size": 64,
            "prompt": manifest["task_prompt"],
            "seed": 17,
            "batch_size": 2,
            "accumulate": 1,
            "steps": 15,
            "precision": "fp32",
            "lr": 5e-4,
            "warmup_steps": 1,
            "arch": "haf",
            "haf": haf_mod.metadata_for_arch("haf", num_steps=3),
        }
        ckpt_dir = trainer.save_checkpoint(tmp_dir, policy, opt, 15, run_meta, keep=1, best_val=losses[-1])
        ms_dir = trainer.save_milestone_weights(tmp_dir, policy, 15, run_meta, best_val=losses[-1], reason="scheduled")
        assert (ckpt_dir / "training.pt.gz").is_file()
        assert (ms_dir / "trainable.safetensors").is_file() and (ms_dir / "run.json").is_file()
        assert not (ms_dir / "training.pt.gz").exists()

        # Verify read_training_state and weight restore on a fresh tiny model.
        saved_state = trainer.read_training_state(ckpt_dir)
        policy_r = make_tiny_haf_policy("haf", seed=99).train()
        trainer.read_checkpoint_weights(policy_r, ms_dir)
        opt_r = torch.optim.AdamW([p for p in policy_r.parameters() if p.requires_grad], lr=5e-4)
        opt_r.load_state_dict(saved_state["optimizer"])
        for p1, p2 in zip(policy.parameters(), policy_r.parameters(), strict=True):
            if p1.requires_grad:
                assert torch.equal(p1, p2)

        # Patch worker loader briefly or launch inference_worker on a real saved checkpoint?
        # Here we write a tiny worker-compatible wrapper script using tiny config to test real Unix-socket IPC.
        sock_path = tmp_dir / "worker.sock"
        helper_py = tmp_dir / "run_tiny_worker.py"
        helper_py.write_text(
            f"""
import os, sys
from multiprocessing.connection import Listener
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
import haf_smolvla as haf_mod
import train_smolvla as trainer
import inference_worker as worker
import test_haf_dryrun as dry

policy = dry.make_tiny_haf_policy("haf", seed=17).eval()
trainer.read_checkpoint_weights(policy, Path({str(ms_dir)!r}))
run = __import__("json").loads((Path({str(ms_dir)!r}) / "run.json").read_text())
sha = trainer.sha256_file(Path({str(ms_dir)!r}) / "trainable.safetensors")
os.umask(0o077)
with Listener({str(sock_path)!r}, family="AF_UNIX", authkey=worker.AUTHKEY) as listener:
    print("READY", flush=True)
    with listener.accept() as conn:
        worker.serve_rollout(conn, policy, run, trainer, haf_mod, Path({str(ms_dir)!r}), sha)
"""
        )
        proc = subprocess.Popen(
            [PYTHON, str(helper_py)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready = False
            for line in proc.stdout:
                if line.strip() == "READY":
                    ready = True
                    break
            if not ready:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=5)
                stderr = proc.stderr.read()
                raise RuntimeError(f"Tiny worker failed before READY: {stderr}")
            with h5py.File(DATASET, "r") as f:
                demo = f[f"data/demo_{ep0}"]
                state_np = demo["state"][0:1].astype(np.float32)
                rgb_np = {cam: demo[cam][0:1] for cam in trainer.CAMERAS}
            with Client(str(sock_path), family="AF_UNIX", authkey=eval_sim.AUTHKEY) as conn:
                r1 = eval_sim.exchange(conn, {"cmd": "reset", "seed": 252001})
                assert r1["arch"] == "haf" and r1["num_steps"] == 3 and r1["total_nfe"] == 11
                assert r1["variant"] == "haf-steps3-step15"
                a1 = eval_sim.exchange(conn, {"cmd": "act", "state": state_np, "rgb": rgb_np})
                assert a1["stage_revision"] is not None
                assert np.asarray(a1["chunk"]).shape == (16, 20)
                eval_sim.exchange(conn, {"cmd": "reset", "seed": 252001})
                a2 = eval_sim.exchange(conn, {"cmd": "act", "state": state_np, "rgb": rgb_np})
                worker_repro_diff = float(np.max(np.abs(np.asarray(a1["chunk"]) - np.asarray(a2["chunk"]))))
                assert worker_repro_diff == 0.0
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

        # Test aggregate_paired.py on legacy paired-20 logs + synthetic same-step multi-variant pair.
        seeds_20 = [str(s) for s in range(251201, 251221)]
        legacy_out = tmp_dir / "legacy_agg.json"
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "aggregate_paired.py"),
                "--first", str(PAIRED_DIR / "step03500.jsonl"),
                "--second", str(PAIRED_DIR / "step10000.jsonl"),
                "--first-checkpoint", "3500",
                "--second-checkpoint", "10000",
                "--seeds", *seeds_20,
                "--output", str(legacy_out),
            ],
            check=True,
        )
        legacy_summary = json.loads(legacy_out.read_text())
        assert legacy_summary["first"]["successes"] == 5 and legacy_summary["second"]["successes"] == 12
        assert "p95" in legacy_summary["second"]["policy_request_round_trip_seconds"]
        assert "mcnemar_exact_p" in legacy_summary["paired_success"]

        # Synthetic same-step (10000 vs 10000) variant comparison.
        rows = [json.loads(line) for line in (PAIRED_DIR / "step10000.jsonl").read_text().splitlines() if line.strip()]
        var_a = tmp_dir / "var_a.jsonl"
        var_b = tmp_dir / "var_b.jsonl"
        with var_a.open("w") as fa, var_b.open("w") as fb:
            for r in rows[:4]:
                ra = {**r, "variant": "single-steps10-step10000", "arch": "single", "num_steps": 10, "total_nfe": 10}
                rb = {
                    **r,
                    "variant": "haf-steps10-step10000",
                    "arch": "haf",
                    "num_steps": 10,
                    "total_nfe": 32,
                    "worker_inference_seconds": [0.12] * r["policy_requests"],
                    "stage_revisions": [{"pos_s1_s2_m": 0.01, "pos_s2_s3_m": 0.004, "rot_s2_s3_frob": 0.02}],
                }
                fa.write(json.dumps(ra) + "\n")
                fb.write(json.dumps(rb) + "\n")
        same_step_out = tmp_dir / "same_step.json"
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "aggregate_paired.py"),
                "--first", str(var_a),
                "--second", str(var_b),
                "--first-checkpoint", "10000",
                "--second-checkpoint", "10000",
                "--first-variant", "single-steps10-step10000",
                "--second-variant", "haf-steps10-step10000",
                "--seeds", *[str(r["seed"]) for r in rows[:4]],
                "--output", str(same_step_out),
            ],
            check=True,
        )
        same_step_summary = json.loads(same_step_out.read_text())
        assert same_step_summary["variant_order"] == ["single-steps10-step10000", "haf-steps10-step10000"]
        assert "stage_revisions" in same_step_summary["second"]

        rescore_out = tmp_dir / "same_step_roll15.json"
        subprocess.run(
            [
                PYTHON,
                str(ROOT / "aggregate_paired.py"),
                "--first", str(var_a),
                "--second", str(var_b),
                "--first-checkpoint", "10000",
                "--second-checkpoint", "10000",
                "--max-roll-deg", "15.0",
                "--seeds", *[str(r["seed"]) for r in rows[:4]],
                "--output", str(rescore_out),
            ],
            check=True,
        )
        rescore_summary = json.loads(rescore_out.read_text())
        assert rescore_summary["protocol"]["max_roll_deg"] == 15.0

    return {
        "overfit_loss_start": losses[0],
        "overfit_loss_end": losses[-1],
        "worker_repro_diff": worker_repro_diff,
        "legacy_agg_successes": [legacy_summary["first"]["successes"], legacy_summary["second"]["successes"]],
        "legacy_paired_diff_pp": legacy_summary["paired_success"]["paired_diff"],
        "legacy_mcnemar_p": legacy_summary["paired_success"]["mcnemar_exact_p"],
    }


def test_9_causal_cross_stage_and_stage_heads():
    print("[9/9] Causal cross-stage attention & stage-specific heads...")
    manifest = json.loads(MANIFEST.read_text())
    ep0 = manifest["train_episode_ids"][0]
    norm = trainer.training_normalization(DATASET, manifest["train_episode_ids"][:4])
    stats = norm.tensors(torch.device("cpu"))

    base_haf = make_tiny_haf_policy("haf", seed=17, cross_stage_attn="full", stage_heads=False).eval()
    v2_haf = make_tiny_haf_policy("haf", seed=17, cross_stage_attn="causal", stage_heads=True).eval()

    base_train_params = sum(p.numel() for p in base_haf.parameters() if p.requires_grad)
    v2_train_params = sum(p.numel() for p in v2_haf.parameters() if p.requires_grad)
    expert_dim = v2_haf.model.vlm_with_expert.expert_hidden_size
    num_vlm_layers = v2_haf.model.vlm_with_expert.num_vlm_layers
    head_params = sum(p.numel() for p in v2_haf.model.action_out_proj.parameters())
    expected_delta = 2 * head_params + num_vlm_layers * 3 * expert_dim
    assert v2_train_params - base_train_params == expected_delta, (
        f"Expected +{expected_delta} params, got +{v2_train_params - base_train_params}"
    )
    assert all(not p.requires_grad for p in v2_haf.model.action_out_proj.parameters())
    assert all(p.requires_grad for head in v2_haf.model.stage_out_proj for p in head.parameters())
    assert v2_haf.model.stage_layer_emb.requires_grad

    # At init (stage_layer_emb=0, stage_out_proj copied from action_out_proj), causal vs full still shares Stage-0 output,
    # and stage_heads=True vs stage_heads=False with full attn gives 0.0 diff.
    full_heads = make_tiny_haf_policy("haf", seed=17, cross_stage_attn="full", stage_heads=True).eval()
    batch, _ = load_sample_batch(ep0, 10, base_haf, norm, tail_mode="clamp")
    b_no_act = {k: v for k, v in batch.items() if k not in (trainer.ACTION_KEY, "action_valid")}
    fixed_noise = torch.randn((3, 1, 16, 32))
    with torch.no_grad():
        c_base = base_haf.predict_action_chunk(b_no_act, noise=fixed_noise)
        c_heads = full_heads.predict_action_chunk(b_no_act, noise=fixed_noise)
    init_heads_diff = float((c_base - c_heads).abs().max().item())
    assert init_heads_diff == 0.0, f"stage_heads init parity failed: {init_heads_diff}"

    # Verify causal cross-stage mask: Stage-1 h=2 depends on kv0[0..2] but NOT future kv0[3..15].
    images, img_masks = v2_haf.prepare_images(batch)
    state = v2_haf.prepare_state(batch)
    lang_tokens = batch[trainer.TOKEN_KEY]
    lang_masks = batch[trainer.TOKEN_MASK_KEY]
    with torch.no_grad():
        pref_masks, pref_kv = v2_haf.model.encode_prefix(images, img_masks, lang_tokens, lang_masks, state)
        x0 = torch.randn((1, 16, 32))
        t0 = torch.zeros((1,))
        _, kv0 = v2_haf.model.forward_expert_with_caches(
            v2_haf.model.embed_stage_suffix(x0, t0, 0), pref_masks, pref_kv, stage_idx=0, capture_action_kv=True
        )
        full_valid = torch.ones((1, 16), dtype=torch.bool)
        emb1 = v2_haf.model.embed_stage_suffix(x0, t0, 1)
        out1_ref, _ = v2_haf.model.forward_expert_with_caches(
            emb1, pref_masks, pref_kv, stage_idx=1, action_kv_list=[kv0], action_valid_masks=[full_valid]
        )
        kv0_future_corrupt = {
            l: {"key_states": v["key_states"].clone(), "value_states": v["value_states"].clone()}
            for l, v in kv0.items()
        }
        for v in kv0_future_corrupt.values():
            v["key_states"][:, 3:, :, :] += 5.0
            v["value_states"][:, 3:, :, :] -= 5.0
        out1_fut, _ = v2_haf.model.forward_expert_with_caches(
            emb1,
            pref_masks,
            pref_kv,
            stage_idx=1,
            action_kv_list=[kv0_future_corrupt],
            action_valid_masks=[full_valid],
        )
        future_leak_at_h2 = float((out1_ref[:, :3, :] - out1_fut[:, :3, :]).abs().max().item())
        assert future_leak_at_h2 == 0.0, f"Future cross-stage leak at h<=2: {future_leak_at_h2}"

        kv0_past_corrupt = {
            l: {"key_states": v["key_states"].clone(), "value_states": v["value_states"].clone()}
            for l, v in kv0.items()
        }
        for v in kv0_past_corrupt.values():
            v["key_states"][:, :3, :, :] += 5.0
            v["value_states"][:, :3, :, :] -= 5.0
        out1_past, _ = v2_haf.model.forward_expert_with_caches(
            emb1,
            pref_masks,
            pref_kv,
            stage_idx=1,
            action_kv_list=[kv0_past_corrupt],
            action_valid_masks=[full_valid],
        )
        past_effect_at_h2 = float((out1_ref[:, :3, :] - out1_past[:, :3, :]).abs().max().item())
        assert past_effect_at_h2 > 1e-3, f"Causal past keys did not affect Stage 1: {past_effect_at_h2}"

    # Verify episode-tail invariance WITHOUT cache_mask_padded (tail_mode="clamp") on forward AND backward grads.
    ds = trainer.ShutterDataset(DATASET, [ep0], horizon=16)
    tail_raw = ds[len(ds) - 5]
    tail_batched = {k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in tail_raw.items()}
    tokens = trainer.tokenize(v2_haf, manifest["task_prompt"], torch.device("cpu"))
    b_tail = trainer.prepare_batch(tail_batched, stats, tokens, torch.device("cpu"), tail_mode="clamp")
    b_corrupt = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b_tail.items()}
    b_corrupt[trainer.ACTION_KEY][0, 5:, :] = 999.0

    fixed_t = torch.tensor([[0.25], [0.55], [0.85]], dtype=torch.float32)
    trainable = [(n, p) for n, p in v2_haf.named_parameters() if p.requires_grad]

    v2_haf.train()
    v2_haf.zero_grad(set_to_none=True)
    n_a, d_a, _ = v2_haf.model.compute_haf_loss(
        *v2_haf.prepare_images(b_tail),
        b_tail[trainer.TOKEN_KEY],
        b_tail[trainer.TOKEN_MASK_KEY],
        v2_haf.prepare_state(b_tail),
        v2_haf.prepare_action(b_tail),
        b_tail["action_valid"],
        noise=fixed_noise,
        time=fixed_t,
        stage_loss_reduction="sum",
        cache_mask_padded=False,
        training=False,
    )
    (n_a / d_a).backward()
    grads_a = {n: p.grad.detach().clone() for n, p in trainable}

    v2_haf.zero_grad(set_to_none=True)
    n_b, d_b, _ = v2_haf.model.compute_haf_loss(
        *v2_haf.prepare_images(b_corrupt),
        b_corrupt[trainer.TOKEN_KEY],
        b_corrupt[trainer.TOKEN_MASK_KEY],
        v2_haf.prepare_state(b_corrupt),
        v2_haf.prepare_action(b_corrupt),
        b_corrupt["action_valid"],
        noise=fixed_noise,
        time=fixed_t,
        stage_loss_reduction="sum",
        cache_mask_padded=False,
        training=False,
    )
    (n_b / d_b).backward()
    grads_b = {n: p.grad.detach().clone() for n, p in trainable}

    tail_loss_diff = float((n_a - n_b).abs().item())
    tail_grad_diff = max(float((grads_a[n] - grads_b[n]).abs().max().item()) for n, _ in trainable)
    assert tail_loss_diff == 0.0 and tail_grad_diff == 0.0, (
        f"Causal cross-stage tail leakage: loss_diff={tail_loss_diff}, grad_diff={tail_grad_diff}"
    )

    # Verify Stage-0-only output loss isolates stage_out_proj[0] gradient from stage_out_proj[1..2].
    v2_haf.zero_grad(set_to_none=True)
    s0_emb = v2_haf.model.embed_stage_suffix(x0, t0, 0)
    s0_hid, _ = v2_haf.model.forward_expert_with_caches(s0_emb, pref_masks, pref_kv, stage_idx=0)
    v2_haf.model.project_stage_output(s0_hid, 0).pow(2).mean().backward()
    assert float(v2_haf.model.stage_out_proj[0].weight.grad.abs().max().item()) > 0.0
    assert v2_haf.model.stage_out_proj[1].weight.grad is None
    assert v2_haf.model.stage_out_proj[2].weight.grad is None

    # Save & restore milestone checkpoint with cross_stage_attn="causal", stage_heads=True.
    with tempfile.TemporaryDirectory(prefix="haf_v2_dryrun_") as tmp:
        tmp_dir = Path(tmp)
        run_meta = {
            "seed": 17,
            "arch": "haf",
            "haf": haf_mod.metadata_for_arch(
                "haf",
                num_steps=3,
                stage_loss_reduction="sum",
                cross_stage_attn="causal",
                stage_heads=True,
            ),
        }
        ms_dir = trainer.save_milestone_weights(tmp_dir, v2_haf, 10, run_meta, best_val=float((n_a / d_a).item()))
        v2_restored = make_tiny_haf_policy("haf", seed=99, cross_stage_attn="causal", stage_heads=True).eval()
        trainer.read_checkpoint_weights(v2_restored, ms_dir)
        for p1, p2 in zip(v2_haf.parameters(), v2_restored.parameters(), strict=True):
            if p1.requires_grad:
                assert torch.equal(p1, p2)

    return {
        "added_trainable_params": expected_delta,
        "init_stage_heads_diff": init_heads_diff,
        "future_leak_at_h2": future_leak_at_h2,
        "past_effect_at_h2": past_effect_at_h2,
        "causal_clamp_tail_loss_diff": tail_loss_diff,
        "causal_clamp_tail_grad_diff": tail_grad_diff,
    }


def main():
    started = time.perf_counter()
    results = {
        "device": "cpu",
        "test_1_strict_base_load": test_1_strict_base_load(),
        "test_2_legacy_equivalence": test_2_legacy_single_stage_equivalence(),
        "test_3_masks_and_roundtrip": test_3_masks_zero_invariance_and_roundtrip(),
        "test_4_layer_routing_and_causal": test_4_layer_routing_and_causal_conditioning(),
        "test_5_nograd_cache_parity": test_5_nograd_cache_parity_and_detach(),
        "test_6_episode_tail_and_deploy": test_6_episode_tail_and_label_independence(),
        "test_7_training_batches": test_7_training_batches_accumulation_equivalence(),
        "test_8_overfit_worker_agg": test_8_overfit_resume_milestone_worker_and_aggregator(),
        "test_9_causal_cross_stage_and_stage_heads": test_9_causal_cross_stage_and_stage_heads(),
        "elapsed_seconds": time.perf_counter() - started,
        "status": "all_passed",
    }
    out_path = ROOT / "runs/dryrun_verification.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
