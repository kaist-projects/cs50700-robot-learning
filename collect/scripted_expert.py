"""Scripted expert for the camera-shutter task: the left hand picks up the camera and aims it at the subject, and the
right hand presses the shutter.

Each hand target is a sum of overlapping minimum-jerk submovements in the world frame, and every submovement moves
position and orientation together. This addresses the usual problems of scripted demos:
- Idle holds: submovements overlap, so a hand rarely stops, and the recorder ends the episode at the first press.
- Identical paths: waypoints, timing, and the aim pose are sampled per episode, and smooth noise perturbs free-space
  motion while the clean target is kept as the label (DART-style).
- Built-in staging: no segment moves position first and orientation later, so the data does not already follow the
  position -> orientation -> gripper split that the method under test introduces.

The plan reads the scene once after reset and again at lift and press time, so it adapts to where the camera actually
is. While the camera is held, the hand target follows the measured grasp, so the camera stays on its path and level
even if it slips in the fingers; while pressing, the expert watches the shutter and pushes deeper until it is down.
"""

import math
import random
from dataclasses import dataclass

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

from common import camera, franka
from tasks.camera_shutter import OUTCOME

FINGERTIP_BELOW_HAND = 0.1034  # panda_hand origin to the fingertip centre, along the hand's +z
BUTTON_HEAD_HEIGHT = 0.0048  # shutter_button link origin to the top of its head (camera.usda)
GRASP_X_IN_PROP = 0.0005  # centre of the 35 mm body thickness, where the fingers close


@dataclass(frozen=True)
class ExpertSettings:
    """Ranges sampled once per episode (uniform), and the injected noise. Lengths in metres, times in seconds.

    Prop-frame values follow camera.usda: origin at the bottom centre, lens along +x, width along y, z up.
    """

    # Left hand: reach above the left end of the body, descend, close, then lift and aim.
    grasp_y_in_prop: tuple[float, float] = (0.050, 0.056)  # fingers stay clear of the lens (|y - 0.0099| < 0.035)
    grasp_z_in_prop: tuple[float, float] = (0.042, 0.050)
    pregrasp_height: tuple[float, float] = (0.06, 0.10)
    reach_s: tuple[float, float] = (1.6, 2.4)
    descend_s: tuple[float, float] = (0.8, 1.2)
    descend_overlap: tuple[float, float] = (0.0, 0.3)  # fraction of the reach still left when the descent starts
    close_at: tuple[float, float] = (0.8, 1.0)  # fraction of the descent at which the left gripper closes
    lift_delay_s: tuple[float, float] = (0.15, 0.4)
    grasp_tracking_blend: float = 0.2  # per-step low-pass on the measured grasp (time constant about 0.25 s)
    # Aim: the lens is placed in this box (env frame) and pointed at the subject, upright.
    lens_x: tuple[float, float] = (0.30, 0.42)
    lens_y: tuple[float, float] = (-0.06, 0.06)
    lens_z: tuple[float, float] = (0.18, 0.28)
    aim_s: tuple[float, float] = (2.4, 3.4)  # the move and turn to the aim pose
    rise_s: tuple[float, float] = (1.2, 2.0)  # the rise to the aim height, which starts at lift time
    turn_delay: tuple[float, float] = (0.1, 0.4)  # fraction of the rise elapsed when the move and turn start
    # Right hand: approach above the button while the camera is still moving, close, then press along the button axis.
    right_start: tuple[float, float] = (0.2, 0.6)  # fraction of the aim elapsed when the right hand starts
    approach_s: tuple[float, float] = (1.6, 2.4)
    prepress_height: tuple[float, float] = (0.03, 0.06)
    right_close_at: tuple[float, float] = (0.2, 0.8)  # fraction of the approach at which the right gripper closes
    press_s: tuple[float, float] = (0.8, 1.3)
    press_overlap: tuple[float, float] = (0.0, 0.3)
    press_depth: tuple[float, float] = (0.004, 0.006)  # fingertip target below the released button top
    # If the button is not down when the press ends (the camera gives a little in the grasp), push deeper in steps.
    push_step: float = 0.0015
    push_step_s: float = 0.3
    max_pushes: int = 6
    # Noise on executed targets: an Ornstein-Uhlenbeck process, faded to zero near contact.
    noise_pos: float = 0.004
    noise_rot: float = 0.03
    noise_tau_s: float = 0.5


EXPERT = ExpertSettings()


def min_jerk(tau: float) -> float:
    """Minimum-jerk progress from 0 to 1, with zero velocity and acceleration at both ends."""
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10.0 - 15.0 * tau + 6.0 * tau**2)


def bump(t: float, start: float, duration: float) -> float:
    """Half-sine window that is 0 outside [start, start + duration] and 1 at its middle."""
    tau = (t - start) / duration
    return math.sin(math.pi * tau) if 0.0 < tau < 1.0 else 0.0


class PoseTrajectory:
    """A world-frame pose that starts at (pos, quat) and moves by overlapping minimum-jerk submovements.

    Each submovement is a fixed displacement and rotation, so overlapping ones blend into one smooth motion and, once
    all have finished, the pose is exactly the last target. Tensors are (1, 3) positions and (1, 4) xyzw quaternions.
    """

    def __init__(self, pos: torch.Tensor, quat: torch.Tensor):
        self.start_pos, self.start_quat = pos.clone(), quat.clone()
        self.end_pos, self.end_quat = pos.clone(), quat.clone()
        self.end_s = 0.0
        self._moves: list[tuple[float, float, torch.Tensor, torch.Tensor]] = []

    def move_to(self, pos: torch.Tensor, quat: torch.Tensor, start_s: float, duration_s: float) -> None:
        """Add a submovement from where the earlier ones end to (pos, quat), turning the short way."""
        delta_quat = math_utils.quat_unique(math_utils.quat_mul(quat, math_utils.quat_inv(self.end_quat)))
        self._moves.append((start_s, duration_s, pos - self.end_pos, math_utils.axis_angle_from_quat(delta_quat)))
        self.end_pos, self.end_quat = pos.clone(), quat.clone()
        self.end_s = max(self.end_s, start_s + duration_s)

    def at(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        pos, quat = self.start_pos.clone(), self.start_quat.clone()
        for start_s, duration_s, delta_pos, delta_rot in self._moves:
            progress = min_jerk((t - start_s) / duration_s)
            if progress == 0.0:
                continue
            pos = pos + progress * delta_pos
            quat = math_utils.quat_mul(_quat_from_rotvec(progress * delta_rot), quat)
        return pos, quat


class ScriptedExpert:
    """Plans one episode from the scene right after reset and returns (clean, executed) 16D actions step by step."""

    def __init__(self, env: ManagerBasedRLEnv, seed: int, noise_scale: float = 1.0, settings: ExpertSettings = EXPERT):
        self.env = env
        self.dt = env.step_dt
        self.noise_scale = noise_scale
        self.cfg = settings
        self._rng = random.Random(seed)
        self._noise_gen = torch.Generator(device="cpu").manual_seed(seed)
        self._noise = {arm: torch.zeros(1, 6) for arm in ("left", "right")}
        device = env.device

        prop_pos, prop_quat = _body_pose_w(env.scene["camera_prop"], "body")
        button_pos, _ = _body_pose_w(env.scene["camera_prop"], "shutter_button")
        button_origin, _ = math_utils.subtract_frame_transforms(prop_pos, prop_quat, button_pos)
        self.button_top_in_prop = button_origin + torch.tensor([[0.0, 0.0, BUTTON_HEAD_HEIGHT]], device=device)
        self.lens_in_prop = torch.tensor([env.cfg.scene.lens_cam.offset.pos], device=device)
        target_prim = env.cfg.observations.policy.lens_aim_error.params["target_prim"]
        self.subject_w = env.scene.env_origins[:1] + camera._prim_position_in_env(env, target_prim)
        # Horizontal direction from the left arm's base toward the right arm's.
        left_base = env.scene["robot_left"].data.root_pos_w.torch[:1]
        base_gap = env.scene["robot_right"].data.root_pos_w.torch[:1] - left_base
        base_gap[:, 2] = 0.0
        self.left_to_right = math_utils.normalize(base_gap)

        self._plan_left(prop_pos, prop_quat)
        self._plan_right()

    # Planning

    def _plan_left(self, prop_pos: torch.Tensor, prop_quat: torch.Tensor) -> None:
        """Reach above the left end of the camera body, descend, and close on the way down; sample the aim pose."""
        c, s = self.cfg, self._sample
        hand_pos, hand_quat = _body_pose_w(self.env.scene["robot_left"], "panda_hand")
        device = prop_pos.device
        prop_x = math_utils.matrix_from_quat(prop_quat)[..., 0]
        down = torch.tensor([[0.0, 0.0, -1.0]], device=device)
        grasp_quat = _hand_quat(approach=down, finger_axis=prop_x, wrist_cam_toward=self.left_to_right)
        grasp_tcp_in_prop = torch.tensor(
            [[GRASP_X_IN_PROP, s(c.grasp_y_in_prop), s(c.grasp_z_in_prop)]], device=device
        )
        grasp_tcp, _ = math_utils.combine_frame_transforms(prop_pos, prop_quat, grasp_tcp_in_prop)
        grasp_pos = _hand_pos_for_tcp(grasp_tcp, grasp_quat)
        pregrasp_pos = grasp_pos - s(c.pregrasp_height) * down

        self.left = PoseTrajectory(hand_pos, hand_quat)
        reach_s, descend_s = s(c.reach_s), s(c.descend_s)
        self.left.move_to(pregrasp_pos, grasp_quat, 0.0, reach_s)
        descend_start = reach_s * (1.0 - s(c.descend_overlap))
        self.left.move_to(grasp_pos, grasp_quat, descend_start, descend_s)
        self.left_close_s = descend_start + s(c.close_at) * descend_s
        self.lift_s = self.left.end_s + s(c.lift_delay_s)
        self.left_noise_windows = [(0.0, reach_s)]

        # The camera's path from wherever the grasp leaves it to an aim pose sampled now: it starts rising at lift
        # time, and partway up it starts moving and turning toward the aim pose.
        self.rise_s = s(c.rise_s)
        self.aim_s = s(c.aim_s)
        self.turn_start_s = self.lift_s + s(c.turn_delay) * self.rise_s
        self.aimed_s = max(self.lift_s + self.rise_s, self.turn_start_s + self.aim_s)
        lens_w = torch.tensor([[s(c.lens_x), s(c.lens_y), s(c.lens_z)]], device=device)
        self.prop_aim_quat = _upright_quat_facing(self.subject_w - lens_w)
        self.prop_aim_pos = lens_w - math_utils.quat_apply(self.prop_aim_quat, self.lens_in_prop)
        self.prop_path: PoseTrajectory | None = None  # built at lift time from the camera's actual pose
        self.left_noise_windows.append((self.lift_s, 0.8 * (self.aimed_s - self.lift_s)))

    def _plan_right(self) -> None:
        """Approach above where the button will be once the camera is aimed; the press is added later."""
        c, s = self.cfg, self._sample
        hand_pos, hand_quat = _body_pose_w(self.env.scene["robot_right"], "panda_hand")
        button_top, button_axis, press_quat = self._button_target(self.prop_aim_pos, self.prop_aim_quat)
        prepress_pos = _hand_pos_for_tcp(button_top + s(c.prepress_height) * button_axis, press_quat)

        self.right = PoseTrajectory(hand_pos, hand_quat)
        approach_start = self.lift_s + s(c.right_start) * (self.aimed_s - self.lift_s)
        # Arrive no earlier than shortly before the camera is aimed, so the hand never waits in its path.
        approach_s = max(s(c.approach_s), self.aimed_s - 0.2 - approach_start)
        self.right.move_to(prepress_pos, press_quat, approach_start, approach_s)
        self.right_close_s = approach_start + s(c.right_close_at) * approach_s
        self.press_s = s(c.press_s)
        # The press target is read from the camera when the press starts, so it must start once the camera is aimed.
        self.press_start = max(approach_start + approach_s * (1.0 - s(c.press_overlap)), self.aimed_s + 0.1)
        self.press_depth = s(c.press_depth)
        self.press_added = False
        self.pushes = 0
        self.right_noise_windows = [(approach_start, approach_s)]

    def _button_target(
        self, prop_pos: torch.Tensor, prop_quat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Released button top, its press axis (prop +z), and a hand orientation pointing down that axis."""
        button_top, _ = math_utils.combine_frame_transforms(prop_pos, prop_quat, self.button_top_in_prop)
        prop_axes = math_utils.matrix_from_quat(prop_quat)
        button_axis = prop_axes[..., 2]
        # Fingers along the lens axis keep the hand's 6 cm thickness, not its 20 cm length, next to the left hand.
        press_quat = _hand_quat(
            approach=-button_axis, finger_axis=prop_axes[..., 0], wrist_cam_toward=-self.left_to_right
        )
        return button_top, button_axis, press_quat

    # Acting

    def act(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the clean expert action (the label) and the noisy action to execute, both 16D for the env."""
        t = step * self.dt
        left_pos, left_quat = self._left_target(t)
        right_pos, right_quat = self._right_target(t)
        left_grip = franka.GRIPPER_CLOSE if t >= self.left_close_s else franka.GRIPPER_OPEN
        right_grip = franka.GRIPPER_CLOSE if t >= self.right_close_s else franka.GRIPPER_OPEN

        clean = self._compose(left_pos, left_quat, left_grip, right_pos, right_quat, right_grip)
        if self.noise_scale <= 0.0:
            return clean, clean
        left_pos, left_quat = self._perturb("left", left_pos, left_quat, self._window(t, self.left_noise_windows))
        right_pos, right_quat = self._perturb("right", right_pos, right_quat, self._window(t, self.right_noise_windows))
        return clean, self._compose(left_pos, left_quat, left_grip, right_pos, right_quat, right_grip)

    def _left_target(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        if t < self.lift_s:
            return self.left.at(t)
        if self.prop_path is None:
            self._start_lift()
        else:
            self._track_grasp(t)
        prop_pos, prop_quat = self.prop_path.at(t)
        return math_utils.combine_frame_transforms(prop_pos, prop_quat, self.hand_in_prop_pos, self.hand_in_prop_quat)

    def _track_grasp(self, t: float) -> None:
        """Move the grasp used for the hand target from the planned one to the measured one.

        The planned grasp assumes the hand reached its commanded pose, but after a large wrist turn the hand can still
        lag by over 10 degrees when the fingers close, and later the camera can slip, mostly rolling about the finger
        axis when it is turned or pressed. With the measured grasp, the hand target is wherever the hand must be for
        the camera itself to follow its path, so the hand turns back against a slip, as a person straightens a camera
        that tilts in their hand. The switch is phased in over the rise with a minimum-jerk weight, because switching
        at once would jerk the wrist; the measurement is low-passed against contact jitter.
        """
        pos, quat = self._measured_grasp()
        blend = self.cfg.grasp_tracking_blend
        self._grasp_pos = (1.0 - blend) * self._grasp_pos + blend * pos
        self._grasp_quat = math_utils.quat_slerp(self._grasp_quat[0], quat[0], blend).unsqueeze(0)
        weight = min_jerk((t - self.lift_s) / self.rise_s)
        planned_pos, planned_quat = self._planned_grasp
        self.hand_in_prop_pos = (1.0 - weight) * planned_pos + weight * self._grasp_pos
        self.hand_in_prop_quat = math_utils.quat_slerp(planned_quat[0], self._grasp_quat[0], weight).unsqueeze(0)

    def _measured_grasp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The left hand's pose in the camera frame, as the simulator has it now."""
        prop_pos, prop_quat = _body_pose_w(self.env.scene["camera_prop"], "body")
        hand_pos, hand_quat = _body_pose_w(self.env.scene["robot_left"], "panda_hand")
        return math_utils.subtract_frame_transforms(prop_pos, prop_quat, hand_pos, hand_quat)

    def _start_lift(self) -> None:
        """Fix the grasp as measured now and plan the camera's path: rise first, then move and turn to the aim pose."""
        prop_pos, prop_quat = _body_pose_w(self.env.scene["camera_prop"], "body")
        hand_pos, hand_quat = self.left.at(self.lift_s)  # last commanded target, so the action stays continuous
        self.hand_in_prop_pos, self.hand_in_prop_quat = math_utils.subtract_frame_transforms(
            prop_pos, prop_quat, hand_pos, hand_quat
        )
        self._planned_grasp = (self.hand_in_prop_pos.clone(), self.hand_in_prop_quat.clone())
        self._grasp_pos, self._grasp_quat = self._measured_grasp()
        self.prop_path = PoseTrajectory(prop_pos, prop_quat)
        risen = prop_pos.clone()
        risen[:, 2] = self.prop_aim_pos[:, 2]
        self.prop_path.move_to(risen, prop_quat, self.lift_s, self.rise_s)
        self.prop_path.move_to(self.prop_aim_pos, self.prop_aim_quat, self.turn_start_s, self.aim_s)

    def _right_target(self, t: float) -> tuple[torch.Tensor, torch.Tensor]:
        if t >= self.press_start and not self.press_added:
            # Press along the button axis of the camera as it is now, not as planned.
            prop_pos, prop_quat = _body_pose_w(self.env.scene["camera_prop"], "body")
            button_top, button_axis, press_quat = self._button_target(prop_pos, prop_quat)
            press_pos = _hand_pos_for_tcp(button_top - self.press_depth * button_axis, press_quat)
            self.right.move_to(press_pos, press_quat, self.press_start, self.press_s)
            self.press_added = True
        next_push_s = self.press_start + self.press_s + self.pushes * self.cfg.push_step_s
        if self.press_added and t >= next_push_s and self.pushes < self.cfg.max_pushes and not self._shutter_down():
            # Like a person pressing harder until the shutter clicks: a little deeper along the current button axis.
            _, prop_quat = _body_pose_w(self.env.scene["camera_prop"], "body")
            button_axis = math_utils.matrix_from_quat(prop_quat)[..., 2]
            deeper = self.right.end_pos - self.cfg.push_step * button_axis
            self.right.move_to(deeper, self.right.end_quat, next_push_s, self.cfg.push_step_s)
            self.pushes += 1
        return self.right.at(t)

    def _shutter_down(self) -> bool:
        shutter = self.env.scene["camera_prop"].data.joint_pos.torch[0, 0].item()
        return shutter <= -OUTCOME.shutter_press_depth_m

    def _compose(self, left_pos, left_quat, left_grip, right_pos, right_quat, right_grip) -> torch.Tensor:
        left_pose = _pose_in_base(self.env.scene["robot_left"], left_pos, left_quat)
        right_pose = _pose_in_base(self.env.scene["robot_right"], right_pos, right_quat)
        return franka.compose_action(left_pose, left_grip, right_pose, right_grip)

    # Noise

    def _window(self, t: float, windows: list[tuple[float, float]]) -> float:
        return max(bump(t, start, duration) for start, duration in windows)

    def _perturb(
        self, arm: str, pos: torch.Tensor, quat: torch.Tensor, window: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step the arm's unit-variance OU process and add it, scaled by the window, to the target pose."""
        decay = self.dt / self.cfg.noise_tau_s
        kick = torch.randn(1, 6, generator=self._noise_gen)
        self._noise[arm] = (1.0 - decay) * self._noise[arm] + math.sqrt(2.0 * decay) * kick
        scale = self.noise_scale * window
        noise = self._noise[arm].to(pos.device)
        pos = pos + scale * self.cfg.noise_pos * noise[:, :3]
        quat = math_utils.quat_mul(_quat_from_rotvec(scale * self.cfg.noise_rot * noise[:, 3:]), quat)
        return pos, quat

    def _sample(self, bounds: tuple[float, float]) -> float:
        return self._rng.uniform(*bounds)


# Frame helpers, all with a leading batch dimension of 1.


def _body_pose_w(asset, body_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    body = asset.find_bodies(body_name)[0][0]
    return asset.data.body_pos_w.torch[:1, body].clone(), asset.data.body_quat_w.torch[:1, body].clone()


def _pose_in_base(robot, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """World-frame hand pose as the 7D xyz + xyzw target the arm's IK action expects."""
    pos_b, quat_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w.torch[:1], robot.data.root_quat_w.torch[:1], pos, quat
    )
    return torch.cat([pos_b, quat_b], dim=-1)


def _hand_pos_for_tcp(tcp: torch.Tensor, hand_quat: torch.Tensor) -> torch.Tensor:
    offset = torch.tensor([[0.0, 0.0, FINGERTIP_BELOW_HAND]], device=tcp.device)
    return tcp - math_utils.quat_apply(hand_quat, offset)


def _hand_quat(approach: torch.Tensor, finger_axis: torch.Tensor, wrist_cam_toward: torch.Tensor) -> torch.Tensor:
    """Hand orientation with +z along `approach` and fingers closing along `finger_axis`.

    Two orientations satisfy this (the hand turned by 180 degrees). Return the one whose +x, the side the wrist
    camera is mounted on (common/franka.py), points along `wrist_cam_toward`. Pointed at the other hand, the camera
    stays clear of its own arm's links and is only blocked when the hands meet at the shutter; pointed away, it sits
    inside its own forearm. This is also the side the ready pose starts on, so the wrist barely turns.
    """
    z = math_utils.normalize(approach)
    y = math_utils.normalize(finger_axis - (finger_axis * z).sum(-1, keepdim=True) * z)
    x = torch.linalg.cross(y, z, dim=-1)
    if (x * wrist_cam_toward).sum() < 0:
        x, y = -x, -y
    return math_utils.quat_from_matrix(torch.stack([x, y, z], dim=-1))


def _upright_quat_facing(forward: torch.Tensor) -> torch.Tensor:
    """Orientation whose +x points along `forward` with no roll (+y stays horizontal), like a level camera."""
    x = math_utils.normalize(forward)
    up = torch.tensor([[0.0, 0.0, 1.0]], device=forward.device)
    y = math_utils.normalize(torch.linalg.cross(up, x, dim=-1))
    z = torch.linalg.cross(x, y, dim=-1)
    return math_utils.quat_from_matrix(torch.stack([x, y, z], dim=-1))


def _quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(rotvec, dim=-1)
    if angle.item() < 1e-9:
        identity = torch.zeros(rotvec.shape[0], 4, device=rotvec.device)
        identity[:, 3] = 1.0
        return identity
    return math_utils.quat_from_angle_axis(angle, rotvec)
