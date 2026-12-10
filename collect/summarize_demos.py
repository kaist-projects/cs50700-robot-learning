"""Print summary statistics of a scripted-demo HDF5 file. Needs no simulator.

Run from the repository root in the `isaacsim` conda env:

    python collect/summarize_demos.py collect/datasets/camera_shutter_random.hdf5
"""

import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

DT = 0.05  # control period (20 Hz)
HANDS = {"left": 0, "right": 8}  # where each hand pose starts in the 16D action


def spread(values) -> str:
    return f"{np.min(values):.2f} / {np.median(values):.2f} / {np.max(values):.2f}"


def main(path: str) -> None:
    keys = ("length", "aim", "roll", "idle", "lift", "noise", "yaw", "left_rot", "right_rot", "pressed")
    rows = {key: [] for key in keys}
    with h5py.File(path, "r") as f:
        demos = f["data"]
        for demo in demos.values():
            clean, executed = demo["expert_actions"][()], demo["actions"][()]
            rows["length"].append(len(clean))
            rows["aim"].append(np.degrees(demo["obs/lens_aim_error"][-1, 0]))
            rows["lift"].append(demo["obs/camera_prop_pose"][:, 2].max())
            rows["noise"].append(np.abs(executed - clean)[:, [0, 1, 2, 8, 9, 10]].max() * 1e3)
            rows["pressed"].append(demo["states/articulation/camera_prop/joint_position"][-1, 0] * 1e3)
            final_quat = demo["states/articulation/camera_prop/root_pose"][-1, 3:7]
            width_axis_z = Rotation.from_quat(final_quat).as_matrix()[2, 1]  # camera +y tilting out of horizontal
            rows["roll"].append(abs(np.degrees(np.arcsin(np.clip(width_axis_z, -1.0, 1.0)))))
            start = demo["initial_state/articulation/camera_prop/root_pose"][0]
            rows["yaw"].append(np.degrees(Rotation.from_quat(start[3:7]).as_euler("xyz")[2]))
            hand_speed = np.linalg.norm(np.diff(clean[:, [0, 1, 2, 8, 9, 10]], axis=0).reshape(-1, 2, 3), axis=-1)
            rows["idle"].append((hand_speed.max(axis=1) < 1e-4).mean() * 100)
            for hand, start_idx in HANDS.items():
                quats = Rotation.from_quat(clean[:, start_idx + 3 : start_idx + 7])  # (x, y, z, w), as Isaac Lab
                rows[f"{hand}_rot"].append(np.degrees((quats * quats[0].inv()).magnitude()).max())
        print(f"{path}: {len(demos)} demos, all marked success: {all(d.attrs['success'] for d in demos.values())}")
    print("                                   min / median / max")
    print(f"length (steps at 20 Hz)            {spread(rows['length'])}   total {sum(rows['length'])} frames")
    print(f"shutter when saved (mm)            {spread(rows['pressed'])}")
    print(f"final lens aim error (deg)         {spread(rows['aim'])}")
    print(f"final camera roll, abs (deg)       {spread(rows['roll'])}")
    print(f"camera start yaw (deg)             {spread(rows['yaw'])}")
    print(f"highest camera lift (m)            {spread(rows['lift'])}")
    print(f"left hand turn from start (deg)    {spread(rows['left_rot'])}")
    print(f"right hand turn from start (deg)   {spread(rows['right_rot'])}")
    print(f"steps with both hands still (%)    {spread(rows['idle'])}")
    print(f"max executed-vs-label offset (mm)  {spread(rows['noise'])}")


if __name__ == "__main__":
    main(sys.argv[1])
