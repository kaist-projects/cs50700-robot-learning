"""Render recorded demos as MP4s and GIFs for a visual check. Needs no simulator, only the HDF5 file.

Per demo: the four cameras in a 2x2 grid with live readouts (time, shutter travel, aim error, gripper commands).
Overview: six demos side by side, table view above the lens view.
Without --demos, six demos that differ the most are picked: the camera's most negative and most positive start yaw,
shortest, longest, highest lift, and the median length.

Run from the repository root in the `isaacsim` conda env:

    python collect/render_demo_videos.py collect/datasets/camera_shutter_random.hdf5
    python collect/render_demo_videos.py collect/datasets/camera_shutter_random.hdf5 --demos demo_0 demo_7
"""

import argparse
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 20  # the env's control rate, so videos play in real time
CAMS = [
    ("table_cam", "table"),
    ("lens_cam", "lens (what the camera sees)"),
    ("left_wrist_cam", "left wrist"),
    ("right_wrist_cam", "right wrist"),
]
FONT = ImageFont.load_default(size=14)
FONT_SMALL = ImageFont.load_default(size=12)


def main():
    parser = argparse.ArgumentParser(description="Render demos from a scripted-demo HDF5 file.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out_dir", type=Path, default=None, help="Defaults to <dataset dir>/videos_<dataset name>.")
    parser.add_argument("--demos", nargs="*", default=None, help="Demo names to render; default picks six.")
    args = parser.parse_args()
    out_dir = args.out_dir or args.dataset.parent / f"videos_{args.dataset.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.dataset, "r") as f:
        data = f["data"]
        chosen = [(name, name) for name in args.demos] if args.demos else pick_demos(data)
        for name, why in chosen:
            save(demo_frames(data[name], f"{name} ({why})"), out_dir / name)
            print(f"saved {name} ({why})")
        save(overview_frames(data, chosen), out_dir / "overview")
    print(f"-> {out_dir}")


def pick_demos(data) -> list[tuple[str, str]]:
    stats = {}
    for name, demo in data.items():
        start_quat = demo["initial_state/articulation/camera_prop/root_pose"][0, 3:7]  # (x, y, z, w)
        x, y, z, w = start_quat
        stats[name] = {
            "length": len(demo["expert_actions"]),
            "lift": demo["obs/camera_prop_pose"][:, 2].max(),
            "yaw": np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
        }
    by = lambda key: sorted(stats, key=lambda name: stats[name][key])  # noqa: E731
    picks = {
        f"start yaw {stats[by('yaw')[0]]['yaw']:.0f} deg": by("yaw")[0],
        f"start yaw {stats[by('yaw')[-1]]['yaw']:.0f} deg": by("yaw")[-1],
        "shortest": by("length")[0],
        "longest": by("length")[-1],
        "highest lift": by("lift")[-1],
        "median length": by("length")[len(stats) // 2],
    }
    chosen = []
    for why, name in picks.items():
        if name not in [n for n, _ in chosen]:
            chosen.append((name, why))
    return chosen


def demo_frames(demo, title: str) -> list[np.ndarray]:
    obs = demo["obs"]
    images = {key: obs[key][()] for key, _ in CAMS}
    shutter_mm = obs["shutter_pos"][()][:, -1] * 1e3
    aim_deg = np.degrees(obs["lens_aim_error"][()][:, 0])
    grip = demo["expert_actions"][()][:, [7, 15]]
    state = lambda value: "closed" if value < 0 else "open"  # noqa: E731
    frames = []
    for t in range(len(shutter_mm)):
        canvas = Image.new("RGB", (448, 512), (24, 24, 24))
        for i, (key, label) in enumerate(CAMS):
            x, y = (i % 2) * 224, 32 + (i // 2) * 224
            canvas.paste(Image.fromarray(images[key][t].astype(np.uint8)), (x, y))
            tag(canvas, (x + 5, y + 5), label)
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), f"{title}   step {t + 1}/{len(shutter_mm)}   t = {t / FPS:4.2f} s", fill="white", font=FONT)
        status = (
            f"shutter {shutter_mm[t]:5.2f} mm   aim {aim_deg[t]:4.1f} deg   "
            f"L grip {state(grip[t, 0])}   R grip {state(grip[t, 1])}"
        )
        draw.text((8, 488), status, fill="white", font=FONT)
        frames.append(np.asarray(canvas))
    return frames + [frames[-1]] * FPS  # hold the last frame for 1 s so the press is easy to see


def overview_frames(data, chosen: list[tuple[str, str]], size: int = 160) -> list[np.ndarray]:
    columns = [(why, data[name]["obs/table_cam"][()], data[name]["obs/lens_cam"][()]) for name, why in chosen]
    length = max(len(table) for _, table, _ in columns) + FPS
    frames = []
    for t in range(length):
        canvas = Image.new("RGB", (size * len(columns), 28 + 2 * size + 20), (24, 24, 24))  # height divisible by 16
        for i, (why, table, lens) in enumerate(columns):
            k = min(t, len(table) - 1)
            canvas.paste(Image.fromarray(table[k].astype(np.uint8)).resize((size, size)), (i * size, 28))
            canvas.paste(Image.fromarray(lens[k].astype(np.uint8)).resize((size, size)), (i * size, 28 + size))
            tag(canvas, (i * size + 4, 28 + 2 * size + 4), why)
            if t >= len(table):
                tag(canvas, (i * size + 4, 32), "pressed")
        caption = f"top: table view, bottom: lens view   t = {t / FPS:4.2f} s"
        ImageDraw.Draw(canvas).text((8, 7), caption, fill="white", font=FONT)
        frames.append(np.asarray(canvas))
    return frames


def tag(image: Image.Image, xy: tuple[int, int], text: str) -> None:
    draw = ImageDraw.Draw(image)
    box = draw.textbbox(xy, text, font=FONT_SMALL)
    draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2), fill="black")
    draw.text(xy, text, fill="white", font=FONT_SMALL)


def save(frames: list[np.ndarray], stem: Path) -> None:
    """MP4 at the control rate, and a GIF at half the frame rate to keep it small."""
    imageio.mimwrite(stem.with_suffix(".mp4"), frames, fps=FPS, codec="libx264", quality=8, macro_block_size=16)
    gif = [Image.fromarray(frame) for frame in frames[::2]]
    gif[0].save(stem.with_suffix(".gif"), save_all=True, append_images=gif[1:], duration=2000 // FPS, loop=0)


if __name__ == "__main__":
    main()
