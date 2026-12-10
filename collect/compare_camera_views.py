#!/usr/bin/env python3
"""Build portable MP4 comparisons from recorded RGB and state-replayed RGB.

The input archive and rerender HDF5 are opened read-only. This script does not
run a simulator, alter observations, or collect demonstrations.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import html
import json
from pathlib import Path
import subprocess

import h5py

from camera_archive import StoredZipMember
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


EPISODES = [0, 13, 26, 40, 53, 66, 79, 93, 106, 119]
VIEWS = ["table_cam", "left_wrist_cam", "right_wrist_cam", "lens_cam"]
WRISTS = ["left_wrist_cam", "right_wrist_cam"]
MEMBER = "camera_shutter_dataset/camera_shutter_random.hdf5"
FPS = 20
SIZE = (896, 1008)
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")



def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def compose(images, labels, episode, frame, count, title, scale=2):
    """Four native 224-square views, with lossless integer enlargement."""
    width = 448 * scale
    header, label_h = 56, 28
    cell = 224 * scale
    height = header + 2 * (cell + label_h)
    canvas = Image.new("RGB", (width, height), "#111c2d")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 7), f"Demo {episode:03d} | {frame / FPS:.2f} s | frame {frame + 1}/{count}", fill="white", font=font(20 if scale == 2 else 15, True))
    draw.text((12, 32), title, fill="#bfcee5", font=font(16 if scale == 2 else 11))
    for index, (pixels, label) in enumerate(zip(images, labels, strict=True)):
        x, y = cell * (index % 2), header + (cell + label_h) * (index // 2)
        draw.text((x + 9, y + 4), label, fill="white", font=font(17 if scale == 2 else 12))
        canvas.paste(Image.fromarray(pixels).resize((cell, cell), Image.Resampling.NEAREST), (x, y + label_h))
    return canvas


def compare_frame(original, changed, episode, frame, count, scale=2):
    return compose(
        [original[WRISTS[0]][frame], changed[WRISTS[0]][frame], original[WRISTS[1]][frame], changed[WRISTS[1]][frame]],
        ["LEFT | original recording", "LEFT | adjusted camera", "RIGHT | original recording", "RIGHT | adjusted camera"],
        episode, frame, count, "Original vs adjusted wrist cameras | same recorded trajectory", scale,
    )


class Encoder:
    def __init__(self, path: Path):
        self.path = path
        self.process = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.frames = 0

    def append(self, image):
        if image.size != SIZE:
            raise ValueError(f"Unexpected image size: {image.size}")
        self.process.stdin.write(np.asarray(image, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self):
        self.process.stdin.close()
        error = self.process.stderr.read().decode(errors="replace")
        return_code = self.process.wait()
        self.process.stderr.close()
        if return_code:
            raise RuntimeError(f"FFmpeg failed ({self.path}): {error}")


def verify_video(path: Path, expected: int):
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    if frames != expected:
        raise ValueError(f"Incorrect frame count for {path}: {frames} != {expected}")
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    meta = next(reader)
    if tuple(meta["size"]) != SIZE or abs(meta["fps"] - FPS) > 1e-6:
        raise ValueError(f"Incorrect video metadata: {meta}")
    count = 0
    for frame in reader:
        if len(frame) != SIZE[0] * SIZE[1] * 3:
            raise ValueError("Truncated decoded video frame")
        count += 1
    if count != expected:
        raise ValueError("Decoded frame count mismatch")
    return {"file": path.name, "frames": count, "seconds": seconds, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "decoded_all_frames": True}


def json_value(value):
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def summarize(values):
    return {"mean_fraction": float(np.mean(values)), "final_fraction": float(values[-1]), "frames_above_90_percent": int(np.count_nonzero(values > 0.9)), "fraction_frames_above_90_percent": float(np.mean(values > 0.9))}


def validate_rerender_inputs(original_h5, changed_h5, args):
    """Reject incomplete preallocated arrays and mismatched source trajectories."""
    if json_value(changed_h5.attrs.get("status")) != "complete":
        raise ValueError("Rerender HDF5 must have status='complete' before export")
    fps = float(changed_h5.attrs.get("fps", float("nan")))
    if not np.isfinite(fps) or abs(fps - FPS) > 1e-6:
        raise ValueError(f"Rerender FPS must be {FPS}, got {fps}")
    provenance = json.loads(json_value(changed_h5.attrs.get("provenance_json", "{}")))
    if not isinstance(provenance, dict) or provenance.get("status") != "complete":
        raise ValueError("Rerender requires completed provenance_json metadata")
    if provenance.get("source_hdf5_member") != args.member:
        raise ValueError("Rerender provenance names a different HDF5 member")
    if provenance.get("archive_bytes") != args.archive.stat().st_size:
        raise ValueError("Source archive size differs from rerender provenance")
    if not set(args.episodes).issubset(provenance.get("episode_ids", [])):
        raise ValueError("Requested episode IDs are absent from rerender provenance")
    for episode in args.episodes:
        source = original_h5[f"data/demo_{episode}"]
        changed = changed_h5[f"data/demo_{episode}"]
        n = len(source["actions"])
        if n < 1:
            raise ValueError(f"Empty episode {episode}")
        if json_value(changed.attrs.get("status")) != "complete":
            raise ValueError(f"Rerender demo_{episode} has not completed")
        if changed.attrs.get("frames_written") != n or changed.attrs.get("num_samples") != n:
            raise ValueError(f"Rerender demo_{episode} has not written all {n} source frames")
        validation = json.loads(json_value(changed.attrs.get("validation_json", "{}")))
        if not isinstance(validation, dict) or any(validation.get(key) != value for key, value in
                {"status": "complete", "episode": episode, "frames": n, "frames_written": n}.items()):
            raise ValueError(f"Rerender demo_{episode} completion metadata is inconsistent")
        for field, key in [("actions", "source_action_sha256"), ("expert_actions", "source_expert_action_sha256")]:
            if field in source:
                digest = hashlib.sha256(source[field][...].tobytes()).hexdigest()
                if validation.get(key) != digest:
                    raise ValueError(f"Rerender demo_{episode} refers to different source {field}")
        for view in WRISTS:
            if view not in changed:
                raise ValueError(f"Rerender demo_{episode} is missing {view}")
        for view in VIEWS:
            if view in changed and (changed[view].shape != (n, 224, 224, 3) or changed[view].dtype != np.uint8):
                raise ValueError(f"Invalid rerender demo_{episode}/{view} shape or dtype")
    return provenance


def write_gallery(output: Path, manifest):
    cards = []
    for row in manifest["episodes"]:
        extra = ""
        if "adjusted_four_views" in row:
            name = html.escape(row["adjusted_four_views"]["file"])
            extra = f'<a href="{name}">Adjusted four-view video</a> · '
        cards.append(f'''<article><h2>Demo {row['episode']:03d} · {row['frames'] / FPS:.2f} seconds</h2>
<video controls preload="metadata" poster="{row['poster']}" src="{row['comparison']['file']}"></video>
<div class="actions"><button class="jump" type="button">Final 1.5 seconds</button><a href="{row['comparison']['file']}" download>Download comparison MP4</a></div>
<p>{extra}<a href="{row['montage']}">First / middle / last frames (PNG)</a></p></article>''')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Wrist camera placement comparison</title><style>
body{margin:0 auto;padding:26px;max-width:1400px;font:16px system-ui,sans-serif;color:#18243a;background:#eef2f7}h1{margin-bottom:8px}p{line-height:1.6}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:22px}article,.controls{background:white;padding:18px;border-radius:12px}h2{font-size:20px}video{width:100%;height:auto;background:#111}a{color:#1856a3}.controls,.actions{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.controls{margin:20px 0}.actions{margin-top:10px}button,select{font:inherit;padding:8px;border:1px solid #b7c4d8;border-radius:6px;background:white;color:#18243a;cursor:pointer}.intro{max-width:1050px}
</style></head><body><h1>Wrist camera placement comparison</h1><div class="intro"><p>Columns: original recorded RGB (left) and adjusted wrist-camera rerenders (right). Rows: left wrist (top) and right wrist (bottom). Each comparison is one synchronized video, so both placements always share the same frame index. Native images are 224 × 224; playback is 20 fps.</p>
<p>The selected recorded trajectories are reused. New viewpoints are rendered from saved simulator states, without collecting new demonstrations. The manifest records the replay inputs and metadata. Renderer differences may affect appearance; lower darkness alone does not establish better target visibility or policy performance.</p><p><a href="manifest.json">Manifest and verification</a> · <a href="frame_near_black.csv">Per-frame darkness measurements</a> · <a href="final_frames_overview.png">All final frames</a></p></div>
<div class="controls"><label for="speed">Speed</label><select id="speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option></select><button id="pause" type="button">Pause all</button></div><main>''' + "".join(cards) + '''</main><script>
const videos=[...document.querySelectorAll('video')],speed=document.querySelector('#speed');
function setSpeed(){videos.forEach(v=>v.playbackRate=Number(speed.value));}speed.addEventListener('change',setSpeed);videos.forEach(v=>v.addEventListener('loadedmetadata',setSpeed));document.querySelector('#pause').addEventListener('click',()=>videos.forEach(v=>v.pause()));
document.querySelectorAll('.jump').forEach(b=>b.addEventListener('click',()=>{const v=b.closest('article').querySelector('video');function jump(){if(Number.isFinite(v.duration))v.currentTime=Math.max(0,v.duration-1.5);}if(v.readyState>=1)jump();else{v.addEventListener('loadedmetadata',jump,{once:true});v.load();}}));setSpeed();
</script></body></html>'''
    (output / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--rerender-h5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--member", default=MEMBER)
    parser.add_argument("--episodes", type=int, nargs="+", default=EPISODES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ["manifest.json", "index.html", "frame_near_black.csv", "final_frames_overview.png"]:
        if (args.output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {args.output / name}")
    if len(set(args.episodes)) != len(args.episodes):
        raise ValueError("Duplicate episode IDs")
    for episode in args.episodes:
        if any(args.output.glob(f"demo_{episode:03d}_*")):
            raise FileExistsError(f"Output already contains files for demo {episode}")
    manifest = {
        "status": "running", "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archive": str(args.archive.resolve()), "archive_bytes": args.archive.stat().st_size, "hdf5_member": args.member,
        "rerender_hdf5": str(args.rerender_h5.resolve()), "episode_ids": args.episodes,
        "fps": FPS, "source_size": [224, 224], "video_size": list(SIZE), "codec": "H.264/libx264", "pixel_format": "yuv420p", "crf": 18,
        "comparison_layout": "Rows: left/right wrists; columns: original recorded RGB/adjusted rerender RGB",
        "near_black_definition": "Fraction of uint8 pixels with max(R,G,B)<5. Darkness proxy only, not a calibrated occlusion or task-target visibility metric.",
        "input_integrity": "Both input files opened read-only; source actions and demonstrations are never modified.",
        "episodes": [],
    }
    final_images = []
    pooled = {variant: {view: [] for view in WRISTS} for variant in ["original", "adjusted"]}
    try:
        with StoredZipMember(args.archive, args.member) as raw, h5py.File(raw, "r") as original_h5, h5py.File(args.rerender_h5, "r") as changed_h5, (args.output / "frame_near_black.csv").open("w", newline="") as csv_file:
            manifest["validated_rerender_provenance"] = validate_rerender_inputs(original_h5, changed_h5, args)
            manifest["input_completion_and_action_hashes_verified"] = True
            manifest["rerender_root_attributes"] = {str(k): json_value(v) for k, v in changed_h5.attrs.items()}
            writer = csv.writer(csv_file)
            writer.writerow(["episode", "frame_zero_based", "seconds", "variant", "view", "near_black_fraction"])
            for episode in args.episodes:
                source = original_h5[f"data/demo_{episode}"]
                changed = changed_h5[f"data/demo_{episode}"]
                n = len(source["actions"])
                if n < 1:
                    raise ValueError(f"Empty episode {episode}")
                old_images = {view: source[f"obs/{view}"][...] for view in WRISTS}
                new_images = {view: changed[view][...] for view in VIEWS if view in changed}
                if not set(WRISTS).issubset(new_images):
                    raise ValueError(f"Both adjusted wrist views required for demo {episode}")
                for label, images in [("original", old_images), ("adjusted", new_images)]:
                    for view, pixels in images.items():
                        if pixels.shape != (n, 224, 224, 3) or pixels.dtype != np.uint8:
                            raise ValueError(f"Invalid {label} {view}: {pixels.shape}, {pixels.dtype}, expected {n} frames")
                stats = {}
                for variant, images in [("original", old_images), ("adjusted", new_images)]:
                    stats[variant] = {}
                    for view in WRISTS:
                        values = np.mean(images[view].max(axis=-1) < 5, axis=(1, 2))
                        pooled[variant][view].extend(values.tolist())
                        stats[variant][view] = summarize(values)
                        for t, fraction in enumerate(values):
                            writer.writerow([episode, t, f"{t / FPS:.2f}", variant, view, f"{fraction:.8f}"])
                comparison = args.output / f"demo_{episode:03d}_comparison.mp4"
                adjusted = args.output / f"demo_{episode:03d}_adjusted.mp4"
                writers = []
                try:
                    comparison_writer = Encoder(comparison)
                    writers.append(comparison_writer)
                    adjusted_writer = None
                    if set(VIEWS).issubset(new_images):
                        adjusted_writer = Encoder(adjusted)
                        writers.append(adjusted_writer)
                    for t in range(n):
                        comparison_writer.append(compare_frame(old_images, new_images, episode, t, n))
                        if adjusted_writer is not None:
                            adjusted_writer.append(compose([new_images[v][t] for v in VIEWS], ["Table camera", "Adjusted left wrist", "Adjusted right wrist", "Camera lens"], episode, t, n, "Recorded-state rerender | adjusted wrist camera placements"))
                finally:
                    errors = []
                    for encoder in writers:
                        try:
                            encoder.close()
                        except Exception as exc:
                            errors.append(exc)
                    if errors:
                        raise errors[0]
                poster = args.output / f"demo_{episode:03d}_poster.jpg"
                compare_frame(old_images, new_images, episode, 0, n).save(poster, quality=91)
                sampled = [0, n // 2, n - 1]
                panels = [compare_frame(old_images, new_images, episode, t, n, scale=1) for t in sampled]
                montage = Image.new("RGB", (panels[0].width * 3, panels[0].height), "white")
                for column, panel in enumerate(panels):
                    montage.paste(panel, (column * panel.width, 0))
                montage_path = args.output / f"demo_{episode:03d}_first_middle_last.png"
                montage.save(montage_path)
                final_images.append(panels[-1])
                row = {"episode": episode, "frames": n, "seconds": n / FPS, "source_group": source.name, "rerender_group": changed.name, "rerender_attributes": {str(k): json_value(v) for k, v in changed.attrs.items()}, "poster": poster.name, "montage": montage_path.name, "near_black": stats, "comparison": verify_video(comparison, n)}
                if adjusted_writer is not None:
                    row["adjusted_four_views"] = verify_video(adjusted, n)
                manifest["episodes"].append(row)
                (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(json.dumps({"episode": episode, "frames": n, "comparison_verified": True, "four_views": adjusted_writer is not None}), flush=True)
        columns = min(5, len(final_images))
        rows = (len(final_images) + columns - 1) // columns
        overview = Image.new("RGB", (columns * final_images[0].width, rows * final_images[0].height), "#111c2d")
        for index, panel in enumerate(final_images):
            overview.paste(panel, ((index % columns) * panel.width, (index // columns) * panel.height))
        overview.save(args.output / "final_frames_overview.png")
        manifest["aggregate_near_black"] = {
            variant: {
                view: {"mean_fraction": float(np.mean(values)), "frames_above_90_percent": int(np.count_nonzero(np.asarray(values) > 0.9)), "total_frames": len(values), "fraction_frames_above_90_percent": float(np.mean(np.asarray(values) > 0.9))}
                for view, values in views.items()
            } for variant, views in pooled.items()
        }
        write_gallery(args.output, manifest)
        manifest["status"] = "complete"
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"status": "complete", "episodes": len(manifest["episodes"]), "frames": sum(row["frames"] for row in manifest["episodes"]), "output": str(args.output)}), flush=True)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
