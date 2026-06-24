from __future__ import annotations

import subprocess
import shutil
from pathlib import Path


def encode_png_sequence(frame_dir: str | Path, output_path: str | Path, *, fps: int, pattern: str) -> Path:
    frame_dir = Path(frame_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    if shutil.which("ffmpeg"):
        command = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(int(fps)),
            "-i",
            str(frame_dir / pattern),
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            str(output_path),
        ]
        subprocess.run(command, check=True)
        return output_path

    import imageio.v2 as imageio

    frames = sorted(frame_dir.glob(pattern.replace("%04d", "*")))
    if not frames:
        raise FileNotFoundError(f"No frames match {frame_dir / pattern}")
    writer = imageio.get_writer(str(output_path), fps=int(fps), codec="libx264", quality=8, macro_block_size=1)
    try:
        for frame in frames:
            writer.append_data(imageio.imread(frame))
    finally:
        writer.close()
    return output_path
