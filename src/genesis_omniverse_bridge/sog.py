from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8).reshape(-1, 4)


def _unlog(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * (np.exp(np.abs(values)) - 1.0)


def _normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    return quaternions / np.maximum(np.linalg.norm(quaternions, axis=1, keepdims=True), 1.0e-8)


def _multiply_quaternions(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = [left[:, index] for index in range(4)]
    rw, rx, ry, rz = [right[:, index] for index in range(4)]
    return np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=1,
    ).astype(np.float32)


def _decode_quaternions(pixels: np.ndarray) -> np.ndarray:
    kept = (pixels[:, :3].astype(np.float32) / 255.0 - 0.5) * (2.0 / math.sqrt(2.0))
    modes = np.clip(pixels[:, 3].astype(np.int16) - 252, 0, 3)
    omitted = np.sqrt(np.maximum(0.0, 1.0 - np.sum(kept * kept, axis=1)))
    quats = np.zeros((len(pixels), 4), dtype=np.float32)
    for mode in range(4):
        mask = modes == mode
        if not np.any(mask):
            continue
        values = kept[mask]
        if mode == 0:
            quats[mask] = np.column_stack([omitted[mask], values[:, 0], values[:, 1], values[:, 2]])
        elif mode == 1:
            quats[mask] = np.column_stack([values[:, 0], omitted[mask], values[:, 1], values[:, 2]])
        elif mode == 2:
            quats[mask] = np.column_stack([values[:, 0], values[:, 1], omitted[mask], values[:, 2]])
        else:
            quats[mask] = np.column_stack([values[:, 0], values[:, 1], values[:, 2], omitted[mask]])
    return _normalize_quaternions(quats.astype(np.float32))


def _y_up_to_z_up(points: np.ndarray, quats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    converted_points = np.column_stack([points[:, 0], -points[:, 2], points[:, 1]]).astype(np.float32)
    half = 0.5 * math.pi * 0.5
    rotation = np.tile(np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float32), (len(quats), 1))
    converted_quats = _normalize_quaternions(_multiply_quaternions(rotation, quats))
    return converted_points, converted_quats


def load_sog(
    path: str | Path,
    *,
    max_gaussians: int = 0,
    seed: int = 0,
    y_up_to_z_up: bool = True,
) -> dict[str, np.ndarray | int]:
    root = Path(path).expanduser().resolve()
    meta_path = root / "meta.json" if root.is_dir() else root
    if not meta_path.exists():
        raise FileNotFoundError(f"SOG meta.json not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if int(meta.get("version", -1)) != 2:
        raise ValueError(f"Unsupported SOG version in {meta_path}: {meta.get('version')}")

    base_dir = meta_path.parent
    count = int(meta["count"])
    means_l = _image(base_dir / meta["means"]["files"][0])[:count, :3].astype(np.uint32)
    means_u = _image(base_dir / meta["means"]["files"][1])[:count, :3].astype(np.uint32)
    q = (means_u << 8) | means_l
    mins = np.asarray(meta["means"]["mins"], dtype=np.float32)
    maxs = np.asarray(meta["means"]["maxs"], dtype=np.float32)
    normalized = mins[None, :] + (maxs - mins)[None, :] * (q.astype(np.float32) / 65535.0)
    points = _unlog(normalized).astype(np.float32)

    scale_pixels = _image(base_dir / meta["scales"]["files"][0])[:count, :3]
    scale_codebook = np.asarray(meta["scales"]["codebook"], dtype=np.float32)
    scales = np.exp(scale_codebook[scale_pixels]).astype(np.float32)

    quats = _decode_quaternions(_image(base_dir / meta["quats"]["files"][0])[:count])
    if y_up_to_z_up:
        points, quats = _y_up_to_z_up(points, quats)

    sh_pixels = _image(base_dir / meta["sh0"]["files"][0])[:count]
    sh0_codebook = np.asarray(meta["sh0"]["codebook"], dtype=np.float32)
    sh = sh0_codebook[sh_pixels[:, :3]][:, None, :].astype(np.float32)
    opacities = (sh_pixels[:, 3].astype(np.float32) / 255.0).astype(np.float32)

    if max_gaussians and count > max_gaussians:
        rng = np.random.default_rng(seed)
        priority = opacities + rng.uniform(0.0, 0.02, size=count).astype(np.float32)
        indices = np.argpartition(priority, -max_gaussians)[-max_gaussians:]
        indices = indices[np.argsort(indices)]
        points = points[indices]
        scales = scales[indices]
        quats = quats[indices]
        opacities = opacities[indices]
        sh = sh[indices]

    return {
        "points": np.ascontiguousarray(points, dtype=np.float32),
        "scales": np.ascontiguousarray(scales, dtype=np.float32),
        "quats": np.ascontiguousarray(quats, dtype=np.float32),
        "opacities": np.ascontiguousarray(opacities, dtype=np.float32),
        "sh": np.ascontiguousarray(sh, dtype=np.float32),
        "degree": 0,
        "source_count": count,
        "exported_count": int(len(points)),
    }
