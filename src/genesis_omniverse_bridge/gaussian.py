from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from plyfile import PlyData

from .arrays import sigmoid


SH_C0 = 0.28209479177387814


def normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    return quaternions / np.maximum(np.linalg.norm(quaternions, axis=1, keepdims=True), 1.0e-8)


def robust_center(points: np.ndarray, percentile: float = 1.0) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) == 0:
        return np.zeros(3, dtype=np.float32)
    lo = np.percentile(finite, percentile, axis=0)
    hi = np.percentile(finite, 100.0 - percentile, axis=0)
    return (0.5 * (lo + hi)).astype(np.float32)


def load_3dgs_ply(path: str | Path, max_gaussians: int = 0, seed: int = 0) -> dict[str, np.ndarray | int]:
    ply = PlyData.read(Path(path))
    vertex = ply["vertex"]
    names = list(vertex.data.dtype.names or ())
    name_set = set(names)
    required = {"x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity"}
    missing = required - name_set
    if missing:
        raise ValueError(f"{path} is missing standard 3DGS fields: {sorted(missing)}")

    source_count = int(vertex.count)
    source_opacity = sigmoid(np.asarray(vertex["opacity"], dtype=np.float32))
    if max_gaussians and source_count > max_gaussians:
        rng = np.random.default_rng(seed)
        priority = source_opacity + rng.uniform(0.0, 0.02, size=source_count).astype(np.float32)
        indices = np.argpartition(priority, -max_gaussians)[-max_gaussians:]
        indices = indices[np.argsort(indices)]
    else:
        indices = np.arange(source_count)

    def field(name: str) -> np.ndarray:
        return np.asarray(vertex[name], dtype=np.float32)[indices]

    points = np.stack([field("x"), field("y"), field("z")], axis=1).astype(np.float32)
    scales = np.exp(np.stack([field(f"scale_{axis}") for axis in range(3)], axis=1)).astype(np.float32)
    quats = normalize_quaternions(np.stack([field(f"rot_{axis}") for axis in range(4)], axis=1).astype(np.float32))
    opacities = source_opacity[indices].astype(np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(name_set):
        f_dc = np.stack([field("f_dc_0"), field("f_dc_1"), field("f_dc_2")], axis=1)[:, None, :]
    elif {"red", "green", "blue"}.issubset(name_set):
        rgb = np.stack([field("red"), field("green"), field("blue")], axis=1) / 255.0
        f_dc = ((np.clip(rgb, 0.0, 1.0) - 0.5) / SH_C0)[:, None, :]
    else:
        f_dc = np.zeros((len(points), 1, 3), dtype=np.float32)

    rest_names = sorted(
        [name for name in names if name.startswith("f_rest_")],
        key=lambda value: int(value.rsplit("_", 1)[1]),
    )
    if rest_names:
        coeffs_per_channel = len(rest_names) // 3
        degree = int(math.isqrt(coeffs_per_channel + 1)) - 1
        f_rest = np.stack([field(name) for name in rest_names], axis=1).astype(np.float32)
        f_rest = f_rest.reshape(len(points), 3, coeffs_per_channel).transpose(0, 2, 1)
        sh = np.concatenate([f_dc.astype(np.float32), f_rest], axis=1)
    else:
        degree = 0
        sh = f_dc.astype(np.float32)

    return {
        "points": points,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh": sh.astype(np.float32),
        "degree": int(degree),
        "source_count": source_count,
        "exported_count": int(len(points)),
    }


def load_3dgs_asset(path: str | Path, max_gaussians: int = 0, seed: int = 0) -> dict[str, np.ndarray | int]:
    asset_path = Path(path).expanduser()
    if asset_path.is_dir() and (asset_path / "meta.json").exists():
        from .sog import load_sog

        return load_sog(asset_path, max_gaussians=max_gaussians, seed=seed)
    return load_3dgs_ply(asset_path, max_gaussians=max_gaussians, seed=seed)


def transformed_gaussians(
    gaussian: dict[str, np.ndarray | int],
    *,
    position: tuple[float, float, float],
    scale: float,
    recenter: bool = True,
    center: tuple[float, float, float] | None = None,
    align_ground_z: float | None = None,
    ground_percentile: float = 5.0,
    splat_scale_multiplier: float = 1.0,
) -> dict[str, np.ndarray | int]:
    points = np.asarray(gaussian["points"], dtype=np.float32)
    source_points = points
    if center is not None:
        points = points - np.asarray(center, dtype=np.float32)[None, :]
    elif recenter:
        points = points - robust_center(points)[None, :]
    points = points * float(scale) + np.asarray(position, dtype=np.float32)[None, :]
    if align_ground_z is not None:
        finite_z = source_points[np.isfinite(source_points).all(axis=1), 2]
        if len(finite_z):
            current_ground_z = float(np.percentile(points[np.isfinite(points).all(axis=1), 2], float(ground_percentile)))
            points[:, 2] += float(align_ground_z) - current_ground_z
    output = dict(gaussian)
    output["points"] = points.astype(np.float32)
    output["scales"] = (
        np.asarray(gaussian["scales"], dtype=np.float32) * float(scale) * float(splat_scale_multiplier)
    ).astype(np.float32)
    return output
