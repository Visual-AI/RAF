from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .config import resolve_path
from .gaussian import load_3dgs_ply, normalize_quaternions


DONUT_TRACKS = {
    "donut_black_mesh": ("black", "donut_black_3dgs", "black_ply"),
    "donut_pink_mesh": ("pink", "donut_pink_3dgs", "pink_ply"),
}

AXIS_ROTATIONS = {
    "identity": np.eye(3, dtype=np.float32),
    "x_plus_90": np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32),
}


def robust_bounds(points: np.ndarray, percentile: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    finite = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    finite = finite[np.isfinite(finite).all(axis=1)]
    if len(finite) == 0:
        raise ValueError("Cannot compute bounds for an empty point set.")
    lo = np.percentile(finite, percentile, axis=0).astype(np.float32)
    hi = np.percentile(finite, 100.0 - percentile, axis=0).astype(np.float32)
    return lo, hi


def matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(matrix)))
        if axis == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif axis == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
    return normalize_quaternions(np.asarray([[w, x, y, z]], dtype=np.float32))[0]


def multiply_quat_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float32).reshape(4)
    right = np.asarray(right, dtype=np.float32).reshape(-1, 4)
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right.T
    output = np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=1,
    )
    return normalize_quaternions(output.astype(np.float32))


def align_gaussians_to_mesh(
    gaussian: dict[str, np.ndarray | int],
    mesh_points: np.ndarray,
    *,
    axis_rotation: str,
    scale_gain: float,
    opacity_gain: float,
    radiance_gain: float,
) -> dict[str, np.ndarray | int]:
    rotation = AXIS_ROTATIONS.get(axis_rotation)
    if rotation is None:
        raise ValueError(f"Unsupported donut_3dgs_render.axis_rotation: {axis_rotation}")

    points = np.asarray(gaussian["points"], dtype=np.float32) @ rotation.T
    scales = np.asarray(gaussian["scales"], dtype=np.float32).copy()
    quats = multiply_quat_wxyz(matrix_to_quat_wxyz(rotation), np.asarray(gaussian["quats"], dtype=np.float32))

    mesh_lo, mesh_hi = robust_bounds(mesh_points)
    splat_lo, splat_hi = robust_bounds(points)
    mesh_extent = np.maximum(mesh_hi - mesh_lo, 1.0e-6)
    splat_extent = np.maximum(splat_hi - splat_lo, 1.0e-6)
    uniform_scale = float(np.median(mesh_extent / splat_extent))
    mesh_center = 0.5 * (mesh_lo + mesh_hi)
    splat_center = 0.5 * (splat_lo + splat_hi)
    points = (points - splat_center[None, :]) * uniform_scale + mesh_center[None, :]
    scales = scales * uniform_scale * float(scale_gain)

    output = dict(gaussian)
    output["points"] = points.astype(np.float32)
    output["scales"] = scales.astype(np.float32)
    output["quats"] = quats.astype(np.float32)
    output["opacities"] = np.clip(np.asarray(gaussian["opacities"], dtype=np.float32) * float(opacity_gain), 0.0, 1.0)
    output["sh"] = (np.asarray(gaussian["sh"], dtype=np.float32) * float(radiance_gain)).astype(np.float32)
    output["alignment_scale"] = uniform_scale
    return output


def drive_gaussians_with_mesh(
    gaussian_points: np.ndarray,
    mesh_frames: np.ndarray,
    *,
    neighbors: int,
) -> np.ndarray:
    mesh_frames = np.asarray(mesh_frames, dtype=np.float32)
    gaussian_points = np.asarray(gaussian_points, dtype=np.float32)
    mesh0 = mesh_frames[0]
    tree = cKDTree(mesh0)
    count = max(1, min(int(neighbors), len(mesh0)))
    distances, indices = tree.query(gaussian_points, k=count)
    if count == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    weights = 1.0 / np.maximum(distances.astype(np.float32), 1.0e-5)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1.0e-8)
    base_neighbors = mesh0[indices]

    frames = np.empty((len(mesh_frames), len(gaussian_points), 3), dtype=np.float32)
    for frame, mesh_points in enumerate(mesh_frames):
        delta = mesh_points[indices] - base_neighbors
        frames[frame] = gaussian_points + np.sum(delta * weights[:, :, None], axis=1)
    return frames


def replace_donut_mesh_tracks(output_dir: str | Path, config_dir: str | Path, cfg: dict[str, Any]) -> Path:
    if not cfg.get("enabled", False):
        return Path(output_dir)

    output_dir = Path(output_dir).resolve()
    config_dir = Path(config_dir).resolve()
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    npz_path = output_dir / manifest.get("npz", "simulation_tracks.npz")
    source = np.load(npz_path)
    payload: dict[str, np.ndarray] = {name: source[name] for name in source.files}

    replaced = []
    axis_rotation = str(cfg.get("axis_rotation", "x_plus_90"))
    neighbors = int(cfg.get("neighbors", 6))
    scale_gain = float(cfg.get("scale_gain", 1.0))
    opacity_gain = float(cfg.get("opacity_gain", 1.0))
    radiance_gain = float(cfg.get("radiance_gain", 1.0))
    max_gaussians = int(cfg.get("max_gaussians", 0))
    seed = int(cfg.get("seed", 0))
    casts_shadows = bool(cfg.get("casts_shadows", True))

    for track in manifest["tracks"]:
        if track.get("name") not in DONUT_TRACKS:
            continue
        color_name, render_name, path_key = DONUT_TRACKS[track["name"]]
        if not cfg.get(path_key):
            raise ValueError(f"donut_3dgs_render.{path_key} is required when 3DGS donut rendering is enabled.")
        key = track["key"]
        mesh_frames = np.asarray(payload[f"{key}_points"], dtype=np.float32)
        gaussian = load_3dgs_ply(resolve_path(cfg[path_key], config_dir), max_gaussians=max_gaussians, seed=seed)
        gaussian = align_gaussians_to_mesh(
            gaussian,
            mesh_frames[0],
            axis_rotation=axis_rotation,
            scale_gain=scale_gain,
            opacity_gain=opacity_gain,
            radiance_gain=radiance_gain,
        )
        driven_points = drive_gaussians_with_mesh(np.asarray(gaussian["points"], dtype=np.float32), mesh_frames, neighbors=neighbors)

        for suffix in ("faces", "uvs", "vertex_colors"):
            payload.pop(f"{key}_{suffix}", None)
        payload[f"{key}_points"] = driven_points.astype(np.float32)
        payload[f"{key}_scales"] = np.asarray(gaussian["scales"], dtype=np.float32)
        payload[f"{key}_quats"] = np.asarray(gaussian["quats"], dtype=np.float32)
        payload[f"{key}_opacities"] = np.asarray(gaussian["opacities"], dtype=np.float32)
        payload[f"{key}_sh_coeffs"] = np.asarray(gaussian["sh"], dtype=np.float32)

        track.clear()
        track.update(
            {
                "key": key,
                "name": render_name,
                "label": render_name,
                "kind": "particlefield_3dgs",
                "color": [1.0, 1.0, 1.0],
                "sh_degree": int(gaussian["degree"]),
                "projection_mode_hint": "perspective",
                "sorting_mode_hint": "cameraDistance",
                "casts_shadows": casts_shadows,
                "metadata": {
                    "source": cfg[path_key],
                    "source_gaussians": int(gaussian["source_count"]),
                    "exported_gaussians": int(gaussian["exported_count"]),
                    "driver": "Genesis MPM visual mesh",
                    "color_name": color_name,
                    "neighbors": neighbors,
                    "axis_rotation": axis_rotation,
                    "alignment_scale": float(gaussian["alignment_scale"]),
                    "scale_gain": scale_gain,
                    "opacity_gain": opacity_gain,
                    "radiance_gain": radiance_gain,
                },
            }
        )
        replaced.append(render_name)

    if len(replaced) != 2:
        raise RuntimeError(f"Expected to replace two donut mesh tracks with 3DGS tracks, replaced: {replaced}")

    manifest.setdefault("metrics", {})["donut_3dgs_tracks"] = replaced
    np.savez_compressed(npz_path, **payload)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_dir
