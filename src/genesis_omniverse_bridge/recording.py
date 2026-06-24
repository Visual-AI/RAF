from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .arrays import flatten_array, flatten_points, to_numpy
from .config import relative_path

try:
    from scipy import ndimage
except ModuleNotFoundError:  # pragma: no cover
    ndimage = None

try:
    from skimage import measure
except ModuleNotFoundError:  # pragma: no cover
    measure = None


def sanitize_token(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def color_list(value: Any, default: list[float] | None = None) -> list[float] | None:
    if value is None:
        return default
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    return [float(item) for item in array]


def serialize_texture(texture: Any, output_dir: Path, texture_dir: Path, token: str) -> dict[str, Any] | None:
    if texture is None:
        return None
    info: dict[str, Any] = {"type": type(texture).__name__}
    color = getattr(texture, "color", None)
    if color is not None:
        info["color"] = color_list(color)
        return info

    image_path = getattr(texture, "image_path", None)
    image_array = getattr(texture, "image_array", None)
    saved_path: Path | None = None
    if image_array is not None:
        array = np.asarray(image_array)
        if array.ndim == 3 and array.shape[2] > 4:
            array = array[:, :, :4]
        texture_dir.mkdir(parents=True, exist_ok=True)
        saved_path = texture_dir / f"{sanitize_token(token)}.png"
        Image.fromarray(array).save(saved_path)
        if array.size:
            mean = np.mean(array.astype(np.float32), axis=(0, 1)) / 255.0 if array.ndim == 3 else [array.mean() / 255.0]
            info["mean_color"] = color_list(mean)
    elif image_path:
        source = Path(image_path)
        if source.exists():
            texture_dir.mkdir(parents=True, exist_ok=True)
            saved_path = texture_dir / f"{sanitize_token(token)}{source.suffix or '.png'}"
            if saved_path.resolve() != source.resolve():
                shutil.copy2(source, saved_path)

    if saved_path is not None:
        info["image_path"] = relative_path(saved_path, output_dir)
    image_color = getattr(texture, "image_color", None)
    if image_color is not None:
        info["image_color"] = color_list(image_color)
    encoding = getattr(texture, "encoding", None)
    if encoding is not None:
        info["encoding"] = str(encoding)
    return info


def serialize_surface(surface: Any, output_dir: Path, texture_dir: Path, token: str) -> dict[str, Any] | None:
    if surface is None:
        return None
    info: dict[str, Any] = {
        "class": type(surface).__name__,
        "smooth": bool(getattr(surface, "smooth", True)),
        "default_roughness": float(getattr(surface, "default_roughness", 0.55)),
    }
    double_sided = getattr(surface, "double_sided", None)
    if double_sided is not None:
        info["double_sided"] = bool(double_sided)
    for field in (
        "diffuse_texture",
        "opacity_texture",
        "roughness_texture",
        "metallic_texture",
        "specular_texture",
        "normal_texture",
        "texture",
    ):
        try:
            texture = getattr(surface, field, None)
        except NotImplementedError:
            continue
        texture_info = serialize_texture(texture, output_dir, texture_dir, f"{token}_{field}")
        if texture_info is not None:
            info[field] = texture_info
    return info


def sampled_vertex_colors(
    surface_info: dict[str, Any] | None,
    output_dir: Path,
    uvs: np.ndarray | None,
    fallback: tuple[float, float, float],
    *,
    flip_v: bool = False,
) -> np.ndarray | None:
    if surface_info is None or uvs is None:
        return None
    diffuse = surface_info.get("diffuse_texture") or surface_info.get("texture")
    if not diffuse or not diffuse.get("image_path"):
        return None
    texture_path = Path(diffuse["image_path"])
    if not texture_path.is_absolute():
        texture_path = output_dir / texture_path
    if not texture_path.exists():
        return None

    image = Image.open(texture_path).convert("RGB")
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    height, width = pixels.shape[:2]
    uv = np.asarray(uvs, dtype=np.float32).copy()
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) == 0:
        return None
    if flip_v:
        uv[:, 1] = 1.0 - uv[:, 1]
    uv = uv - np.floor(uv)
    x = np.clip(np.rint(uv[:, 0] * (width - 1)).astype(np.int32), 0, width - 1)
    y = np.clip(np.rint((1.0 - uv[:, 1]) * (height - 1)).astype(np.int32), 0, height - 1)
    colors = pixels[y, x, :3]
    if not np.isfinite(colors).all():
        colors = np.tile(np.asarray(fallback, dtype=np.float32).reshape(1, 3), (len(uv), 1))
    return np.ascontiguousarray(colors, dtype=np.float32)


def current_visual_vertices(vgeom: Any) -> np.ndarray:
    if vgeom._entity._morph.enable_custom_vverts:
        return flatten_points(vgeom.get_vverts())

    import genesis as gs
    import genesis.utils.geom as geom_utils
    from genesis.utils.misc import qd_to_torch
    import torch

    solver = vgeom._solver
    vgeoms_pos = qd_to_torch(solver.vgeoms_state.pos, None, transpose=True, copy=None)
    vgeoms_quat = qd_to_torch(solver.vgeoms_state.quat, None, transpose=True, copy=None)
    init = torch.as_tensor(vgeom.init_vverts, dtype=gs.tc_float, device=gs.device)
    pos = vgeoms_pos[..., vgeom.idx, :].unsqueeze(-2)
    quat = vgeoms_quat[..., vgeom.idx, :].unsqueeze(-2)
    tensor = geom_utils.transform_by_trans_quat(init, pos, quat)
    return flatten_points(tensor[0] if solver.n_envs == 0 else tensor)


def particle_surface_from_points(
    points: np.ndarray,
    *,
    radius: float,
    spacing: float,
    smooth_sigma: float,
    level_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if ndimage is None or measure is None:
        return None
    points = np.asarray(points, dtype=np.float32)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 8:
        return None

    origin = points.min(axis=0) - max(radius * 2.5, spacing * 2.5)
    upper = points.max(axis=0) + max(radius * 2.5, spacing * 2.5)
    dims = np.ceil((upper - origin) / spacing).astype(np.int32) + 1
    if int(np.prod(dims)) > 520000:
        scale = (float(np.prod(dims)) / 520000.0) ** (1.0 / 3.0)
        spacing *= scale
        dims = np.ceil((upper - origin) / spacing).astype(np.int32) + 1
    dims = np.maximum(dims, np.array([8, 8, 8], dtype=np.int32))

    coords = np.rint((points - origin) / spacing).astype(np.int32)
    coords = np.clip(coords, 0, dims - 1)
    field = np.zeros(tuple(int(value) for value in dims), dtype=np.float32)
    np.add.at(field, (coords[:, 0], coords[:, 1], coords[:, 2]), 1.0)
    field = ndimage.gaussian_filter(field, sigma=float(smooth_sigma), mode="constant")
    peak = float(field.max())
    if peak <= 1e-6:
        return None
    level = max(peak * float(level_fraction), peak * 0.035)
    try:
        vertices, faces, normals, _ = measure.marching_cubes(field, level=level, spacing=(spacing, spacing, spacing))
    except (RuntimeError, ValueError):
        return None
    if len(vertices) == 0 or len(faces) == 0:
        return None
    return (vertices + origin[None, :]).astype(np.float32), faces.astype(np.int32), normals.astype(np.float32)


def precompute_surfaces(frames: np.ndarray, track: dict[str, Any]) -> dict[str, np.ndarray] | None:
    surfaces = []
    last_surface = None
    for points in frames:
        surface = particle_surface_from_points(
            points,
            radius=float(track.get("surface_radius", 0.018)),
            spacing=float(track.get("surface_spacing", 0.006)),
            smooth_sigma=float(track.get("surface_smooth_sigma", 1.6)),
            level_fraction=float(track.get("surface_level_fraction", 0.06)),
        )
        if surface is None:
            surface = last_surface
        else:
            last_surface = surface
        surfaces.append(surface)

    valid = [surface for surface in surfaces if surface is not None]
    if not valid:
        return None
    max_points = max(len(surface[0]) for surface in valid)
    max_faces = max(len(surface[1]) for surface in valid)
    surface_points = np.zeros((len(frames), max_points, 3), dtype=np.float32)
    surface_normals = np.zeros((len(frames), max_points, 3), dtype=np.float32)
    surface_faces = np.zeros((len(frames), max_faces, 3), dtype=np.int32)
    num_points = np.zeros((len(frames),), dtype=np.int32)
    num_faces = np.zeros((len(frames),), dtype=np.int32)
    for frame, surface in enumerate(surfaces):
        if surface is None:
            continue
        vertices, faces, normals = surface
        surface_points[frame, : len(vertices)] = vertices
        surface_normals[frame, : len(vertices)] = normals
        surface_faces[frame, : len(faces)] = faces
        num_points[frame] = len(vertices)
        num_faces[frame] = len(faces)
    return {
        "surface_points": surface_points,
        "surface_normals": surface_normals,
        "surface_faces": surface_faces,
        "surface_num_points": num_points,
        "surface_num_faces": num_faces,
    }


class TrackRecorder:
    def __init__(self, output_dir: Path, demo_id: str, fps: int, camera: dict[str, Any], scene: dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.texture_dir = self.output_dir / "textures"
        self.demo_id = demo_id
        self.fps = int(fps)
        self.camera = camera
        self.scene = scene
        self.tracks: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}

    def add_mpm_visual_mesh(self, entity: Any, name: str, color: tuple[float, float, float], *, flip_uv_v: bool = False) -> None:
        faces = to_numpy(entity.vmesh.trimesh.faces, dtype=np.int32).reshape(-1, 3)
        uvs = getattr(entity.vmesh, "uvs", None)
        uvs = None if uvs is None else to_numpy(uvs, dtype=np.float32)
        if uvs is not None and uvs.size == 0:
            uvs = None
        surface_info = serialize_surface(entity.surface, self.output_dir, self.texture_dir, name)
        vertex_colors = sampled_vertex_colors(surface_info, self.output_dir, uvs, color, flip_v=flip_uv_v)
        self.tracks.append(
            {
                "kind": "mpm_visual_mesh",
                "entity": entity,
                "name": name,
                "label": name,
                "color": color,
                "faces": faces,
                "uvs": uvs,
                "flip_uv_v": bool(flip_uv_v),
                "vertex_colors": vertex_colors,
                "genesis_surface": surface_info,
                "frames": [],
            }
        )

    def add_particle_surface(
        self,
        entity: Any,
        name: str,
        color: tuple[float, float, float],
        *,
        max_points: int,
        material: str,
        surface_radius: float,
        surface_spacing: float,
        surface_smooth_sigma: float,
        surface_level_fraction: float,
        lower_bound: tuple[float, float, float] | None = None,
        upper_bound: tuple[float, float, float] | None = None,
    ) -> None:
        self.tracks.append(
            {
                "kind": "particles",
                "entity": entity,
                "name": name,
                "label": name,
                "color": color,
                "material": material,
                "max_points": int(max_points),
                "surface_radius": float(surface_radius),
                "surface_spacing": float(surface_spacing),
                "surface_smooth_sigma": float(surface_smooth_sigma),
                "surface_level_fraction": float(surface_level_fraction),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "frames": [],
            }
        )

    def add_static_3dgs(self, name: str, gaussian: dict[str, Any], *, casts_shadows: bool = True) -> None:
        self.tracks.append(
            {
                "kind": "particlefield_3dgs",
                "name": name,
                "label": name,
                "color": (1.0, 1.0, 1.0),
                "static_3dgs": gaussian,
                "casts_shadows": bool(casts_shadows),
            }
        )

    def add_static_mesh(
        self,
        name: str,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: tuple[float, float, float],
        *,
        material: str = "matte",
        double_sided: bool = False,
    ) -> None:
        self.tracks.append(
            {
                "kind": "static_mesh",
                "name": name,
                "label": name,
                "color": color,
                "material": material,
                "points": np.asarray(vertices, dtype=np.float32),
                "faces": np.asarray(faces, dtype=np.int32).reshape(-1, 3),
                "genesis_surface": {
                    "class": "Default",
                    "smooth": False,
                    "default_roughness": 1.0,
                    "double_sided": bool(double_sided),
                },
            }
        )

    def capture(self) -> None:
        mpm_solvers = []
        seen = set()
        for track in self.tracks:
            if track["kind"] == "mpm_visual_mesh":
                solver = track["entity"].solver
                if id(solver) not in seen:
                    mpm_solvers.append(solver)
                    seen.add(id(solver))
        for solver in mpm_solvers:
            solver.update_render_fields()

        for track in self.tracks:
            if track["kind"] == "mpm_visual_mesh":
                entity = track["entity"]
                vertices = entity.solver.vverts_render.pos.to_numpy()[entity.vvert_start : entity.vvert_end, 0]
                track["frames"].append(np.ascontiguousarray(vertices, dtype=np.float32))
            elif track["kind"] == "particles":
                track["frames"].append(self._particle_frame(track))

    def _particle_frame(self, track: dict[str, Any]) -> np.ndarray:
        entity = track["entity"]
        points = flatten_points(entity.get_particles_pos())
        active = np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 1.0e-7)
        if hasattr(entity, "get_particles_active"):
            active_values = flatten_array(entity.get_particles_active(), dtype=bool)
            if len(active_values) == len(active):
                active &= active_values
        if track["lower_bound"] is not None:
            lower = np.asarray(track["lower_bound"], dtype=np.float32)
            active &= np.all(points > lower[None, :], axis=1)
        if track["upper_bound"] is not None:
            upper = np.asarray(track["upper_bound"], dtype=np.float32)
            active &= np.all(points < upper[None, :], axis=1)
        points = points[active]
        max_points = int(track["max_points"])
        if len(points) > max_points:
            indices = np.linspace(0, len(points) - 1, max_points).astype(np.int32)
            points = points[indices]
        frame = np.full((max_points, 3), np.nan, dtype=np.float32)
        frame[: len(points)] = points
        return frame

    def write(self, render_settings: dict[str, Any]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        manifest_tracks = []
        dynamic_frame_count = 0
        for index, track in enumerate(self.tracks):
            key = f"track_{index:03d}"
            manifest = {
                "key": key,
                "name": track["name"],
                "label": track["label"],
                "color": [float(value) for value in track["color"]],
            }
            if track["kind"] == "particlefield_3dgs":
                gaussian = track["static_3dgs"]
                payload[f"{key}_points"] = np.asarray(gaussian["points"], dtype=np.float32)
                payload[f"{key}_scales"] = np.asarray(gaussian["scales"], dtype=np.float32)
                payload[f"{key}_quats"] = np.asarray(gaussian["quats"], dtype=np.float32)
                payload[f"{key}_opacities"] = np.asarray(gaussian["opacities"], dtype=np.float32)
                payload[f"{key}_sh_coeffs"] = np.asarray(gaussian["sh"], dtype=np.float32)
                manifest.update(
                    {
                        "kind": "particlefield_3dgs",
                        "static": True,
                        "sh_degree": int(gaussian["degree"]),
                        "casts_shadows": bool(track["casts_shadows"]),
                    }
                )
            elif track["kind"] == "static_mesh":
                payload[f"{key}_points"] = np.asarray(track["points"], dtype=np.float32)
                payload[f"{key}_faces"] = np.asarray(track["faces"], dtype=np.int32)
                manifest.update(
                    {
                        "kind": "mesh",
                        "material": str(track.get("material", "matte")),
                        "genesis_surface": json_safe(track.get("genesis_surface")),
                    }
                )
            elif track["kind"] == "particles":
                frames = np.stack(track["frames"], axis=0).astype(np.float32)
                dynamic_frame_count = max(dynamic_frame_count, len(frames))
                payload[f"{key}_points"] = frames
                manifest.update(
                    {
                        "kind": "surface_mesh",
                        "material": track["material"],
                        "radius": float(track["surface_radius"]),
                        "surface_radius": float(track["surface_radius"]),
                        "surface_spacing": float(track["surface_spacing"]),
                        "surface_smooth_sigma": float(track["surface_smooth_sigma"]),
                        "surface_level_fraction": float(track["surface_level_fraction"]),
                    }
                )
                surface_payload = precompute_surfaces(frames, track)
                if surface_payload is not None:
                    manifest["surface_precomputed"] = True
                    for suffix, array in surface_payload.items():
                        payload[f"{key}_{suffix}"] = array
            else:
                frames = np.stack(track["frames"], axis=0).astype(np.float32)
                dynamic_frame_count = max(dynamic_frame_count, len(frames))
                payload[f"{key}_points"] = frames
                payload[f"{key}_faces"] = np.asarray(track["faces"], dtype=np.int32)
                manifest.update({"kind": "mesh"})
                if track.get("uvs") is not None:
                    uvs = np.asarray(track["uvs"], dtype=np.float32).copy()
                    if track.get("flip_uv_v"):
                        uvs[:, 1] = 1.0 - uvs[:, 1]
                    payload[f"{key}_uvs"] = uvs
                    manifest["uvs"] = True
                if track.get("vertex_colors") is not None:
                    payload[f"{key}_vertex_colors"] = np.asarray(track["vertex_colors"], dtype=np.float32)
                    manifest["vertex_colors"] = True
                if track.get("genesis_surface") is not None:
                    manifest["genesis_surface"] = json_safe(track["genesis_surface"])
            manifest_tracks.append(manifest)

        npz_path = self.output_dir / "simulation_tracks.npz"
        np.savez_compressed(npz_path, **payload)
        manifest = {
            "schema_version": "0.1",
            "demo_id": self.demo_id,
            "frames": int(dynamic_frame_count),
            "fps": int(self.fps),
            "camera": self.camera,
            "scene": self.scene,
            "tracks": manifest_tracks,
            "npz": "simulation_tracks.npz",
            "metrics": self.metrics,
            "render_settings": render_settings,
        }
        manifest_path = self.output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return self.output_dir
