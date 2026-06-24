from __future__ import annotations

import logging
import math
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .arrays import to_numpy
from .config import load_yaml, relative_path, resolve_path, rgba, section, vec3
from .gaussian import SH_C0, load_3dgs_ply
from .recording import json_safe


def ensure_grid_cloth_obj(path: Path, resolution: int, size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    if resolution < 4:
        raise ValueError("cloth.grid_resolution must be at least 4.")
    path.parent.mkdir(parents=True, exist_ok=True)

    vertices = []
    uvs = []
    for iy in range(resolution + 1):
        y = (iy / resolution - 0.5) * size
        for ix in range(resolution + 1):
            x = (ix / resolution - 0.5) * size
            vertices.append((x, y, 0.0))
            uvs.append((ix / resolution, iy / resolution))

    faces = []
    for iy in range(resolution):
        for ix in range(resolution):
            v00 = iy * (resolution + 1) + ix
            v10 = v00 + 1
            v01 = v00 + resolution + 1
            v11 = v01 + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))

    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Square cloth grid for Genesis IPC/FEM cloth.\n")
        for x, y, z in vertices:
            handle.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for u, v in uvs:
            handle.write(f"vt {u:.9f} {v:.9f}\n")
        for a, b, c in faces:
            handle.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")

    return np.asarray(faces, dtype=np.int32), np.asarray(uvs, dtype=np.float32)


def make_ipc_options(gs: Any, cfg: dict[str, Any]) -> Any:
    allowed = {
        "contact_enable",
        "contact_d_hat",
        "contact_friction_enable",
        "contact_resistance",
        "contact_eps_velocity",
        "n_linesearch_iterations",
        "linesearch_report_energy",
        "newton_tolerance",
        "newton_translation_tolerance",
        "newton_semi_implicit_enable",
        "linear_system_tolerance",
        "collision_detection_method",
        "enable_rigid_ground_contact",
        "enable_rigid_rigid_contact",
        "two_way_coupling",
    }
    return gs.options.IPCCouplerOptions(**{key: value for key, value in cfg.items() if key in allowed})


def make_fem_cloth_material(gs: Any, cfg: dict[str, Any]) -> Any:
    allowed = {
        "E",
        "nu",
        "rho",
        "thickness",
        "bending_stiffness",
        "model",
        "friction_mu",
        "contact_resistance",
        "hessian_invariant",
    }
    return gs.materials.FEM.Cloth(**{key: value for key, value in cfg.items() if key in allowed})


def make_rigid_material(gs: Any, cfg: dict[str, Any]) -> Any:
    allowed = {
        "rho",
        "friction",
        "needs_coup",
        "coup_friction",
        "coup_restitution",
        "contact_resistance",
        "coup_type",
    }
    return gs.materials.Rigid(**{key: value for key, value in cfg.items() if key in allowed})


def adjust_sh_radiance(sh: np.ndarray, gain: float) -> np.ndarray:
    sh = np.asarray(sh, dtype=np.float32).copy()
    if abs(float(gain) - 1.0) < 1.0e-6:
        return sh
    rgb = np.clip(sh[:, 0, :] * SH_C0 + 0.5, 0.0, 1.0)
    sh[:, 0, :] = (np.clip(rgb * float(gain), 0.0, 1.0) - 0.5) / SH_C0
    if sh.shape[1] > 1:
        sh[:, 1:, :] *= float(gain)
    return sh.astype(np.float32)


def fem_positions(cloth: Any) -> np.ndarray:
    pos = to_numpy(cloth.get_state().pos, dtype=np.float32)
    if pos.ndim == 3:
        pos = pos[0]
    return np.ascontiguousarray(pos.reshape(-1, 3), dtype=np.float32)


def build_scene(gs: Any, cfg: dict[str, Any], config_dir: Path) -> tuple[Any, Any, Any, np.ndarray, np.ndarray, dict[str, Any]]:
    sim_cfg = section(cfg, "simulation")
    camera_cfg = section(cfg, "camera")
    vis_cfg = section(cfg, "visualization")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=float(sim_cfg.get("dt", 0.008)),
            substeps=int(sim_cfg.get("substeps", 1)),
            gravity=vec3(sim_cfg.get("gravity", [0.0, 0.0, -9.81]), "simulation.gravity"),
        ),
        coupler_options=make_ipc_options(gs, section(cfg, "ipc_options")),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=vec3(camera_cfg.get("pos", [0.0, -6.9, 2.65]), "camera.pos"),
            camera_lookat=vec3(camera_cfg.get("lookat", [0.0, 0.0, 1.65]), "camera.lookat"),
            camera_fov=float(camera_cfg.get("fov", 40.0)),
            max_FPS=int(camera_cfg.get("viewer_max_fps", 120)),
        ),
        vis_options=gs.options.VisOptions(rendered_envs_idx=list(vis_cfg.get("rendered_envs_idx", [0]))),
        show_viewer=bool(sim_cfg.get("show_viewer", False)),
        show_FPS=bool(sim_cfg.get("show_fps", False)),
    )

    world_cfg = section(cfg, "world")
    plane_cfg = section(world_cfg, "plane")
    if plane_cfg.get("enabled", True):
        scene.add_entity(
            morph=gs.morphs.Plane(),
            material=make_rigid_material(gs, section(plane_cfg, "material")),
            surface=gs.surfaces.Default(
                color=rgba(plane_cfg.get("surface_color", [0.46, 0.47, 0.48, 1.0]), "world.plane.surface_color")
            ),
        )

    proxy_cfg = section(cfg, "proxy")
    collision_path = resolve_path(proxy_cfg["collision_mesh_file"], config_dir)
    visual_path = resolve_path(proxy_cfg.get("visual_mesh_file", proxy_cfg["collision_mesh_file"]), config_dir)
    if not collision_path.exists():
        raise FileNotFoundError(f"proxy.collision_mesh_file does not exist: {collision_path}")
    if not visual_path.exists():
        raise FileNotFoundError(f"proxy.visual_mesh_file does not exist: {visual_path}")

    proxy_material = make_rigid_material(gs, section(proxy_cfg, "material"))
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file=str(collision_path),
            fixed=True,
            collision=True,
            visualization=bool(proxy_cfg.get("show_collision_proxy_in_genesis", False)),
            decimate=False,
            convexify=False,
        ),
        material=proxy_material,
        surface=gs.surfaces.Default(color=rgba(proxy_cfg.get("surface_color", [0.72, 0.72, 0.70, 1.0]), "proxy.surface_color")),
    )

    extra_collision_paths = []
    extra_collision_meshes = []
    for value in proxy_cfg.get("extra_collision_mesh_files", []) or []:
        extra_path = resolve_path(value, config_dir)
        if not extra_path.exists():
            raise FileNotFoundError(f"proxy.extra_collision_mesh_files item does not exist: {extra_path}")
        extra_collision_paths.append(extra_path)
        extra_collision_meshes.append(trimesh.load(extra_path, force="mesh"))
        scene.add_entity(
            morph=gs.morphs.Mesh(
                file=str(extra_path),
                fixed=True,
                collision=True,
                visualization=bool(proxy_cfg.get("show_extra_collision_proxy_in_genesis", False)),
                decimate=False,
                convexify=False,
            ),
            material=proxy_material,
            surface=gs.surfaces.Default(
                color=rgba(proxy_cfg.get("extra_collision_surface_color", [0.88, 0.78, 0.18, 0.55]), "proxy.extra_collision_surface_color")
            ),
        )

    if bool(proxy_cfg.get("show_visual_proxy_in_genesis", True)):
        scene.add_entity(
            morph=gs.morphs.Mesh(
                file=str(visual_path),
                fixed=True,
                collision=False,
                visualization=True,
                decimate=False,
                convexify=False,
            ),
            material=gs.materials.Rigid(needs_coup=False),
            surface=gs.surfaces.Default(color=rgba(proxy_cfg.get("surface_color", [0.72, 0.72, 0.70, 1.0]), "proxy.surface_color")),
        )

    cloth_cfg = section(cfg, "cloth")
    cloth_mesh_path = resolve_path(cloth_cfg["generated_mesh_path"], config_dir)
    cloth_faces, cloth_uvs = ensure_grid_cloth_obj(
        cloth_mesh_path,
        resolution=int(cloth_cfg.get("grid_resolution", 36)),
        size=float(cloth_cfg.get("unit_size", 1.0)),
    )
    cloth = scene.add_entity(
        morph=gs.morphs.Mesh(
            file=str(cloth_mesh_path),
            scale=float(cloth_cfg.get("scale", 4.0)),
            pos=vec3(cloth_cfg.get("pos", [0.02, -0.95, 3.55]), "cloth.pos"),
            euler=vec3(cloth_cfg.get("euler", [0.0, 0.0, 3.0]), "cloth.euler"),
        ),
        material=make_fem_cloth_material(gs, section(cloth_cfg, "material")),
        surface=gs.surfaces.Plastic(color=rgba(cloth_cfg.get("surface_color", [0.06, 0.14, 0.68, 1.0]), "cloth.surface_color")),
    )

    width, height = camera_cfg.get("res", [960, 720])
    camera = scene.add_camera(
        res=(int(width), int(height)),
        pos=vec3(camera_cfg.get("pos", [0.0, -6.9, 2.65]), "camera.pos"),
        lookat=vec3(camera_cfg.get("lookat", [0.0, 0.0, 1.65]), "camera.lookat"),
        fov=float(camera_cfg.get("fov", 40.0)),
        GUI=bool(camera_cfg.get("gui", False)),
    )

    info = {
        "collision_path": collision_path,
        "visual_path": visual_path,
        "collision_mesh": trimesh.load(collision_path, force="mesh"),
        "extra_collision_paths": extra_collision_paths,
        "extra_collision_meshes": extra_collision_meshes,
        "cloth_mesh_path": cloth_mesh_path,
    }
    return scene, camera, cloth, cloth_faces, cloth_uvs, info


def export_tracks(cfg: dict[str, Any], config_dir: Path, out_dir: Path, cloth_frames: np.ndarray, cloth_faces: np.ndarray, cloth_uvs: np.ndarray, metrics: dict[str, Any]) -> Path:
    gaussian_cfg = section(cfg, "gaussian")
    cloth_cfg = section(cfg, "cloth")
    texture_path = cloth_cfg.get("texture_path")
    resolved_texture = resolve_path(texture_path, config_dir) if texture_path else None

    payload: dict[str, np.ndarray] = {
        "track_000_points": cloth_frames.astype(np.float32),
        "track_000_faces": cloth_faces.astype(np.int32),
        "track_000_uvs": cloth_uvs.astype(np.float32),
    }
    tracks: list[dict[str, Any]] = [
        {
            "key": "track_000",
            "name": "falling_cloth_mesh",
            "label": "falling_cloth_mesh",
            "kind": "mesh",
            "color": list(cloth_cfg.get("render_color", [0.055, 0.12, 0.62])),
            "material": str(cloth_cfg.get("render_material", "cloth")),
            "texture_path": relative_path(resolved_texture, out_dir) if resolved_texture else None,
            "metadata": {"simulator": "Genesis IPC FEM Cloth", "mesh_path": relative_path(metrics["cloth_mesh_path"], out_dir)},
        }
    ]

    if gaussian_cfg.get("enabled", True):
        ply_path = resolve_path(gaussian_cfg["ply_path"], config_dir)
        gaussian = load_3dgs_ply(
            ply_path,
            max_gaussians=int(gaussian_cfg.get("max_gaussians", 0)),
            seed=int(section(cfg, "run").get("seed", 0)),
        )
        payload.update(
            {
                "track_001_points": np.asarray(gaussian["points"], dtype=np.float32),
                "track_001_scales": (np.asarray(gaussian["scales"], dtype=np.float32) * float(gaussian_cfg.get("scale_gain", 1.0))).astype(np.float32),
                "track_001_quats": np.asarray(gaussian["quats"], dtype=np.float32),
                "track_001_opacities": np.clip(
                    np.asarray(gaussian["opacities"], dtype=np.float32) * float(gaussian_cfg.get("opacity_gain", 1.0)), 0.0, 1.0
                ),
                "track_001_sh_coeffs": adjust_sh_radiance(np.asarray(gaussian["sh"], dtype=np.float32), float(gaussian_cfg.get("radiance_gain", 0.78))),
            }
        )
        tracks.append(
            {
                "key": "track_001",
                "name": "family_statue_particlefield_3dgs",
                "label": "family_statue_3dgs",
                "kind": "particlefield_3dgs",
                "color": [0.72, 0.72, 0.68],
                "sh_degree": int(gaussian["degree"]),
                "projection_mode_hint": "perspective",
                "sorting_mode_hint": "cameraDistance",
                "casts_shadows": bool(gaussian_cfg.get("casts_shadows", True)),
                "metadata": {
                    "source_ply": relative_path(ply_path, out_dir),
                    "source_gaussians": int(gaussian["source_count"]),
                    "exported_gaussians": int(gaussian["exported_count"]),
                    "alignment_mode": "identity_full_scene",
                    "opacity_gain": float(gaussian_cfg.get("opacity_gain", 1.0)),
                    "radiance_gain": float(gaussian_cfg.get("radiance_gain", 0.78)),
                },
            }
        )
        metrics["gaussian_source_count"] = int(gaussian["source_count"])
        metrics["gaussian_exported_count"] = int(gaussian["exported_count"])

    npz_path = out_dir / "simulation_tracks.npz"
    np.savez_compressed(npz_path, **payload)

    render_cfg = section(cfg, "render_settings")
    camera_cfg = section(cfg, "camera")
    manifest = {
        "schema_version": "0.1",
        "demo_id": str(section(cfg, "output").get("demo_id", "cloth_statue_3dgs")),
        "title": "Mesh cloth sliding over a 3DGS-rendered statue scene",
        "category": "Genesis IPC FEM cloth and static 3DGS scene",
        "frames": int(cloth_frames.shape[0]),
        "fps": int(section(cfg, "video").get("fps", 60)),
        "camera": {
            "pos": list(camera_cfg.get("pos", [0.0, -6.9, 2.65])),
            "lookat": list(camera_cfg.get("lookat", [0.0, 0.0, 1.65])),
            "fov": float(camera_cfg.get("fov", 40.0)),
            "orbit": section(camera_cfg, "orbit"),
        },
        "scene": section(cfg, "render_scene"),
        "tracks": tracks,
        "npz": npz_path.name,
        "metrics": json_safe(metrics),
        "render_settings": render_cfg,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def run_simulation(config_path: str | Path, *, backend_override: str | None = None, output_dir_override: str | Path | None = None) -> Path:
    config_path = Path(config_path).resolve()
    config_dir = config_path.parent
    cfg = load_yaml(config_path)
    if backend_override:
        cfg.setdefault("run", {})["backend"] = backend_override

    import genesis as gs

    run_cfg = section(cfg, "run")
    backend = gs.gpu if str(run_cfg.get("backend", "gpu")).lower() == "gpu" else gs.cpu
    logging_level = getattr(logging, str(run_cfg.get("logging_level", "WARNING")).upper(), logging.WARNING)
    gs.init(
        backend=backend,
        precision=str(run_cfg.get("precision", "32")),
        seed=int(run_cfg.get("seed", 0)),
        logging_level=logging_level,
        performance_mode=bool(run_cfg.get("performance_mode", True)),
    )
    try:
        return _run_with_genesis(gs, cfg, config_dir, output_dir_override)
    finally:
        gs.destroy()


def _run_with_genesis(gs: Any, cfg: dict[str, Any], config_dir: Path, output_dir_override: str | Path | None) -> Path:
    output_cfg = section(cfg, "output")
    sim_cfg = section(cfg, "simulation")
    video_cfg = section(cfg, "video")
    out_dir = Path(output_dir_override).resolve() if output_dir_override else resolve_path(output_cfg.get("dir", "../outputs/cloth_statue_3dgs"), config_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    genesis_video = out_dir / str(output_cfg.get("genesis_video", "genesis_native.mp4"))
    if genesis_video.exists() and bool(output_cfg.get("overwrite", True)):
        genesis_video.unlink()

    scene, camera, cloth, cloth_faces, cloth_uvs, info = build_scene(gs, cfg, config_dir)
    scene.build(n_envs=int(sim_cfg.get("n_envs", 1)))

    frames = int(sim_cfg.get("frames", 300))
    steps_per_frame = int(sim_cfg.get("steps_per_frame", 2))
    fps = int(video_cfg.get("fps", 60))
    progress_interval = max(int(video_cfg.get("progress_interval", 20)), 1)
    dt_frame = float(sim_cfg.get("dt", 0.008)) * steps_per_frame

    cloth_frames = []
    mean_z = []
    min_z = []
    max_speed = []
    previous = None

    print(f"[cloth-statue] genesis video: {genesis_video}", flush=True)
    print(f"[cloth-statue] frames={frames}, steps_per_frame={steps_per_frame}, fps={fps}", flush=True)
    camera.start_recording()
    for frame in range(frames):
        current = fem_positions(cloth)
        cloth_frames.append(current)
        mean_z.append(float(np.mean(current[:, 2])))
        min_z.append(float(np.min(current[:, 2])))
        if previous is None:
            max_speed.append(0.0)
        else:
            max_speed.append(float(np.max(np.linalg.norm(current - previous, axis=1)) / max(dt_frame, 1.0e-8)))
        previous = current.copy()
        if frame % progress_interval == 0 or frame == frames - 1:
            print(f"[cloth-statue] frame {frame + 1}/{frames} mean_z={mean_z[-1]:.4f} max_speed={max_speed[-1]:.4f}", flush=True)
        camera.render(rgb=True)
        for _ in range(steps_per_frame):
            scene.step()
    camera.stop_recording(save_to_filename=str(genesis_video), fps=fps)

    cloth_arr = np.stack(cloth_frames).astype(np.float32)
    mean_z_arr = np.asarray(mean_z, dtype=np.float32)
    dz = np.diff(mean_z_arr)
    metrics = {
        "genesis_native_video": genesis_video.name,
        "physics_model": "Genesis IPC FEM Cloth",
        "proxy_collision_obj": str(info["collision_path"]),
        "proxy_visual_obj": str(info["visual_path"]),
        "proxy_collision_vertices": int(len(info["collision_mesh"].vertices)),
        "proxy_collision_faces": int(len(info["collision_mesh"].faces)),
        "proxy_collision_watertight": bool(info["collision_mesh"].is_watertight),
        "proxy_extra_collision_objs": [str(path) for path in info["extra_collision_paths"]],
        "proxy_extra_collision_vertices": [int(len(mesh.vertices)) for mesh in info["extra_collision_meshes"]],
        "proxy_extra_collision_faces": [int(len(mesh.faces)) for mesh in info["extra_collision_meshes"]],
        "cloth_mesh_path": info["cloth_mesh_path"],
        "cloth_vertices": int(cloth_arr.shape[1]),
        "cloth_faces": int(len(cloth_faces)),
        "sim_dt": float(sim_cfg.get("dt", 0.008)),
        "steps_per_frame": steps_per_frame,
        "simulated_seconds": float(frames * steps_per_frame * float(sim_cfg.get("dt", 0.008))),
        "video_seconds": float(frames / fps),
        "cloth_mean_z_start": float(mean_z_arr[0]),
        "cloth_mean_z_end": float(mean_z_arr[-1]),
        "cloth_mean_drop": float(mean_z_arr[0] - mean_z_arr[-1]),
        "cloth_mean_z_max_upward_step": float(max(np.max(dz), 0.0)) if len(dz) else 0.0,
        "cloth_min_z_end": float(min_z[-1]),
        "cloth_frame_max_speed_p95": float(np.percentile(np.asarray(max_speed), 95.0)),
        "cloth_frame_max_speed_max": float(np.max(np.asarray(max_speed))),
        "finite": bool(np.isfinite(cloth_arr).all()),
    }
    metrics["physics_quality_ok"] = bool(
        metrics["finite"]
        and metrics["cloth_mean_drop"] > float(section(cfg, "validation").get("min_mean_drop", 0.20))
        and metrics["cloth_mean_z_max_upward_step"] < float(section(cfg, "validation").get("max_upward_mean_z_step", 0.05))
        and metrics["cloth_frame_max_speed_max"] < float(section(cfg, "validation").get("max_vertex_speed", 80.0))
    )
    manifest_path = export_tracks(cfg, config_dir, out_dir, cloth_arr, cloth_faces, cloth_uvs, metrics)
    print(f"[cloth-statue] manifest: {manifest_path}", flush=True)
    return out_dir
