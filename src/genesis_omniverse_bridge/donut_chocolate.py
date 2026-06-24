from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .arrays import flatten_points
from .config import deep_merge, load_yaml, resolve_path, rgba, section, vec2, vec3
from .donut_3dgs import replace_donut_mesh_tracks
from .gaussian import load_3dgs_asset, transformed_gaussians
from .recording import TrackRecorder


def make_mpm_material(gs: Any, material_cfg: dict[str, Any]) -> Any:
    model = str(material_cfg.get("constitutive", "elastoplastic")).strip().lower()
    common = {
        "E": float(material_cfg.get("E", 8.0e6)),
        "nu": float(material_cfg.get("nu", 0.28)),
        "rho": float(material_cfg.get("rho", 1500.0)),
        "sampler": str(material_cfg.get("sampler", "pbs")),
    }
    if model in {"elastic", "mpm_elastic"}:
        return gs.materials.MPM.Elastic(**common, model=str(material_cfg.get("elastic_model", "corotation")))
    if model not in {"elastoplastic", "elasto_plastic", "mpm_elastoplastic"}:
        raise ValueError(f"Unsupported MPM material model: {model}")
    return gs.materials.MPM.ElastoPlastic(
        **common,
        use_von_mises=bool(material_cfg.get("use_von_mises", False)),
        von_mises_yield_stress=float(material_cfg.get("von_mises_yield_stress", 85000.0)),
        yield_lower=float(material_cfg.get("yield_lower", 0.006)),
        yield_higher=float(material_cfg.get("yield_higher", 0.002)),
    )


def make_chocolate_material(gs: Any, material_cfg: dict[str, Any]) -> Any:
    solver = str(material_cfg.get("solver", "mpm")).strip().lower()
    if solver == "mpm":
        kwargs = {
            "E": float(material_cfg.get("E", 200000.0)),
            "nu": float(material_cfg.get("nu", 0.2)),
            "rho": float(material_cfg.get("rho", 1050.0)),
            "viscous": bool(material_cfg.get("viscous", True)),
            "mu": float(material_cfg.get("mu", 120.0)),
            "sampler": str(material_cfg.get("sampler", "regular")),
        }
        if material_cfg.get("lam") is not None:
            kwargs["lam"] = float(material_cfg["lam"])
        return gs.materials.MPM.Liquid(**kwargs)
    if solver != "sph":
        raise ValueError(f"Unsupported liquid solver: {solver}")
    return gs.materials.SPH.Liquid(
        rho=float(material_cfg.get("rho", 1050.0)),
        stiffness=float(material_cfg.get("stiffness", 60000.0)),
        exponent=float(material_cfg.get("exponent", 7.0)),
        mu=float(material_cfg.get("mu", 0.09)),
        gamma=float(material_cfg.get("gamma", 0.02)),
        sampler=str(material_cfg.get("sampler", "regular")),
    )


def set_mpm_velocity_with_spin(entity: Any, linear_velocity: np.ndarray, angular_velocity: np.ndarray | None = None) -> None:
    points = flatten_points(entity.get_particles_pos())
    linear = np.asarray(linear_velocity, dtype=np.float32).reshape(1, 3)
    if angular_velocity is not None and float(np.linalg.norm(angular_velocity)) > 1e-7:
        center = points.mean(axis=0, keepdims=True)
        velocity = linear + np.cross(np.asarray(angular_velocity, dtype=np.float32).reshape(1, 3), points - center)
    else:
        velocity = np.repeat(linear, len(points), axis=0)
    entity.set_velocity(np.ascontiguousarray(velocity, dtype=np.float32))


def add_plate(gs: Any, scene: Any, plate_cfg: dict[str, Any], rigid_material: Any) -> None:
    if not plate_cfg.get("enabled", True):
        return
    radius = float(plate_cfg.get("radius", 0.72))
    scene.add_entity(
        morph=gs.morphs.Cylinder(
            pos=(0.0, 0.0, float(plate_cfg.get("base_z", 0.018))),
            radius=radius,
            height=float(plate_cfg.get("base_height", 0.036)),
            fixed=True,
        ),
        material=rigid_material,
        surface=gs.surfaces.Default(color=rgba(plate_cfg.get("base_color", [0.92, 0.88, 0.80, 1.0]), "plate.base_color")),
    )
    rim_cfg = section(plate_cfg, "rim")
    if not rim_cfg.get("enabled", True):
        return
    segments = int(rim_cfg.get("segments", 32))
    rim_radius = float(rim_cfg.get("radius", radius))
    rim_width = float(rim_cfg.get("width", 0.035))
    rim_height = float(rim_cfg.get("height", 0.060))
    rim_z = float(rim_cfg.get("z", 0.062))
    arc = float(rim_cfg.get("arc_scale", 1.08)) * 2.0 * math.pi * rim_radius / segments
    color = rgba(rim_cfg.get("color", [0.90, 0.84, 0.74, 1.0]), "plate.rim.color")
    for index in range(segments):
        theta = 2.0 * math.pi * index / segments
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(rim_radius * math.cos(theta), rim_radius * math.sin(theta), rim_z),
                size=(arc, rim_width, rim_height),
                euler=(0.0, 0.0, math.degrees(theta) + 90.0),
                fixed=True,
            ),
            material=rigid_material,
            surface=gs.surfaces.Default(color=color),
        )


def box_mesh(pos: tuple[float, float, float], size: tuple[float, float, float], yaw_degrees: float) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * np.asarray(size, dtype=np.float32)
    corners = np.asarray(
        [
            [-half[0], -half[1], -half[2]],
            [half[0], -half[1], -half[2]],
            [half[0], half[1], -half[2]],
            [-half[0], half[1], -half[2]],
            [-half[0], -half[1], half[2]],
            [half[0], -half[1], half[2]],
            [half[0], half[1], half[2]],
            [-half[0], half[1], half[2]],
        ],
        dtype=np.float32,
    )
    yaw = math.radians(float(yaw_degrees))
    rotation = np.asarray(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    vertices = corners @ rotation.T + np.asarray(pos, dtype=np.float32)[None, :]
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return vertices.astype(np.float32), faces


def cylinder_mesh(pos: tuple[float, float, float], radius: float, height: float, segments: int = 64) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(pos, dtype=np.float32)
    z_bottom = center[2] - float(height) * 0.5
    z_top = center[2] + float(height) * 0.5
    vertices = []
    for z in (z_bottom, z_top):
        for index in range(segments):
            theta = 2.0 * math.pi * index / segments
            vertices.append((center[0] + radius * math.cos(theta), center[1] + radius * math.sin(theta), z))
    bottom_center = len(vertices)
    vertices.append((center[0], center[1], z_bottom))
    top_center = len(vertices)
    vertices.append((center[0], center[1], z_top))

    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        bottom0, bottom1 = index, nxt
        top0, top1 = segments + index, segments + nxt
        faces.append((bottom0, bottom1, top1))
        faces.append((bottom0, top1, top0))
        faces.append((bottom_center, bottom0, bottom1))
        faces.append((top_center, top1, top0))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def add_plate_tracks(recorder: TrackRecorder, plate_cfg: dict[str, Any]) -> None:
    if not plate_cfg.get("enabled", True) or not plate_cfg.get("render_as_tracks", True):
        return
    radius = float(plate_cfg.get("radius", 0.72))
    base_z = float(plate_cfg.get("base_z", 0.018))
    base_height = float(plate_cfg.get("base_height", 0.036))
    vertices, faces = cylinder_mesh((0.0, 0.0, base_z), radius, base_height, segments=int(plate_cfg.get("base_segments", 64)))
    recorder.add_static_mesh(
        "ceramic_plate_base",
        vertices,
        faces,
        tuple(rgba(plate_cfg.get("base_color", [0.92, 0.88, 0.80, 1.0]), "plate.base_color")[:3]),
        material="ceramic",
        double_sided=False,
    )

    rim_cfg = section(plate_cfg, "rim")
    if not rim_cfg.get("enabled", True):
        return
    segments = int(rim_cfg.get("segments", 32))
    rim_radius = float(rim_cfg.get("radius", radius))
    rim_width = float(rim_cfg.get("width", 0.035))
    rim_height = float(rim_cfg.get("height", 0.060))
    rim_z = float(rim_cfg.get("z", 0.062))
    arc = float(rim_cfg.get("arc_scale", 1.08)) * 2.0 * math.pi * rim_radius / segments
    color = tuple(rgba(rim_cfg.get("color", [0.90, 0.84, 0.74, 1.0]), "plate.rim.color")[:3])
    for index in range(segments):
        theta = 2.0 * math.pi * index / segments
        vertices, faces = box_mesh(
            (rim_radius * math.cos(theta), rim_radius * math.sin(theta), rim_z),
            (arc, rim_width, rim_height),
            math.degrees(theta) + 90.0,
        )
        recorder.add_static_mesh(f"ceramic_plate_rim_{index:02d}", vertices, faces, color, material="ceramic", double_sided=False)


def build_scene(gs: Any, cfg: dict[str, Any], config_dir: Path) -> tuple[Any, Any, Any, Any, Any]:
    sim_cfg = section(cfg, "simulation")
    rigid_cfg = section(cfg, "rigid_options")
    mpm_cfg = section(cfg, "mpm_options")
    sph_cfg = section(cfg, "sph_options")
    camera_cfg = section(cfg, "camera")
    vis_cfg = section(cfg, "visualization")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=float(sim_cfg.get("dt", 0.002)),
            substeps=int(sim_cfg.get("substeps", 320)),
            gravity=vec3(sim_cfg.get("gravity", [0.0, 0.0, -9.81]), "simulation.gravity"),
        ),
        rigid_options=gs.options.RigidOptions(
            enable_joint_limit=bool(rigid_cfg.get("enable_joint_limit", True)),
            enable_collision=bool(rigid_cfg.get("enable_collision", True)),
        ),
        mpm_options=gs.options.MPMOptions(
            lower_bound=vec3(mpm_cfg.get("lower_bound", [-3.0, -3.0, -1.0]), "mpm_options.lower_bound"),
            upper_bound=vec3(mpm_cfg.get("upper_bound", [3.0, 3.0, 5.5]), "mpm_options.upper_bound"),
            grid_density=int(mpm_cfg.get("grid_density", 48)),
            particle_size=float(mpm_cfg.get("particle_size", 0.014)),
            enable_CPIC=bool(mpm_cfg.get("enable_cpic", True)),
        ),
        sph_options=gs.options.SPHOptions(
            particle_size=float(sph_cfg.get("particle_size", 0.0055)),
            lower_bound=vec3(sph_cfg.get("lower_bound", [-1.5, -1.5, -0.2]), "sph_options.lower_bound"),
            upper_bound=vec3(sph_cfg.get("upper_bound", [1.5, 1.5, 2.0]), "sph_options.upper_bound"),
            pressure_solver=str(sph_cfg.get("pressure_solver", "DFSPH")),
            max_divergence_solver_iterations=int(sph_cfg.get("max_divergence_solver_iterations", 140)),
            max_density_solver_iterations=int(sph_cfg.get("max_density_solver_iterations", 140)),
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=vec3(camera_cfg.get("pos", [0.02, 1.0, 0.42]), "camera.pos"),
            camera_lookat=vec3(camera_cfg.get("lookat", [0.045, 0.0, 0.135]), "camera.lookat"),
            camera_fov=float(camera_cfg.get("fov", 30.0)),
            max_FPS=int(camera_cfg.get("viewer_max_fps", 120)),
        ),
        vis_options=gs.options.VisOptions(
            visualize_mpm_boundary=bool(vis_cfg.get("visualize_mpm_boundary", False)),
            rendered_envs_idx=list(vis_cfg.get("rendered_envs_idx", [0])),
            n_support_neighbors=int(vis_cfg.get("n_support_neighbors", 20)),
        ),
        show_viewer=bool(sim_cfg.get("show_viewer", False)),
        show_FPS=bool(sim_cfg.get("show_fps", False)),
    )

    world_cfg = section(cfg, "world")
    rigid_material = gs.materials.Rigid(
        needs_coup=bool(section(world_cfg, "rigid_material").get("needs_coup", True)),
        coup_friction=float(section(world_cfg, "rigid_material").get("coup_friction", 0.2)),
    )
    if section(world_cfg, "plane").get("enabled", True):
        scene.add_entity(gs.morphs.Plane(), material=rigid_material)
    add_plate(gs, scene, section(world_cfg, "plate"), rigid_material)

    donuts_cfg = section(cfg, "donuts")
    common_cfg = section(donuts_cfg, "common")
    base_material_cfg = section(donuts_cfg, "material")

    def add_donut(name: str) -> Any:
        object_cfg = section(donuts_cfg, name)
        material_cfg = deep_merge(base_material_cfg, object_cfg.get("material"))
        return scene.add_entity(
            material=make_mpm_material(gs, material_cfg),
            morph=gs.morphs.Mesh(
                file=str(resolve_path(object_cfg["mesh_path"], config_dir)),
                fixed=bool(object_cfg.get("fixed", False)),
                pos=vec3(object_cfg.get("pos", [0.0, 0.0, 0.5]), f"donuts.{name}.pos"),
                euler=vec3(object_cfg.get("euler", common_cfg.get("euler", [0.0, 0.0, 0.0])), f"donuts.{name}.euler"),
                scale=float(object_cfg.get("scale", common_cfg.get("scale", 1.0))),
            ),
        )

    black_donut = add_donut("black")
    pink_donut = add_donut("pink")

    emitter_cfg = section(cfg, "emitter")
    emitter = scene.add_emitter(
        material=make_chocolate_material(gs, section(emitter_cfg, "material")),
        max_particles=int(emitter_cfg.get("max_particles", 16000)),
        surface=gs.surfaces.Rough(
            color=rgba(emitter_cfg.get("surface_color", [0.20, 0.075, 0.025, 1.0]), "emitter.surface_color"),
            vis_mode=str(emitter_cfg.get("surface_vis_mode", "particle")),
        ),
    )

    width, height = camera_cfg.get("res", [640, 480])
    camera = scene.add_camera(
        res=(int(width), int(height)),
        pos=vec3(camera_cfg.get("pos", [0.02, 1.0, 0.42]), "camera.pos"),
        lookat=vec3(camera_cfg.get("lookat", [0.045, 0.0, 0.135]), "camera.lookat"),
        fov=float(camera_cfg.get("fov", 30.0)),
        GUI=bool(camera_cfg.get("gui", False)),
    )
    return scene, camera, black_donut, pink_donut, emitter


def record_stride(cfg: dict[str, Any]) -> int:
    value = section(cfg, "video").get("record_stride", "auto")
    if value is None or str(value).lower() == "auto":
        dt = float(section(cfg, "simulation").get("dt", 0.002))
        fps = int(section(cfg, "video").get("fps", 60))
        return max(round(1.0 / max(fps * dt, 1e-9)), 1)
    return max(int(value), 1)


def run_simulation(config_path: str | Path, *, backend_override: str | None = None, output_dir_override: str | Path | None = None) -> Path:
    config_path = Path(config_path).resolve()
    config_dir = config_path.parent
    cfg = load_yaml(config_path)
    if backend_override:
        cfg.setdefault("run", {})["backend"] = backend_override

    import genesis as gs

    run_cfg = section(cfg, "run")
    backend_name = str(run_cfg.get("backend", "gpu")).lower()
    backend = gs.gpu if backend_name == "gpu" else gs.cpu
    logging_level = getattr(logging, str(run_cfg.get("logging_level", "WARNING")).upper(), logging.WARNING)
    gs.init(
        backend=backend,
        precision=str(run_cfg.get("precision", "32")),
        seed=int(run_cfg.get("seed", 0)),
        logging_level=logging_level,
        performance_mode=bool(run_cfg.get("performance_mode", True)),
    )
    try:
        return _run_simulation_with_genesis(gs, cfg, config_dir, output_dir_override)
    finally:
        gs.destroy()


def _run_simulation_with_genesis(
    gs: Any,
    cfg: dict[str, Any],
    config_dir: Path,
    output_dir_override: str | Path | None,
) -> Path:
    output_cfg = section(cfg, "output")
    video_cfg = section(cfg, "video")
    sim_cfg = section(cfg, "simulation")
    camera_cfg = section(cfg, "camera")
    donuts_cfg = section(cfg, "donuts")
    emitter_cfg = section(cfg, "emitter")
    schedule_cfg = section(emitter_cfg, "schedule")
    motion_cfg = section(emitter_cfg, "motion")
    emit_cfg = section(emitter_cfg, "emit")

    output_dir = Path(output_dir_override).resolve() if output_dir_override else resolve_path(output_cfg.get("dir", "../outputs/donut_chocolate"), config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    genesis_video = output_dir / str(output_cfg.get("genesis_video", "genesis_native.mp4"))
    if genesis_video.exists() and bool(output_cfg.get("overwrite", True)):
        genesis_video.unlink()

    scene, camera, black_donut, pink_donut, emitter = build_scene(gs, cfg, config_dir)
    scene.build(n_envs=int(sim_cfg.get("n_envs", 0)))

    black_cfg = section(donuts_cfg, "black")
    pink_cfg = section(donuts_cfg, "pink")
    hold_black = bool(black_cfg.get("hold_until_release", True))
    black_free_mask = np.ones((len(flatten_points(black_donut.get_particles_pos())),), dtype=bool)
    if hold_black:
        black_free_mask[:] = False
        black_donut.set_free(black_free_mask)

    pink_velocity = np.asarray(vec3(pink_cfg.get("velocity", [0.0, 0.0, 0.0]), "donuts.pink.velocity"), dtype=np.float32)
    pink_angular_velocity = np.asarray(
        vec3(pink_cfg.get("angular_velocity", [0.0, 0.0, 0.0]), "donuts.pink.angular_velocity"),
        dtype=np.float32,
    )
    if float(np.linalg.norm(pink_velocity)) > 1e-7 or float(np.linalg.norm(pink_angular_velocity)) > 1e-7:
        set_mpm_velocity_with_spin(pink_donut, pink_velocity, pink_angular_velocity)

    black_velocity = np.asarray(vec3(black_cfg.get("velocity", [0.0, 0.0, 0.0]), "donuts.black.velocity"), dtype=np.float32)
    black_angular_velocity = np.asarray(
        vec3(black_cfg.get("angular_velocity", [0.0, 0.0, 0.0]), "donuts.black.angular_velocity"),
        dtype=np.float32,
    )
    black_release_frame = int(black_cfg.get("release_frame", 80))
    black_released = not hold_black

    fps = int(video_cfg.get("fps", 60))
    render_fps = int(video_cfg.get("render_fps", fps))
    stride_video = record_stride(cfg)
    track_stride = max(int(video_cfg.get("track_stride", 1)), 1)
    render_scene_cfg = dict(section(cfg, "render_scene"))
    background_cfg = section(cfg, "background_3dgs")
    if background_cfg.get("enabled", False):
        render_scene_cfg["background_3dgs"] = dict(background_cfg)

    recorder = TrackRecorder(
        output_dir,
        demo_id=str(output_cfg.get("demo_id", "donut_chocolate_3dgs")),
        fps=render_fps,
        camera={
            "pos": list(vec3(camera_cfg.get("pos", [0.02, 1.0, 0.42]), "camera.pos")),
            "lookat": list(vec3(camera_cfg.get("lookat", [0.045, 0.0, 0.135]), "camera.lookat")),
            "fov": float(camera_cfg.get("fov", 30.0)),
            "orbit": section(camera_cfg, "orbit"),
        },
        scene=render_scene_cfg,
    )
    add_plate_tracks(recorder, section(section(cfg, "world"), "plate"))
    recorder.add_mpm_visual_mesh(black_donut, "donut_black_mesh", (0.12, 0.07, 0.04), flip_uv_v=bool(black_cfg.get("flip_uv_v", True)))
    recorder.add_mpm_visual_mesh(pink_donut, "donut_pink_mesh", (1.0, 0.36, 0.58), flip_uv_v=bool(pink_cfg.get("flip_uv_v", True)))

    liquid_cfg = section(emitter_cfg, "surface_reconstruction")
    recorder.add_particle_surface(
        emitter.entity,
        "chocolate_surface",
        tuple(rgba(emitter_cfg.get("surface_color", [0.20, 0.075, 0.025, 1.0]), "emitter.surface_color")[:3]),
        max_points=int(liquid_cfg.get("max_points", emitter_cfg.get("max_particles", 16000))),
        material=str(liquid_cfg.get("material", "chocolate")),
        surface_radius=float(liquid_cfg.get("radius", 0.020)),
        surface_spacing=float(liquid_cfg.get("spacing", 0.006)),
        surface_smooth_sigma=float(liquid_cfg.get("smooth_sigma", 1.8)),
        surface_level_fraction=float(liquid_cfg.get("level_fraction", 0.055)),
        lower_bound=vec3(liquid_cfg.get("lower_bound", [-0.35, -0.35, -0.05]), "emitter.surface_reconstruction.lower_bound"),
        upper_bound=vec3(liquid_cfg.get("upper_bound", [0.45, 0.35, 0.62]), "emitter.surface_reconstruction.upper_bound"),
    )

    if background_cfg.get("enabled", True):
        gaussian = load_3dgs_asset(
            resolve_path(background_cfg["path"], config_dir),
            max_gaussians=int(background_cfg.get("max_gaussians", 0)),
            seed=int(background_cfg.get("seed", 0)),
        )
        gaussian = transformed_gaussians(
            gaussian,
            position=vec3(background_cfg.get("position", [0.0, -0.95, 0.32]), "background_3dgs.position"),
            scale=float(background_cfg.get("scale", 1.0)),
            recenter=bool(background_cfg.get("recenter", True)),
            center=vec3(background_cfg["center"], "background_3dgs.center") if background_cfg.get("center") else None,
            align_ground_z=background_cfg.get("align_ground_z"),
            ground_percentile=float(background_cfg.get("ground_percentile", 5.0)),
            splat_scale_multiplier=float(background_cfg.get("splat_scale_multiplier", 1.0)),
        )
        recorder.add_static_3dgs("background_3dgs", gaussian, casts_shadows=bool(background_cfg.get("casts_shadows", True)))

    start_frame = int(schedule_cfg.get("start_frame", 180))
    end_frame = int(schedule_cfg.get("end_frame", 320))
    emit_stride = max(int(schedule_cfg.get("stride", 1)), 1)
    axis = vec2(motion_cfg.get("axis", [-0.09, -0.035]), "emitter.motion.axis")
    path_delta = vec2(motion_cfg.get("path_delta", [0.04, 0.015]), "emitter.motion.path_delta")
    path_start_frame = int(motion_cfg.get("path_start_frame", start_frame))
    path_end_frame = int(motion_cfg.get("path_end_frame", end_frame))
    height = float(motion_cfg.get("height", 0.40))
    orbit_radius = float(motion_cfg.get("orbit_radius", 0.0))
    angular_velocity = float(motion_cfg.get("angular_velocity", 0.0))
    shake_x = float(motion_cfg.get("shake_x", 0.0))
    shake_y = float(motion_cfg.get("shake_y", 0.0))
    shake_hz = float(motion_cfg.get("shake_hz", 0.0))

    direction = np.asarray(vec3(emit_cfg.get("direction", [0.0, 0.0, -1.0]), "emitter.emit.direction"), dtype=np.float32)
    speed = float(emit_cfg.get("speed", 0.65))
    droplet_shape = str(emit_cfg.get("droplet_shape", "circle"))
    if droplet_shape == "rectangle":
        droplet_size = list(vec2(emit_cfg.get("droplet_size", [0.045, 0.014]), "emitter.emit.droplet_size"))
    else:
        droplet_size = float(emit_cfg.get("droplet_size", 0.028))
    droplet_length = emit_cfg.get("droplet_length")
    if droplet_length is not None:
        droplet_length = float(droplet_length)
    particle_sample_size = emit_cfg.get("particle_sample_size")
    if particle_sample_size is not None:
        particle_sample_size = float(particle_sample_size)

    steps = int(sim_cfg.get("steps", 420))
    dt = float(sim_cfg.get("dt", 0.002))
    camera.start_recording()
    captured_frames = 0
    for frame in range(steps):
        if not black_released and frame >= black_release_frame:
            black_donut.set_free(np.ones_like(black_free_mask, dtype=bool))
            set_mpm_velocity_with_spin(black_donut, black_velocity, black_angular_velocity)
            black_released = True

        if start_frame < frame < end_frame and (frame - start_frame) % emit_stride == 0:
            if path_end_frame > path_start_frame:
                alpha = (frame - path_start_frame) / float(path_end_frame - path_start_frame)
            else:
                alpha = 0.0
            alpha = float(np.clip(alpha, 0.0, 1.0))
            current_time = frame * dt
            emit_x = axis[0] + path_delta[0] * alpha + orbit_radius * math.cos(angular_velocity * current_time)
            emit_y = axis[1] + path_delta[1] * alpha + orbit_radius * math.sin(angular_velocity * current_time)
            if shake_hz and (shake_x or shake_y):
                wave = math.sin(2.0 * math.pi * shake_hz * current_time)
                emit_x += shake_x * wave
                emit_y += shake_y * wave
            emitter.emit(
                pos=np.asarray([emit_x, emit_y, height], dtype=np.float32),
                direction=direction,
                speed=speed,
                droplet_shape=droplet_shape,
                droplet_size=droplet_size,
                droplet_length=droplet_length,
                p_size=particle_sample_size,
            )

        if frame % track_stride == 0 or frame == steps - 1:
            recorder.capture()
            captured_frames += 1
        scene.step()
        if frame % stride_video == 0 or frame == steps - 1:
            camera.render(rgb=True)
    camera.stop_recording(save_to_filename=str(genesis_video), fps=fps)

    recorder.metrics.update(
        {
            "genesis_video": genesis_video.name,
            "captured_frames": captured_frames,
            "simulation_steps": steps,
            "track_stride": track_stride,
            "video_stride": stride_video,
        }
    )
    output_dir = recorder.write(section(cfg, "render_settings"))
    return replace_donut_mesh_tracks(output_dir, config_dir, section(cfg, "donut_3dgs_render"))
