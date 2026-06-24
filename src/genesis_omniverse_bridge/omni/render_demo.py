from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.timeline
import omni.ui as ui
import omni.usd
from omni.kit.async_engine import run_coroutine
from omni.kit.widget.viewport import ViewportWidget
from omni.kit.widget.viewport.capture import FileCapture
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

try:
    from pxr import UsdVol
except ImportError:  # pragma: no cover
    UsdVol = None

try:
    from pxr import UsdParticleField
except ImportError:  # pragma: no cover
    UsdParticleField = None


DEMO_DIR = Path(os.environ["OMNI_DEMO_DIR"]).resolve()
MANIFEST_PATH = DEMO_DIR / "manifest.json"
FRAME_DIR = DEMO_DIR / "rtx_frames"
USD_PATH = Path(os.environ.get("OMNI_DEMO_USD_PATH", str(DEMO_DIR / "stage.usdc"))).resolve()


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    override = os.environ.get("OMNI_DEMO_RENDER_OVERRIDE")
    if override:
        manifest.setdefault("render_settings", {}).update(json.loads(override))
    npz_path = Path(manifest["npz"])
    if not npz_path.is_absolute():
        manifest["npz"] = str((DEMO_DIR / npz_path).resolve())
    return manifest


def vec3f(values) -> Gf.Vec3f:
    return Gf.Vec3f(float(values[0]), float(values[1]), float(values[2]))


def vt_vec3f_array(values) -> Vt.Vec3fArray:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1, 3))
    return Vt.Vec3fArray.FromNumpy(array)


def vt_float_array(values) -> Vt.FloatArray:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1))
    return Vt.FloatArray.FromNumpy(array)


def normalize_quaternions(quats: np.ndarray) -> np.ndarray:
    quats = np.asarray(quats, dtype=np.float32)
    return quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1.0e-8)


def vt_quatf_array_wxyz(values) -> Vt.QuatfArray:
    quats = normalize_quaternions(values).reshape(-1, 4)
    return Vt.QuatfArray([Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])) for q in quats])


def sanitize_token(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)


def resolve_asset(path: str | None) -> Path | None:
    if not path:
        return None
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = DEMO_DIR / candidate
    return candidate.resolve() if candidate.exists() else None


def preview_material(
    stage: Usd.Stage,
    name: str,
    color: tuple[float, float, float],
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
    opacity: float = 1.0,
    specular: float = 0.45,
    texture: Path | None = None,
) -> UsdShade.Material:
    path = f"/World/Materials/{sanitize_token(name)}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if texture is not None:
        reader = UsdShade.Shader.Define(stage, f"{path}/PrimvarReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, f"{path}/DiffuseTexture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        tex.CreateInput("st", Sdf.ValueTypeNames.TexCoord2f).ConnectToSource(reader.ConnectableAPI(), "result")
        diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        diffuse.Set(vec3f(color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def texture_color(texture: dict | None, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    if not texture:
        return fallback
    values = texture.get("color") or texture.get("mean_color")
    if not values:
        return fallback
    rgb = list(values[:3])
    if len(rgb) == 1:
        rgb *= 3
    while len(rgb) < 3:
        rgb.append(rgb[-1] if rgb else 1.0)
    return tuple(float(np.clip(value, 0.0, 1.0)) for value in rgb[:3])


def texture_scalar(texture: dict | None, fallback: float) -> float:
    if not texture:
        return float(fallback)
    values = texture.get("color") or texture.get("mean_color")
    if not values:
        return float(fallback)
    return float(np.clip(float(values[0]), 0.0, 1.0))


def material_settings(track: dict) -> dict:
    if track.get("texture_path"):
        return {
            "color": tuple(track["color"]),
            "roughness": float(track.get("roughness", 0.74)),
            "metallic": 0.0,
            "opacity": 1.0,
            "specular": float(track.get("specular", 0.18)),
            "texture": resolve_asset(track.get("texture_path")),
        }
    surface = track.get("genesis_surface") or {}
    diffuse = surface.get("diffuse_texture") or surface.get("texture")
    if diffuse:
        return {
            "color": texture_color(diffuse, tuple(track["color"])),
            "roughness": texture_scalar(surface.get("roughness_texture"), surface.get("default_roughness", 0.55)),
            "metallic": 0.0,
            "opacity": texture_scalar(surface.get("opacity_texture"), 1.0),
            "specular": texture_scalar(surface.get("specular_texture"), 0.35),
            "texture": resolve_asset(diffuse.get("image_path")),
        }
    if track.get("material") == "chocolate":
        return {"color": (0.14, 0.045, 0.018), "roughness": 0.035, "metallic": 0.0, "opacity": 1.0, "specular": 0.95}
    if track.get("material") == "wood":
        return {"color": tuple(track["color"]), "roughness": 0.58, "metallic": 0.0, "opacity": 1.0, "specular": 0.22}
    return {"color": tuple(track["color"]), "roughness": 0.48, "metallic": 0.0, "opacity": 1.0, "specular": 0.35}


def bind_material(stage: Usd.Stage, prim: Usd.Prim, track: dict) -> None:
    settings = material_settings(track)
    material = preview_material(
        stage,
        f"{track['name']}_material",
        settings["color"],
        roughness=settings["roughness"],
        metallic=settings["metallic"],
        opacity=settings["opacity"],
        specular=settings["specular"],
        texture=settings.get("texture"),
    )
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    gprim = UsdGeom.Gprim(prim)
    gprim.CreateDisplayColorAttr([vec3f(settings["color"])])
    gprim.CreateDisplayOpacityAttr([float(settings["opacity"])])


def lookat_matrix(eye, target) -> Gf.Matrix4d:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, up)
    right /= max(float(np.linalg.norm(right)), 1.0e-12)
    true_up = np.cross(right, forward)
    true_up /= max(float(np.linalg.norm(true_up)), 1.0e-12)
    return Gf.Matrix4d(
        float(right[0]), float(right[1]), float(right[2]), 0.0,
        float(true_up[0]), float(true_up[1]), float(true_up[2]), 0.0,
        float(-forward[0]), float(-forward[1]), float(-forward[2]), 0.0,
        float(eye[0]), float(eye[1]), float(eye[2]), 1.0,
    )


def set_lookat(xformable, eye, target) -> None:
    xform = UsdGeom.Xformable(xformable)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(lookat_matrix(eye, target))


def set_camera(camera: UsdGeom.Camera, camera_data: dict, frames: int) -> None:
    orbit = camera_data.get("orbit") or {}
    if not orbit.get("enabled", False):
        set_lookat(camera, camera_data["pos"], camera_data["lookat"])
        return
    eye = np.asarray(camera_data["pos"], dtype=np.float64)
    target = np.asarray(camera_data["lookat"], dtype=np.float64)
    rel = eye - target
    degrees = float(orbit.get("degrees", 4.0))
    start_angle = math.radians(float(orbit.get("start_degrees", -0.5 * degrees)))
    end_angle = math.radians(float(orbit.get("end_degrees", 0.5 * degrees)))
    op = UsdGeom.Xformable(camera).AddTransformOp()
    for frame in range(max(frames, 1)):
        alpha = 0.0 if frames <= 1 else frame / float(frames - 1)
        angle = start_angle + (end_angle - start_angle) * alpha
        c, s = math.cos(angle), math.sin(angle)
        rotated = np.array([rel[0] * c - rel[1] * s, rel[0] * s + rel[1] * c, rel[2]], dtype=np.float64)
        op.Set(lookat_matrix(target + rotated, target), Usd.TimeCode(frame))


def add_box(stage: Usd.Stage, path: str, pos, size, color, *, material_name: str = "matte") -> None:
    cx, cy, cz = [float(v) for v in pos]
    sx, sy, sz = [float(v) * 0.5 for v in size]
    vertices = np.asarray(
        [
            (cx - sx, cy - sy, cz - sz), (cx + sx, cy - sy, cz - sz),
            (cx + sx, cy + sy, cz - sz), (cx - sx, cy + sy, cz - sz),
            (cx - sx, cy - sy, cz + sz), (cx + sx, cy - sy, cz + sz),
            (cx + sx, cy + sy, cz + sz), (cx - sx, cy + sy, cz + sz),
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
         (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)],
        dtype=np.int32,
    )
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(vt_vec3f_array(vertices))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.reshape(-1)])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    bind_material(stage, mesh.GetPrim(), {"name": path, "color": color, "material": material_name})


def cylinder_mesh(radius: float, height: float, segments: int = 96) -> tuple[np.ndarray, np.ndarray]:
    vertices = []
    for z in (-0.5 * height, 0.5 * height):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))
    vertices.append((0.0, 0.0, -0.5 * height))
    vertices.append((0.0, 0.0, 0.5 * height))
    bottom_center = 2 * segments
    top_center = bottom_center + 1
    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((index, segments + index, segments + nxt))
        faces.append((index, segments + nxt, nxt))
        faces.append((bottom_center, nxt, index))
        faces.append((top_center, segments + index, segments + nxt))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def add_cylinder(stage: Usd.Stage, path: str, pos, radius: float, height: float, color, *, material_name: str = "matte") -> None:
    vertices, faces = cylinder_mesh(radius, height)
    vertices += np.asarray(pos, dtype=np.float32)[None, :]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(vt_vec3f_array(vertices))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.reshape(-1)])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    bind_material(stage, mesh.GetPrim(), {"name": path, "color": color, "material": material_name})


def add_environment(stage: Usd.Stage, scene: dict) -> None:
    counter = scene.get("counter", {})
    if counter.get("enabled", True):
        add_box(stage, "/World/Environment/Counter", counter.get("pos", [0.0, 0.0, -0.055]), counter.get("size", [2.2, 2.2, 0.11]), counter.get("color", [0.48, 0.34, 0.22]), material_name="wood")
    wall = scene.get("back_wall", {})
    if wall.get("enabled", True):
        add_box(stage, "/World/Environment/BackWall", wall.get("pos", [0.0, -1.08, 0.58]), wall.get("size", [2.4, 0.05, 1.16]), wall.get("color", [0.62, 0.58, 0.52]), material_name="matte")
    plate = scene.get("plate", {})
    if plate.get("enabled", True):
        add_cylinder(stage, "/World/Environment/Plate", plate.get("pos", [0.0, 0.0, 0.018]), float(plate.get("radius", 0.72)), float(plate.get("height", 0.036)), plate.get("color", [0.88, 0.82, 0.70]), material_name="matte")


def add_mesh_uv(mesh: UsdGeom.Mesh, data: np.lib.npyio.NpzFile, track: dict, faces: np.ndarray, points: np.ndarray) -> None:
    key = f"{track['key']}_uvs"
    if key not in data.files:
        return
    uvs = np.asarray(data[key], dtype=np.float32).reshape(-1, 2)
    if len(uvs) == len(points):
        face_uv = [Gf.Vec2f(float(uvs[index, 0]), float(uvs[index, 1])) for index in faces.reshape(-1)]
    elif len(uvs) == faces.size:
        face_uv = [Gf.Vec2f(float(uv[0]), float(uv[1])) for uv in uvs]
    else:
        return
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(face_uv)


def add_mesh_vertex_colors(mesh: UsdGeom.Mesh, data: np.lib.npyio.NpzFile, track: dict, points: np.ndarray) -> bool:
    key = f"{track['key']}_vertex_colors"
    if key not in data.files:
        return False
    colors = np.asarray(data[key], dtype=np.float32).reshape(-1, 3)
    if len(colors) != len(points):
        return False
    color_attr = mesh.CreateDisplayColorAttr(vt_vec3f_array(colors))
    UsdGeom.Primvar(color_attr).SetInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDisplayOpacityAttr([1.0])
    return True


def define_mesh_track(stage: Usd.Stage, data: np.lib.npyio.NpzFile, track: dict, frame_indices: list[int]) -> None:
    path = f"/World/Simulation/{track['name']}"
    points = np.asarray(data[f"{track['key']}_points"], dtype=np.float32)
    faces = np.asarray(data[f"{track['key']}_faces"], dtype=np.int32).reshape(-1, 3)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(index) for index in faces.reshape(-1)])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(bool((track.get("genesis_surface") or {}).get("double_sided", True)))
    reference_points = points[0] if points.ndim == 3 else points
    uses_vertex_colors = add_mesh_vertex_colors(mesh, data, track, reference_points)
    if not uses_vertex_colors:
        add_mesh_uv(mesh, data, track, faces, reference_points)
    attr = mesh.CreatePointsAttr()
    if points.ndim == 2:
        attr.Set(vt_vec3f_array(points))
    else:
        for output_frame, source_frame in enumerate(frame_indices):
            attr.Set(vt_vec3f_array(points[source_frame]), Usd.TimeCode(output_frame))
    if not uses_vertex_colors:
        bind_material(stage, mesh.GetPrim(), track)


def define_surface_track(stage: Usd.Stage, data: np.lib.npyio.NpzFile, track: dict, frame_indices: list[int]) -> None:
    key = track["key"]
    path = f"/World/Simulation/{track['name']}/Surface"
    points_array = data[f"{key}_surface_points"]
    faces_array = data[f"{key}_surface_faces"]
    num_points = data[f"{key}_surface_num_points"]
    num_faces = data[f"{key}_surface_num_faces"]
    normals_array = data[f"{key}_surface_normals"] if f"{key}_surface_normals" in data.files else None
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    points_attr = mesh.CreatePointsAttr()
    counts_attr = mesh.CreateFaceVertexCountsAttr()
    indices_attr = mesh.CreateFaceVertexIndicesAttr()
    normals_attr = mesh.CreateNormalsAttr()
    mesh.SetNormalsInterpolation("vertex")
    for output_frame, source_frame in enumerate(frame_indices):
        n_points = int(num_points[source_frame])
        n_faces = int(num_faces[source_frame])
        time_code = Usd.TimeCode(output_frame)
        if n_points <= 0 or n_faces <= 0:
            points_attr.Set(Vt.Vec3fArray(), time_code)
            counts_attr.Set([], time_code)
            indices_attr.Set([], time_code)
            continue
        vertices = points_array[source_frame, :n_points]
        faces = faces_array[source_frame, :n_faces]
        points_attr.Set(vt_vec3f_array(vertices), time_code)
        counts_attr.Set([3] * n_faces, time_code)
        indices_attr.Set([int(index) for index in faces.reshape(-1)], time_code)
        if normals_array is not None:
            normals_attr.Set(vt_vec3f_array(normals_array[source_frame, :n_points]), time_code)
    bind_material(stage, mesh.GetPrim(), track)


def set_particlefield_shadow_casting(prim: Usd.Prim, casts_shadows: bool) -> None:
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(not casts_shadows)
    prim.CreateAttribute("omni:particleFieldCastsShadows", Sdf.ValueTypeNames.Bool).Set(bool(casts_shadows))


def set_array_attr(attr, values: np.ndarray, frames: int, converter) -> None:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 2:
        attr.Set(converter(values))
        return
    for frame in range(frames):
        attr.Set(converter(values[frame]), Usd.TimeCode(frame))


def define_particlefield_3dgs(stage: Usd.Stage, data: np.lib.npyio.NpzFile, track: dict, frame_indices: list[int]) -> None:
    key = track["key"]
    path = f"/World/Simulation/{track['name']}"
    if UsdParticleField is not None and hasattr(UsdParticleField, "ParticleField3DGaussianSplat"):
        schema = UsdParticleField.ParticleField3DGaussianSplat.Define(stage, path)
        prim = schema.GetPrim()
    elif UsdVol is not None and hasattr(UsdVol, "ParticleField3DGaussianSplat"):
        schema = UsdVol.ParticleField3DGaussianSplat.Define(stage, path)
        prim = schema.GetPrim()
    else:
        schema = None
        prim = stage.DefinePrim(path, "ParticleField3DGaussianSplat")

    points = np.asarray(data[f"{key}_points"], dtype=np.float32)
    if points.ndim == 3:
        points = points[frame_indices]
    frames = len(frame_indices)
    scales = np.asarray(data[f"{key}_scales"], dtype=np.float32)
    quats = np.asarray(data[f"{key}_quats"], dtype=np.float32)
    opacities = np.asarray(data[f"{key}_opacities"], dtype=np.float32)
    sh = np.asarray(data[f"{key}_sh_coeffs"], dtype=np.float32)
    sh_degree = int(track.get("sh_degree", 0))
    coeffs_per_gaussian = sh.shape[1] if sh.ndim == 3 else int((sh_degree + 1) ** 2)
    sh_flat = sh.reshape(-1, 3)

    def attr(method: str, name: str, type_name):
        return getattr(schema, method)() if schema is not None and hasattr(schema, method) else prim.CreateAttribute(name, type_name)

    set_array_attr(attr("CreatePositionsAttr", "positions", Sdf.ValueTypeNames.Point3fArray), points, frames, vt_vec3f_array)
    set_array_attr(attr("CreateScalesAttr", "scales", Sdf.ValueTypeNames.Float3Array), scales, frames, vt_vec3f_array)
    set_array_attr(attr("CreateOrientationsAttr", "orientations", Sdf.ValueTypeNames.QuatfArray), quats, frames, vt_quatf_array_wxyz)
    attr("CreateOpacitiesAttr", "opacities", Sdf.ValueTypeNames.FloatArray).Set(vt_float_array(opacities))
    attr("CreateRadianceSphericalHarmonicsDegreeAttr", "radiance:sphericalHarmonicsDegree", Sdf.ValueTypeNames.Int).Set(sh_degree)
    sh_attr = attr("CreateRadianceSphericalHarmonicsCoefficientsAttr", "radiance:sphericalHarmonicsCoefficients", Sdf.ValueTypeNames.Float3Array)
    sh_attr.Set(vt_vec3f_array(sh_flat))
    sh_primvar = UsdGeom.Primvar(sh_attr)
    sh_primvar.SetElementSize(coeffs_per_gaussian)
    sh_primvar.SetInterpolation(UsdGeom.Tokens.vertex)
    finite_points = points.reshape(-1, 3)
    finite_points = finite_points[np.isfinite(finite_points).all(axis=1)]
    if len(finite_points):
        UsdGeom.Boundable(prim).CreateExtentAttr(
            Vt.Vec3fArray([vec3f(finite_points.min(axis=0)), vec3f(finite_points.max(axis=0))])
        )
    prim.CreateAttribute("projectionModeHint", Sdf.ValueTypeNames.Token).Set(track.get("projection_mode_hint", "perspective"))
    prim.CreateAttribute("sortingModeHint", Sdf.ValueTypeNames.Token).Set(track.get("sorting_mode_hint", "cameraDistance"))
    set_particlefield_shadow_casting(prim, bool(track.get("casts_shadows", False)))


def frame_indices(total_frames: int) -> list[int]:
    request = os.environ.get("OMNI_DEMO_FRAME_LIST")
    if not request:
        return list(range(total_frames))
    selected = []
    for token in request.split(","):
        token = token.strip().lower()
        if not token:
            continue
        value = total_frames - 1 if token == "last" else int(token)
        if 0 <= value < total_frames:
            selected.append(value)
    return sorted(set(selected)) or list(range(total_frames))


def create_stage(manifest: dict) -> tuple[int, int, int, int]:
    data = np.load(manifest["npz"])
    if USD_PATH.exists():
        USD_PATH.unlink()
    stage = Usd.Stage.CreateNew(str(USD_PATH))
    source_frames = int(manifest["frames"])
    indices = frame_indices(source_frames)
    frames = len(indices)
    fps = int(manifest["fps"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Materials")
    UsdGeom.Xform.Define(stage, "/World/Environment")
    UsdGeom.Xform.Define(stage, "/World/Simulation")
    add_environment(stage, manifest.get("scene", {}))

    for track in manifest["tracks"]:
        if track["kind"] == "mesh":
            define_mesh_track(stage, data, track, indices)
        elif track["kind"] == "surface_mesh":
            define_surface_track(stage, data, track, indices)
        elif track["kind"] == "particlefield_3dgs":
            define_particlefield_3dgs(stage, data, track, indices)

    settings = manifest.get("render_settings", {})
    width = int(settings.get("width", 1280))
    height = int(settings.get("height", 720))
    camera_data = manifest["camera"]
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    set_camera(camera, camera_data, frames)
    horizontal_aperture = 20.955
    vertical_aperture = horizontal_aperture * height / width
    focal_length = vertical_aperture / (2.0 * math.tan(math.radians(float(camera_data.get("fov", 35.0))) / 2.0))
    camera.CreateHorizontalApertureAttr(horizontal_aperture)
    camera.CreateVerticalApertureAttr(vertical_aperture)
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(float(settings.get("dome_intensity", 240.0)))
    dome.CreateColorAttr(vec3f(settings.get("dome_color", [0.86, 0.88, 0.90])))
    key = UsdLux.RectLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(float(settings.get("key_intensity", 1800.0)))
    key.CreateWidthAttr(float(settings.get("key_width", 2.2)))
    key.CreateHeightAttr(float(settings.get("key_height", 2.2)))
    set_lookat(key, settings.get("key_pos", [1.15, 1.35, 1.8]), camera_data["lookat"])
    rim = UsdLux.RectLight.Define(stage, "/World/RimLight")
    rim.CreateIntensityAttr(float(settings.get("rim_intensity", 900.0)))
    rim.CreateWidthAttr(float(settings.get("rim_width", 1.2)))
    rim.CreateHeightAttr(float(settings.get("rim_height", 0.35)))
    set_lookat(rim, settings.get("rim_pos", [-1.0, -1.4, 1.0]), camera_data["lookat"])

    stage.GetRootLayer().Save()
    return frames, fps, width, height


async def wait_for_file(path: Path, timeout_seconds: float = 60.0) -> None:
    start = time.time()
    while time.time() - start < timeout_seconds:
        if path.exists() and path.stat().st_size > 0:
            return
        await omni.kit.app.get_app().next_update_async()
    raise TimeoutError(f"Timed out waiting for {path}")


async def render_frames(manifest: dict, frames: int, fps: int, width: int, height: int) -> None:
    settings = carb.settings.get_settings()
    render_settings = manifest.get("render_settings", {})
    path_tracing = bool(render_settings.get("path_tracing", True))
    spp = int(render_settings.get("spp", 32))
    settings.set("/rtx/rendermode", "PathTracing" if path_tracing else "RaytracedLighting")
    settings.set("/rtx/pathtracing/totalSpp", spp)
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/maxBounces", int(render_settings.get("max_bounces", 10)))
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", bool(render_settings.get("denoiser", True)))
    settings.set("/rtx/pathtracing/optixDenoiser/temporalMode/enabled", bool(render_settings.get("temporal_denoiser", False)))
    settings.set("/rtx/pathtracing/adaptiveSampling/enabled", bool(render_settings.get("adaptive_sampling", False)))
    settings.set("/app/window/width", width)
    settings.set("/app/window/height", height)

    if FRAME_DIR.exists():
        shutil.rmtree(FRAME_DIR)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)

    context = omni.usd.get_context()
    await context.open_stage_async(str(USD_PATH))
    if context.get_stage() is None:
        raise RuntimeError(f"Could not open {USD_PATH}")

    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(float(fps))
    timeline.set_start_time(0.0)
    timeline.set_end_time(float((frames - 1) / fps))
    timeline.pause()

    window = ui.Window("Genesis Omniverse Render", width=width, height=height, flags=ui.WINDOW_FLAGS_NO_SCROLLBAR)
    with window.frame:
        widget = ViewportWidget(resolution=(width, height), camera_path="/World/Camera", hd_engine="rtx")
    viewport = widget.viewport_api
    viewport.camera_path = Sdf.Path("/World/Camera")
    viewport.render_mode = "PathTracing" if path_tracing else "RaytracedLighting"
    viewport.resolution = (width, height)

    try:
        settle = int(render_settings.get("settle_frames", 60))
        for _ in range(settle):
            await omni.kit.app.get_app().next_update_async()
            await viewport.wait_for_rendered_frames(1)
        for index in range(frames):
            timeline.set_current_time(float(index / fps))
            timeline.commit()
            await omni.kit.app.get_app().next_update_async()
            frame_settle = int(render_settings.get("frame_settle_frames", max(8, min(spp, 64))))
            for _ in range(frame_settle):
                await omni.kit.app.get_app().next_update_async()
                await viewport.wait_for_rendered_frames(1)
            out_path = FRAME_DIR / f"{manifest['demo_id']}_{index:04d}.png"
            capture = viewport.schedule_capture(FileCapture(str(out_path)))
            if capture is None:
                raise RuntimeError("Viewport capture could not be scheduled.")
            await capture.wait_for_result()
            await wait_for_file(out_path)
            if index % 12 == 0 or index == frames - 1:
                print(f"[render] frame {index + 1}/{frames}", flush=True)
    finally:
        widget.destroy()
        window.destroy()


async def main_async() -> None:
    manifest = load_manifest()
    frames, fps, width, height = create_stage(manifest)
    print(f"[stage] {USD_PATH}", flush=True)
    await render_frames(manifest, frames, fps, width, height)


async def runner_async() -> None:
    try:
        await main_async()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        for _ in range(12):
            await omni.kit.app.get_app().next_update_async()
        omni.kit.app.get_app().post_quit()


def main() -> None:
    run_coroutine(runner_async())


if __name__ == "__main__":
    main()
