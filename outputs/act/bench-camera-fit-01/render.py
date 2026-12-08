"""Apply the fitted calibration, fixture layout, and photo materials in Isaac."""

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from fit import ACT, OUT, ROOT, SETUP, RawEpisode, read_rgb, write_rgb
from fit import act_camera_intrinsics, matrix, pixels_to_plane, project_2d
from xarm_twin import cameras, lab


def material_assets(candidate):
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    # The existing bench UV has U along bench +Y and V along bench +X.
    source = read_rgb(OUT / "bench-camera-texture.png").transpose(1, 0, 2)[::-1, ::-1]
    use_photo = cv2.imread(str(OUT / "bench-camera-mask.png"), cv2.IMREAD_GRAYSCALE).T[::-1, ::-1] / 255
    fallback = read_rgb(ROOT / "assets/usd/textures/maple_blocks.png")
    fallback = cv2.resize(fallback, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    alpha = (cv2.distanceTransform((use_photo > 0.95).astype(np.uint8), cv2.DIST_L2, 5) / 45).clip(0, 1)[..., None]
    combined = source * alpha + fallback * (1 - alpha)

    # The wrist provides closer wood detail under the gripper, where the fixed camera is occluded.
    wrist_frame = candidate["wrist_material_frame"]
    with np.load(OUT / "selected-original-wrist.npz") as wrist_frames:
        wrist_rgb = wrist_frames[str(wrist_frame)]
    wrist_mask = np.zeros(wrist_rgb.shape[:2], dtype=np.uint8)
    cv2.fillPoly(wrist_mask, [np.array([(36, 205), (470, 203), (620, 270), (620, 455), (39, 455)])], 1)
    ratio = candidate["rasterized_texture_pixels_per_meter"]
    # U points along +Y and the image rows run from maximum X to minimum X.
    uv = np.array([[0, ratio, -lab.BENCH_Y0 * ratio],
                   [-ratio, 0, (lab.BENCH_X0 + lab.BENCH_SIZE[0]) * ratio], [0, 0, 1]])
    warp = uv @ np.array(candidate["wrist_material_projection"])
    size = (source.shape[1], source.shape[0])
    patch = cv2.warpPerspective(wrist_rgb, warp, size)
    mask = cv2.warpPerspective(wrist_mask, warp, size, flags=cv2.INTER_NEAREST)
    alpha = (cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 38).clip(0, 1)[..., None]
    combined = np.rint(combined * (1 - alpha) + patch * alpha).astype(np.uint8)
    write_rgb(OUT / "isaac-bench-albedo.png", combined)

    def layer(name, base):
        path = OUT / name
        root = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
        root.subLayerPaths = [(ROOT / "assets/usd" / base).as_posix()]
        usd = Usd.Stage.Open(root)
        default_prim = {"lab_bench.usd": "/World", "paper_cube.usd": "/Cube", "food_bowl.usd": "/Bowl"}
        usd.SetDefaultPrim(usd.GetPrimAtPath(default_prim[base]))
        return usd

    bench = layer("lab-bench-camera.usda", "lab_bench.usd")
    wood = UsdShade.Shader(bench.GetPrimAtPath("/World/Looks/BlockWood/Texture"))
    if not wood:
        raise ValueError("The bench texture shader is missing.")
    wood.GetInput("file").Set(Sdf.AssetPath("./isaac-bench-albedo.png"))
    bench.GetRootLayer().Save()

    photo = read_rgb(SETUP / "134322070512_rgb.png")
    top, right, bottom, left = [(358, 80), (396, 109), (365, 142), (329, 113)]
    image_order = np.float32([bottom, left, top, right])
    mapping = cv2.getPerspectiveTransform(image_order, np.float32([(0, 0), (255, 0), (255, 255), (0, 255)]))
    face = cv2.warpPerspective(photo, mapping, (256, 256), flags=cv2.INTER_CUBIC)
    write_rgb(OUT / "isaac-cube-face-a.png", face)

    cube = layer("paper-cube-camera.usda", "paper_cube.usd")
    cube.OverridePrim("/Cube/Looks/CameraPaper").GetReferences().AddInternalReference("/Cube/Looks/WrappedPaper")
    face_shader = UsdShade.Shader(cube.GetPrimAtPath("/Cube/Looks/CameraPaper/Texture"))
    if not face_shader:
        raise ValueError("The camera paper texture shader is missing.")
    face_shader.GetInput("file").Set(Sdf.AssetPath("./isaac-cube-face-a.png"))
    label = UsdShade.Material(cube.GetPrimAtPath("/Cube/Looks/CameraPaper"))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrimAtPath("/Cube/Paper/Face_0")).Bind(label)
    cube.GetRootLayer().Save()

    label_pixels = np.float32([(263, 29), (308, 59), (273, 102), (230, 77)])
    label_map = cv2.getPerspectiveTransform(label_pixels, np.float32([(0, 0), (191, 0), (191, 191), (0, 191)]))
    write_rgb(OUT / "isaac-bowl-label-b.png", cv2.warpPerspective(photo, label_map, (192, 192)))
    bowl = layer("food-bowl-camera.usda", "food_bowl.usd")
    label_camera = np.array(candidate["overhead"])
    label_z = lab.BOWL_FLOOR + 0.001
    label_camera[2, 3] -= label_z
    label_xy = project_2d(pixels_to_plane(matrix(act_camera_intrinsics("top_cam")), label_camera), label_pixels)
    yaw = math.radians(candidate["bowl_pose_fit"]["yaw_deg"])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    local = (label_xy - candidate["placements"]["bowl"][:2]) @ rotation
    mesh = UsdGeom.Mesh.Define(bowl, "/Bowl/CameraLabel")
    mesh.CreatePointsAttr([(*xy.tolist(), label_z) for xy in local])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([3, 2, 1, 0])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(0, 1), (1, 1), (1, 0), (0, 0)])
    material = UsdShade.Material.Define(bowl, "/Bowl/Looks/CameraLabel")
    shader = UsdShade.Shader.Define(bowl, "/Bowl/Looks/CameraLabel/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    texture = UsdShade.Shader.Define(bowl, "/Bowl/Looks/CameraLabel/Image")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./isaac-bowl-label-b.png"))
    uv_reader = UsdShade.Shader.Define(bowl, "/Bowl/Looks/CameraLabel/UV")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    bowl.GetRootLayer().Save()

    camera = np.array(candidate["overhead"])
    camera[2, 3] -= lab.CUBE_EDGE
    xy = project_2d(pixels_to_plane(matrix(act_camera_intrinsics("top_cam")), camera), [right, top])
    return float(np.arctan2(*(xy[1] - xy[0])[::-1]))


def apply_scene(cfg, candidate, yaw):
    from xarm_twin.act_sim import CAMERA_ENTITIES

    for key, transform in (("top_cam", candidate["overhead"]), ("gripper_cam", candidate["wrist_candidate"])):
        name = CAMERA_ENTITIES[key]
        camera = getattr(cfg.scene, name)
        pos, quat = cameras.opencv_to_usd(transform)
        setattr(cfg.scene, name, camera.replace(offset=camera.offset.replace(pos=pos, rot=cameras.xyzw(quat)),
                                               update_latest_camera_pose=True))
    cfg.scene.bench.spawn.usd_path = str(OUT / "lab-bench-camera.usda")
    cfg.scene.object.spawn.usd_path = str(OUT / "paper-cube-camera.usda")
    cfg.scene.bowl.spawn.usd_path = str(OUT / "food-bowl-camera.usda")
    cfg.scene.object.init_state.pos = tuple(candidate["placements"]["cube"])
    cfg.scene.object.init_state.rot = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    cfg.scene.bowl.init_state.pos = tuple(candidate["placements"]["bowl"])
    bowl_yaw = math.radians(candidate["bowl_pose_fit"]["yaw_deg"])
    cfg.scene.bowl.init_state.rot = cameras.xyzw((math.cos(bowl_yaw / 2), 0, 0, math.sin(bowl_yaw / 2)))


def main():
    import torch  # Load before Isaac Kit.
    import h5py  # Load before Kit's HDF5 DLL on Windows.
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg
    from scripts.diagnostics.render_studio_pose import render, write_comparison
    from xarm_twin.act_sim import ActSimCfg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, default=925, help="Raw qualification 009 frame for the matched view.")
    parser.add_argument("--output", type=Path, help="New directory for the matched render.")
    add_launcher_args(parser)
    args = parser.parse_args()
    candidate = json.loads((OUT / "scene-candidate.json").read_text())
    episode = RawEpisode(ACT / "qualification-e2e-01/episode-09")
    state = episode.samples["state"][args.frame]
    real = episode.images(args.frame)
    cfg = ActSimCfg()
    cfg.sim.device = args.device
    with launch_simulation(cfg, args):
        yaw = material_assets(candidate)
        apply_scene(cfg, candidate, yaw)
        cfg.scene.object.spawn.collision_props = CollisionPropertiesCfg(collision_enabled=False)
        cfg.scene.object.spawn.rigid_props = RigidBodyPropertiesCfg(disable_gravity=True)
        simulated, report = render(cfg, state)
        if report["simulated_cube_motion_since_reset_mm"] > 0.1:
            raise ValueError("The visual comparison requires a stationary cube.")
        report.update({"source_episode_frame": args.frame, "applied_candidate": str(OUT / "scene-candidate.json"),
                       "applied_cube_yaw_degrees": float(np.rad2deg(yaw)), "placements": candidate["placements"],
                       "camera_material": "rectified bench photographs and perspective-corrected A and B labels"})
        write_comparison(args.output or OUT / f"isaac-frame-{args.frame}", episode.root, real, simulated, report)


if __name__ == "__main__":
    main()
