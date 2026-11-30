"""Inventory connected RealSense cameras and optionally test frames, without setting sensor options.

Example (using the SDK already downloaded for this workspace):
    python scripts/diagnostics/inspect_cameras.py --sdk-path logs/camera_sdk --output <directory> --probe-frames
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-frames", action="store_true")
    parser.add_argument("--rgb-size", nargs=2, type=int, default=(1280, 720), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--warmup-frames", type=int, default=0)
    parser.add_argument("--save-rgbd-samples", type=int, default=0, metavar="COUNT",
                        help="Keep native RGB, Z16, and SDK-aligned Z16 frames for the optics audit.")
    args = parser.parse_args()
    if min(*args.rgb_size, args.warmup_frames + 1, args.save_rgbd_samples + 1) < 1:
        parser.error("Frame counts must be nonnegative and dimensions must be positive.")
    if args.sdk_path:
        sys.path.insert(0, str(args.sdk_path.resolve()))
    import pyrealsense2 as rs

    args.output.mkdir(parents=True, exist_ok=True)
    inventory = {"schema_version": 1, "started_at_utc": utc_now(), "cameras": [],
                 "sensor_options_written": [], "frame_probe_requested": bool(args.probe_frames or args.save_rgbd_samples)}
    context = rs.context()
    devices = list(context.query_devices())
    info_names = ("name", "serial_number", "firmware_version", "recommended_firmware_version",
                  "physical_port", "usb_type_descriptor", "product_id", "product_line",
                  "asic_serial_number", "camera_locked")
    option_names = ("depth_units", "laser_power", "emitter_enabled", "enable_auto_exposure",
                    "exposure", "gain", "global_time_enabled")
    for device in devices:
        camera = {"observed_at_utc": utc_now(), "info": {}, "sensors": [],
                  "physical_role": None, "physical_role_status": "unconfirmed"}
        inventory["cameras"].append(camera)
        for name in info_names:
            field = getattr(rs.camera_info, name, None)
            if field is not None and device.supports(field):
                camera["info"][name] = device.get_info(field)
        serial = camera["info"]["serial_number"]
        for sensor in device.query_sensors():
            item = {"name": sensor.get_info(rs.camera_info.name), "options": {},
                    "supported_profile_count": len(sensor.get_stream_profiles())}
            for name in option_names:
                option = getattr(rs.option, name, None)
                if option is not None and sensor.supports(option):
                    try:
                        item["options"][name] = sensor.get_option(option)
                    except RuntimeError as error:
                        item.setdefault("read_errors", {})[name] = str(error)
            camera["sensors"].append(item)
        if args.probe_frames or args.save_rgbd_samples:
            probe = {"started_at_utc": utc_now(), "status": "failed"}
            camera["frame_probe"] = probe
            pipeline = rs.pipeline(context)
            started = False
            try:
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
                config.enable_stream(rs.stream.color, *args.rgb_size, rs.format.rgb8, 30)
                profile = pipeline.start(config)
                started = True
                import numpy as np
                from PIL import Image

                align = rs.align(rs.stream.color) if args.save_rgbd_samples else None
                captures = {"rgb": [], "depth_z16": [], "aligned_depth_z16": []}
                received = []
                host_times = []
                for _ in range(args.warmup_frames):
                    pipeline.wait_for_frames(3000)
                for _ in range(args.save_rgbd_samples or 10):
                    frames = pipeline.wait_for_frames(3000)
                    depth, color = frames.get_depth_frame(), frames.get_color_frame()
                    if not depth or not color:
                        continue
                    actual_exposure = rs.frame_metadata_value.actual_exposure
                    gain = rs.frame_metadata_value.gain_level
                    host_times.append(time.monotonic())
                    received.append({"host_unix_ns": time.time_ns(), "depth_frame_number": depth.get_frame_number(),
                                     "depth_timestamp_ms": depth.get_timestamp(),
                                     "depth_timestamp_domain": str(depth.get_frame_timestamp_domain()),
                                     "color_frame_number": color.get_frame_number(),
                                     "color_timestamp_ms": color.get_timestamp(),
                                     "color_timestamp_domain": str(color.get_frame_timestamp_domain()),
                                     "color_exposure_us": color.get_frame_metadata(actual_exposure)
                                     if color.supports_frame_metadata(actual_exposure) else None,
                                     "color_gain": color.get_frame_metadata(gain)
                                     if color.supports_frame_metadata(gain) else None})
                    if align is not None:
                        aligned = align.process(frames).get_depth_frame()
                        captures["rgb"].append(np.asanyarray(color.get_data()).copy())
                        captures["depth_z16"].append(np.asanyarray(depth.get_data()).copy())
                        captures["aligned_depth_z16"].append(np.asanyarray(aligned.get_data()).copy())
                if not received:
                    raise RuntimeError("No paired depth and colour frames received.")
                profiles = {}
                for stream_type in (rs.stream.depth, rs.stream.color):
                    video = profile.get_stream(stream_type).as_video_stream_profile()
                    intrinsics = video.get_intrinsics()
                    profiles[str(stream_type)] = {
                        "width": video.width(), "height": video.height(), "fps": video.fps(),
                        "format": str(video.format()), "intrinsics": {
                            "fx": intrinsics.fx, "fy": intrinsics.fy, "ppx": intrinsics.ppx,
                            "ppy": intrinsics.ppy, "model": str(intrinsics.model),
                            "coeffs": list(intrinsics.coeffs)}}
                extrinsics = profile.get_stream(rs.stream.depth).get_extrinsics_to(profile.get_stream(rs.stream.color))
                rgb_path = args.output / f"{serial}_rgb.png"
                Image.fromarray(np.asanyarray(color.get_data()).copy()).save(rgb_path)
                depth_data = np.asanyarray(depth.get_data())
                probe.update(status="passed", frames=received, active_profiles=profiles,
                             host_receive_span_seconds=host_times[-1] - host_times[0],
                             raw_depth_nonzero_fraction=float(np.count_nonzero(depth_data) / depth_data.size),
                             depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale(),
                             depth_to_color_extrinsics={"rotation_column_major": list(extrinsics.rotation),
                                                        "translation_m": list(extrinsics.translation)},
                             rgb_image=rgb_path.name)
                if align is not None:
                    raw_path = args.output / f"{serial}_rgbd.npz"
                    np.savez_compressed(raw_path, **{name: np.stack(values) for name, values in captures.items()})
                    probe["raw_rgbd_samples"] = raw_path.name
            except Exception as error:
                probe["error"] = str(error)
            finally:
                if started:
                    pipeline.stop()
                probe["finished_at_utc"] = utc_now()
        print(json.dumps({"serial": serial, "firmware": camera["info"].get("firmware_version"),
                          "usb": camera["info"].get("usb_type_descriptor"),
                          "frame_probe": camera.get("frame_probe", {}).get("status", "not_requested")}))
    inventory["finished_at_utc"] = utc_now()
    (args.output / "cameras.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    if not devices or any(camera.get("frame_probe", {}).get("status") == "failed" for camera in inventory["cameras"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
