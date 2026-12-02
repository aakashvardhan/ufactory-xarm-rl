r"""On-chip (self) calibration of one D435i's depth, in two explicit steps. The arm is never contacted.

  run SERIAL OUT_DIR    Save the camera's current calibration table (backup), run on-chip calibration on the live
                        scene and save the proposed table with its health scores. Nothing is written to the camera.
  apply SERIAL TABLE    Write a saved table (proposed, or a backup to restore) to the camera's flash.

Health (Intel): |health| < 0.25 good, 0.25-0.75 can be improved, > 0.75 needs calibration. The scene should be
static and textured (a table top is fine), roughly 0.3 m or more away, filling most of the view.

Usage (PYTHONPATH=logs/camera_sdk):
  .venv\Scripts\python.exe scripts\diagnostics\onchip_calibration.py run 250122074608 <out-dir>
  .venv\Scripts\python.exe scripts\diagnostics\onchip_calibration.py apply 250122074608 <out-dir>\proposed.bin
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyrealsense2 as rs

CALIBRATION = {"calib type": 0, "speed": 3, "scan parameter": 0, "white_wall_mode": 0}
TIMEOUT_MS = 30000


def device(serial):
    for found in rs.context().query_devices():
        if found.get_info(rs.camera_info.serial_number) == serial:
            return found.as_auto_calibrated_device()
    raise SystemExit(f"camera {serial} not found")


def run(serial, out_dir):
    out_dir.mkdir(parents=True)  # refuses an existing directory: a backup is never overwritten
    cam = device(serial)
    backup = bytes(cam.get_calibration_table())
    (out_dir / "backup.bin").write_bytes(backup)
    pipe, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.depth, 256, 144, rs.format.z16, 90)  # the profile on-chip calibration requires
    pipe.start(config)
    try:
        for _ in range(30):
            pipe.wait_for_frames()
        table, health = cam.run_on_chip_calibration(json.dumps(CALIBRATION), lambda progress: None, TIMEOUT_MS)
    finally:
        pipe.stop()
    proposed = bytes(table)
    (out_dir / "proposed.bin").write_bytes(proposed)
    health = list(health) if isinstance(health, (list, tuple)) else [health]
    report = {
        "serial": serial, "firmware": cam.get_info(rs.camera_info.firmware_version),
        "run_utc": datetime.now(timezone.utc).isoformat(), "settings": CALIBRATION, "health": health,
        "backup_sha256": hashlib.sha256(backup).hexdigest(), "proposed_sha256": hashlib.sha256(proposed).hexdigest(),
        "written_to_camera": False,
    }
    (out_dir / "onchip.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def apply(serial, table_path):
    cam = device(serial)
    table = table_path.read_bytes()
    cam.set_calibration_table(list(table))
    cam.write_calibration()
    print(json.dumps({"serial": serial, "written": str(table_path), "sha256": hashlib.sha256(table).hexdigest(),
                      "written_utc": datetime.now(timezone.utc).isoformat()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("serial")
    r.add_argument("out_dir", type=Path)
    a = sub.add_parser("apply")
    a.add_argument("serial")
    a.add_argument("table", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.serial, args.out_dir)
    else:
        apply(args.serial, args.table)


if __name__ == "__main__":
    main()
