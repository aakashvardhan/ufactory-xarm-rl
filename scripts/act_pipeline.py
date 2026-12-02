"""Capture, audit, export and evaluate the xArm7 ACT data pipeline."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xarm_twin.act_data import RawEpisode


def write_report(result, destination):
    report = json.dumps(result, indent=2) + "\n"
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    camera = commands.add_parser("cameras", help="Probe or record the approved USB RGB streams.")
    camera.add_argument("--seconds", type=float, default=60)
    camera.add_argument("--repeat", type=int, default=1, help="Run this many probes. Use 0 to monitor until interrupted.")
    camera.add_argument("--interval", type=float, default=3)
    camera.add_argument("--capture", type=Path)
    camera.add_argument("--operator-start", action="store_true", help="Wait for Enter after both USB cameras are ready.")
    camera.add_argument("--operator-stop", action="store_true", help="Stop at the next Enter or at --seconds, whichever comes first.")
    camera.add_argument("--report", type=Path, help="Append one JSON record per probe.")
    commands.add_parser("preview-wrist", help="Show the live wrist USB image rotated 180 degrees.")
    camera_review = commands.add_parser("camera-evidence", help="Render video and audit a raw two-camera take.")
    camera_review.add_argument("capture", type=Path)
    camera_review.add_argument("output", type=Path)

    real = commands.add_parser("ingest-studio", help="Align an offline measured Studio export to the raw USB frames.")
    real.add_argument("studio_export", type=Path)
    real.add_argument("cameras", type=Path)
    real.add_argument("output", type=Path)
    real.add_argument("--open-position", type=float, required=True)
    real.add_argument("--closed-position", type=float, required=True)
    real.add_argument("--clock-offset-s", type=float, required=True)
    real.add_argument("--verified-success", action="store_true")

    report = commands.add_parser(
        "ingest-report", help="Align a read-only controller-report recording and a jaw track to the raw USB frames.")
    report.add_argument("report_dir", type=Path, help="record_controller_report.py output (report.bin, report-recv.csv)")
    report.add_argument("cameras", type=Path)
    report.add_argument("jaw_track", type=Path, help="CSV time_unix_s,gripper_position[,phase] on the host unix clock")
    report.add_argument("output", type=Path)
    report.add_argument("--camera-minus-report-s", type=float, required=True,
                        help="Measured camera-to-report delay; session 01 pooled -0.0308 s.")
    report.add_argument("--open-position", type=float, required=True)
    report.add_argument("--closed-position", type=float, required=True)
    report.add_argument("--jaw-source", required=True, help="Where the jaw track came from, kept in the manifest.")
    report.add_argument("--verified-success", action="store_true")

    audit = commands.add_parser("audit")
    audit.add_argument("episode", type=Path)
    audit.add_argument("--lead", type=int, choices=(1, 2, 3), default=1)
    audit.add_argument("--report", type=Path)

    export = commands.add_parser("export")
    export.add_argument("output", type=Path)
    export.add_argument("episodes", type=Path, nargs="+")
    export.add_argument("--lead", type=int, choices=(1, 2, 3), required=True)
    export.add_argument("--pilot", action="store_true")
    export.add_argument("--trim-settled-tail", action="store_true",
                        help="For simulated pilots, stop training rows after one second of measured release.")
    dataset_audit = commands.add_parser("audit-dataset")
    dataset_audit.add_argument("dataset", type=Path)
    dataset_audit.add_argument("--report", type=Path)

    train = commands.add_parser("train")
    train.add_argument("dataset", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--steps", type=int)
    train.add_argument("--batch-size", type=int)

    score = commands.add_parser("evaluate-heldout")
    score.add_argument("checkpoint", type=Path)
    score.add_argument("dataset", type=Path, help="Dataset directory containing the split manifest.")
    score.add_argument("--stride", type=int, default=10)
    score.add_argument("--report", type=Path)
    score.add_argument("--smoke", action="store_true", help="Exercise inference on the pilot training split.")

    evidence = commands.add_parser("evidence")
    evidence.add_argument("episode", type=Path)
    evidence.add_argument("output", type=Path)
    compare = commands.add_parser("compare-replays")
    compare.add_argument("reference", type=Path)
    compare.add_argument("replays", type=Path, nargs="+")
    compare.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.command == "preview-wrist":
        from xarm_twin.act_cameras import preview_wrist_camera

        preview_wrist_camera()
        return 0
    if args.command == "camera-evidence":
        from xarm_twin.act_evidence import camera_evidence

        camera_evidence(args.capture, args.output)
        return 0
    if args.command == "cameras":
        from xarm_twin.act_cameras import capture_cameras

        if args.repeat < 0 or args.interval < 0 or (args.capture and args.repeat != 1):
            parser.error("Set a nonnegative repeat and interval. A raw capture requires exactly one run.")
        if args.operator_start and not args.capture:
            parser.error("--operator-start requires --capture.")
        if args.operator_stop and not args.operator_start:
            parser.error("--operator-stop requires --operator-start.")
        index, failed = 0, False
        while not args.repeat or index < args.repeat:
            index += 1
            record = {"run": index, "time_unix_s": time.time()}
            try:
                record.update({"passed": True, "metrics": capture_cameras(
                    args.seconds, args.capture, operator_start=args.operator_start, operator_stop=args.operator_stop
                )})
            except (OSError, ValueError, RuntimeError) as error:
                failed = True
                record.update({"passed": False, "error": str(error)})
            print(json.dumps(record), flush=True)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
            if not args.repeat or index < args.repeat:
                time.sleep(args.interval)
        return int(failed)
    if args.command == "ingest-studio":
        from xarm_twin.act_studio import ingest

        ingest(args.studio_export, args.cameras, args.output, open_position=args.open_position,
               closed_position=args.closed_position, clock_offset_s=args.clock_offset_s, success=args.verified_success)
        return 0
    if args.command == "ingest-report":
        from xarm_twin.act_report import ingest

        print(ingest(args.report_dir, args.cameras, args.jaw_track, args.output,
                     camera_minus_report_s=args.camera_minus_report_s, open_position=args.open_position,
                     closed_position=args.closed_position, jaw_source=args.jaw_source,
                     success=args.verified_success))
        return 0
    if args.command == "audit":
        write_report(RawEpisode(args.episode).audit(args.lead), args.report)
        return 0
    if args.command == "evidence":
        from xarm_twin.act_evidence import evidence

        evidence(RawEpisode(args.episode), args.output)
        return 0
    if args.command == "compare-replays":
        from xarm_twin.act_evidence import compare_replays

        write_report(compare_replays(RawEpisode(args.reference), [RawEpisode(path) for path in args.replays]),
                     args.report)
        return 0

    from xarm_twin import act_lerobot

    if args.command == "export":
        act_lerobot.export_dataset(args.output, [RawEpisode(ep) for ep in args.episodes],
                                   lead=args.lead, pilot=args.pilot, trim_settled_tail=args.trim_settled_tail)
    elif args.command == "train":
        steps = args.steps if args.steps is not None else (2 if args.smoke else 5000)
        batch = args.batch_size if args.batch_size is not None else (2 if args.smoke else 8)
        act_lerobot.train(args.dataset, args.output, smoke=args.smoke, steps=steps, batch_size=batch)
    else:
        manifest = json.loads((args.dataset / "act-dataset.json").read_text(encoding="utf-8"))
        if args.command == "audit-dataset":
            audits = {
                name: act_lerobot.audit_split(args.dataset / name, [RawEpisode(ep["episode"]) for ep in episodes],
                                              manifest["lead"], [ep.get("export_stop_raw_frame") for ep in episodes])
                for name, episodes in manifest["splits"].items()
            }
            write_report(audits, args.report)
            return 0
        split = "train" if args.smoke else "validation"
        records = manifest["splits"][split]
        episodes = [RawEpisode(ep["episode"]) for ep in records]
        stops = [ep.get("export_stop_raw_frame") for ep in records]
        evaluation = act_lerobot.score_episodes(args.checkpoint, episodes, manifest["lead"], args.stride, stops)
        write_report({"split": split, "results": evaluation}, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
