"""Probe or record the bench's two USB cameras, independently of the arm."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from tempfile import mkdtemp
from threading import Event, Thread
import time

import numpy as np

from xarm_twin.act_data import CAMERAS, FPS, IMAGE_SHAPE, check_image, image_path, orient_usb_rgb

# Frames, across both cameras, waiting for the disk: 10 s at 30 fps each, ~180 MB of RGB8 at 640x480. The capture
# loops only queue frames, so a disk stall up to that long costs no camera frames. A longer one blocks the loops, and
# the frame check then reports the frames the cameras dropped.
WRITE_QUEUE_FRAMES = 2 * 10 * FPS
# Colour sensor exposure (units of 100 us) and gain, both cameras. The D435i takes only 39, 78, 156 or 312; 78
# (7.8 ms) at gain 64 came closest to the auto-exposure brightness at the bench (mean grey 136 / 123 against 117 / 111
# for overhead / wrist, no saturation; 2026-12-01). Auto-exposure moves between steps as the scene changes, and with
# it the moment each image is taken; timing take 6's two taps differed by 16.7 ms.
RGB_EXPOSURE = 78
RGB_GAIN = 64


def _start_rgb(rs, context, camera):
    """Start a camera's RGB stream on the fixed exposure. Returns the pipeline, its profile and the colour sensor's
    settings as read back; raises, with the pipeline stopped, if the sensor did not take them."""
    height, width, _ = IMAGE_SHAPE
    pipe, config = rs.pipeline(context), rs.config()
    config.enable_device(CAMERAS[camera])
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, FPS)
    profile = pipe.start(config)
    try:
        sensor = profile.get_device().first_color_sensor()
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        sensor.set_option(rs.option.exposure, RGB_EXPOSURE)
        sensor.set_option(rs.option.gain, RGB_GAIN)
        settings = {"auto_exposure": bool(sensor.get_option(rs.option.enable_auto_exposure)),
                    "exposure": int(sensor.get_option(rs.option.exposure)),
                    "gain": int(sensor.get_option(rs.option.gain))}
        if settings != {"auto_exposure": False, "exposure": RGB_EXPOSURE, "gain": RGB_GAIN}:
            raise RuntimeError(f"{camera} colour sensor did not take exposure {RGB_EXPOSURE} and gain {RGB_GAIN} "
                               f"with auto-exposure off; it reads back {settings}.")
    except BaseException:
        pipe.stop()
        raise
    return pipe, profile, settings


def preview_wrist_camera():
    """Show the native wrist stream using the same orientation as ACT."""
    import cv2
    import pyrealsense2 as rs

    camera = "gripper_cam"
    title = "Live wrist camera - rotated 180 degrees (Esc to close)"
    pipe, _, _ = _start_rgb(rs, rs.context(), camera)
    try:
        frame = pipe.wait_for_frames(5000).get_color_frame()
        if not frame:
            raise RuntimeError("The wrist camera returned no RGB frame.")
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        first = True
        while True:
            if frame:
                rgb = orient_usb_rgb(camera, np.asanyarray(frame.get_data()))
                cv2.imshow(title, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if first:
                    print(f"Showing live {CAMERAS[camera]} RGB rotated 180 degrees.", flush=True)
                    first = False
            if cv2.waitKey(1) in (27, ord("q")):
                break
            try:
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break  # Win32 can remove the window before its visibility is queried.
            ready, frames = pipe.try_wait_for_frames(100)
            frame = frames.get_color_frame() if ready else None
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


def capture_cameras(seconds, destination=None, *, operator_start=False, operator_stop=False):
    import pyrealsense2 as rs

    if seconds < 1:
        raise ValueError("Capture duration must be at least one second.")
    if operator_stop:
        import sys

        if not operator_start or not sys.stdin.isatty():
            raise ValueError("Operator stop requires operator start in an interactive console.")
        if sys.platform == "win32":
            import msvcrt

            def entered():
                return msvcrt.kbhit() and msvcrt.getwch() == "\r"
        else:
            import select

            def entered():
                ready, _, _ = select.select([sys.stdin], [], [], 0)
                return bool(ready) and sys.stdin.readline().endswith("\n")
    context = rs.context()
    serials = {device.get_info(rs.camera_info.serial_number) for device in context.query_devices()}
    missing = set(CAMERAS.values()) - serials
    if missing:
        raise RuntimeError(f"Missing USB camera serials: {', '.join(sorted(missing))}")
    root = None
    if destination is not None:
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
        for camera in CAMERAS:
            (root / camera).mkdir()

    stop = Event()
    writes, write_errors = Queue(maxsize=WRITE_QUEUE_FRAMES), []

    def write():
        while (item := writes.get()) is not None:
            if write_errors:
                continue  # keep draining, so a capture loop never blocks on a full queue
            try:
                np.save(*item, allow_pickle=False)
            except Exception as error:
                write_errors.append(error)
                stop.set()

    def capture(camera, pipe, begin):
        rows = []
        while not stop.is_set() and time.monotonic() < begin + seconds:
            ok, frames = pipe.try_wait_for_frames(250)
            if not ok:
                continue
            frame = frames.get_color_frame()
            received = time.monotonic()
            if frame and not stop.is_set() and begin <= received < begin + seconds:
                rows.append([frame.get_frame_number(), frame.get_timestamp(),
                             str(frame.get_frame_timestamp_domain()), received])
                if root is not None:
                    # A copy: the frame goes back to librealsense now, and its memory with it, while the write waits.
                    image = np.array(frame.get_data())
                    check_image(image)
                    writes.put((image_path(root, camera, len(rows) - 1), image))
        return rows

    pipes, profiles = {}, {}
    try:
        for camera in ("gripper_cam", "top_cam"):
            pipe, profile, colour_sensor = _start_rgb(rs, context, camera)
            pipes[camera] = pipe
            lens = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            profiles[camera] = {"serial": CAMERAS[camera], "intrinsics": [lens.fx, lens.fy, lens.ppx, lens.ppy],
                                "colour_sensor": colour_sensor}
        if operator_start:
            input("Both USB cameras are ready. Press Enter when the Studio operator is ready to record. ")
            if operator_stop:
                print(f"Recording starts in 2 seconds and runs for up to {seconds:g} seconds. "
                      "Press Enter again after retreat and a brief view of the settled cube.", flush=True)
            else:
                print(f"Recording {seconds:g} seconds from both cameras, starting in 2 seconds.", flush=True)
        start = time.monotonic() + 2
        duration = seconds
        writer = Thread(target=write, name="camera-writer")
        writer.start()
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                futures = {key: workers.submit(capture, key, pipe, start) for key, pipe in pipes.items()}
                if operator_stop:
                    while time.monotonic() < start + seconds:
                        if any(future.done() and future.exception() for future in futures.values()):
                            stop.set()
                            break
                        if entered() and time.monotonic() >= start + 1:
                            duration = min(seconds, time.monotonic() - start)
                            stop.set()
                            break
                        time.sleep(0.025)
                frames = {key: future.result() for key, future in futures.items()}
        finally:  # the writer finishes every queued frame, and exits, even when a capture loop failed
            writes.put(None)
            writer.join()
        if write_errors:
            raise write_errors[0]
    finally:
        for pipe in reversed(list(pipes.values())):
            pipe.stop()
    report, errors = {}, []
    for key in CAMERAS:
        try:
            report[key] = frame_metrics(frames[key], duration)
        except ValueError as error:  # keep checking; the frames and their timestamps are still written below
            report[key] = {"frames": len(frames[key]), "error": str(error)}
            errors.append(f"{key}: {error}")
    if operator_stop:
        report["capture_duration_s"] = duration
    report["profiles"] = profiles
    try:
        comparable = not errors and host_clock_domain(frames)
    except ValueError:
        comparable = False  # each stream's own domains are still in its report entry
    if comparable:
        top = frame_times(frames["top_cam"])
        wrist = frame_times(frames["gripper_cam"])
        overlap = top[(top >= wrist[0]) & (top <= wrist[-1])]
        if len(overlap):
            skew = np.abs(wrist[nearest_indices(wrist, overlap)] - overlap) * 1e3
            report["nearest_camera_timestamp_delta_ms"] = {
                "median": float(np.median(skew)), "max": float(np.max(skew)),
            }
    if root is not None:
        (root / "capture.json").write_text(json.dumps({"schema": 1, "report": report, "frames": frames}) + "\n",
                                           encoding="utf-8")
    if errors:  # the capture stays in its temporary folder: never renamed to look like a valid one
        kept = f" Frames and timestamps kept in {root}." if root is not None else ""
        raise ValueError("; ".join(errors) + kept)
    if root is not None:
        root.rename(destination)
    return report


HOST_CLOCK_DOMAINS = ("timestamp_domain.system_time", "timestamp_domain.global_time")


def host_clock_domain(frames):
    """The one timestamp domain shared by every row of every stream in `frames` ({camera: rows}).

    system_time stamps a frame with the host's unix clock when it reached the PC, after exposure, readout and USB
    transfer. global_time maps the camera's own clock at capture onto the host's unix clock; librealsense uses it
    when Windows has the cameras' UVC metadata registered. Either compares with the controller report's host times;
    hardware_clock does not. A mix is refused: its streams are stamped at different points of a frame's life.
    """
    domains = {str(row[2]) for rows in frames.values() for row in rows}
    if len(domains) != 1 or not domains <= set(HOST_CLOCK_DOMAINS):
        raise ValueError(f"Camera timestamps must share one host-clock domain of {HOST_CLOCK_DOMAINS}; "
                         f"got {sorted(domains)}.")
    return domains.pop()


def frame_times(rows):
    return np.asarray([row[1] for row in rows], dtype=np.float64) / 1000


def nearest_indices(times, query):
    upper = np.searchsorted(times, query).clip(0, len(times) - 1)
    lower = (upper - 1).clip(0)
    return np.where(np.abs(query - times[lower]) < np.abs(query - times[upper]), lower, upper)


def frame_metrics(rows, seconds):
    if len(rows) < max(2, int(seconds * FPS * 0.95)):
        raise ValueError(f"Camera returned only {len(rows)} frames in {seconds:g} seconds.")
    counter = np.asarray([row[0] for row in rows])
    timestamps = frame_times(rows)
    if not np.all(np.diff(counter) == 1) or not np.all(np.diff(timestamps) > 0):
        raise ValueError("Missing, duplicate or unordered camera frames.")
    fps = (len(rows) - 1) / (timestamps[-1] - timestamps[0])
    if abs(fps - FPS) > 0.5 or np.max(np.diff(timestamps)) > 2 / FPS:
        raise ValueError(f"Camera cadence fell outside the 30 Hz capture budget: {fps:.2f} fps.")
    return {"frames": len(rows), "fps": float(fps), "clock_domains": sorted({row[2] for row in rows}),
            "max_host_gap_ms": float(1000 * np.max(np.diff([row[3] for row in rows])))}
