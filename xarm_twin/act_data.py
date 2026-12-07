"""Raw ACT episode storage and the shared simulation/bench data contract."""

import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

FPS = 30
JOINTS = tuple(f"joint{i}" for i in range(1, 8))
STATE_NAMES = (*JOINTS, "gripper")
CAMERAS = {"top_cam": "134322070512", "gripper_cam": "250122074608"}
IMAGE_SHAPE = (480, 640, 3)
TASK = "Pick up paper cube A and place it in bowl B."
PHASES = ("hover", "descend", "grasp", "lift", "carry", "lower", "release", "retreat")
UNLABELED = "unlabeled"
OPTICS_PATH = Path(__file__).resolve().parents[1] / "assets" / "calibration" / "act_camera_optics.json"
ACT_CAMERA_OPTICS = json.loads(OPTICS_PATH.read_text(encoding="utf-8"))
ACT_CAMERA_CALIBRATION = ACT_CAMERA_OPTICS["captured_at_utc"]
USB_TO_ACT_ROTATION_DEG = {key: ACT_CAMERA_OPTICS[key]["usb_to_act_rotation_deg"] for key in CAMERAS}
LAB_PROFILES = {
    key: tuple(ACT_CAMERA_OPTICS[key]["rgb_native"]["intrinsics"][name] for name in ("fx", "fy", "ppx", "ppy"))
    for key in CAMERAS
}


def validate_optics(optics):
    """Reject optics that are not the calibrated zero-distortion native RGB profiles ACT expects."""
    for key, serial in CAMERAS.items():
        profile = optics[key]["rgb_native"]
        if (optics[key]["serial"] != serial
                or (profile["height"], profile["width"], 3) != IMAGE_SHAPE
                or profile["fps"] != FPS or any(profile["intrinsics"]["coeffs"])):
            raise ValueError(f"Unsupported native RGB optics for {key}; ACT expects the calibrated zero-distortion profile.")


validate_optics(ACT_CAMERA_OPTICS)


def gripper_closure(position, open_position, closed_position):
    if not np.isfinite([open_position, closed_position]).all() or open_position == closed_position:
        raise ValueError("Distinct measured open and closed gripper positions are required.")
    return (np.asarray(position) - open_position) / (closed_position - open_position)


def continuous_radians(degrees):
    """Preserve the initial controller branch and remove discontinuities at the wrap point."""
    degrees = np.asarray(degrees, dtype=np.float64)
    angles = np.unwrap(np.deg2rad(degrees), axis=0)
    if not np.isfinite(angles).all() or np.any(np.abs(angles) > 2 * np.pi + 1e-5):
        raise ValueError("Joint samples cannot be represented on a continuous xArm branch.")
    return angles


IMAGE_FORMATS = ("npy", "png")


def image_path(root, camera, index, image_format="npy"):
    if image_format not in IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format {image_format!r}")
    return Path(root) / camera / f"{index:06d}.{image_format}"


def check_image(image):
    if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
        raise ValueError(f"Expected RGB8 {IMAGE_SHAPE}, got {image.shape} {image.dtype}")


def orient_usb_rgb(camera, image):
    """Convert a native USB frame to the ACT view with the gripper entering from above."""
    check_image(image)
    if USB_TO_ACT_ROTATION_DEG[camera] == 180:
        return np.ascontiguousarray(image[::-1, ::-1])
    return image


def act_camera_intrinsics(camera):
    """The native USB intrinsics in the coordinates of the oriented ACT image."""
    fx, fy, cx, cy = LAB_PROFILES[camera]
    height, width, _ = IMAGE_SHAPE
    if USB_TO_ACT_ROTATION_DEG[camera] == 180:
        return fx, fy, width - 1 - cx, height - 1 - cy
    return fx, fy, cx, cy


def settled_prefix_stop(released, lifted):
    """Exclusive raw-frame boundary after one second of the final uninterrupted release."""
    if released.ndim != 1 or released.shape != lifted.shape or released.dtype != bool or lifted.dtype != bool:
        raise ValueError("Settled-tail trimming requires a measured release and lift flag per frame.")
    outside = np.flatnonzero(~released)
    if not len(outside):
        raise ValueError("The recording must show the task before the cube was released.")
    start = int(outside[-1]) + 1
    stop = start + FPS + 1  # One second spans 30 intervals, including both endpoint samples.
    if stop > len(released) or not lifted[:start].any():
        raise ValueError("The recording must show a lift and a final one-second release.")
    return stop


class EpisodeWriter:
    """Write one raw episode without buffering its RGB frames in memory."""

    def __init__(self, destination, source, *, image_format="npy"):
        self.destination = Path(destination)
        if self.destination.exists():
            raise FileExistsError(self.destination)
        if source not in {"sim", "real"}:
            raise ValueError(f"Unknown episode source {source!r}")
        if image_format not in IMAGE_FORMATS:
            raise ValueError(f"Unsupported image format {image_format!r}")
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(mkdtemp(prefix=f".{self.destination.name}-", dir=self.destination.parent))
        self.source = source
        self.image_format = image_format
        self.samples = []
        for camera in CAMERAS:
            (self.root / camera).mkdir()

    def add(self, sample, images):
        if set(images) != set(CAMERAS):
            raise ValueError("Both camera frames are required at each sample.")
        for camera, image in images.items():
            check_image(image)
            dest = image_path(self.root, camera, len(self.samples), self.image_format)
            if self.image_format == "png":
                from PIL import Image
                Image.fromarray(image, mode="RGB").save(dest, format="PNG", compress_level=1)
            else:
                np.save(dest, image, allow_pickle=False)
        self.samples.append(sample)

    def finish(self, success, *, details=None):
        if not self.samples:
            raise ValueError("Cannot publish an empty episode.")
        arrays = {name: np.asarray([sample[name] for sample in self.samples]) for name in self.samples[0]}
        _check_samples(arrays, len(self.samples))
        np.savez(self.root / "samples.npz", **arrays)
        manifest = {
            "schema": 1, "source": self.source, "fps": FPS, "frames": len(self.samples),
            "success": bool(success), "image_format": self.image_format, "details": details or {},
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.root.rename(self.destination)
        return self.destination


def _check_samples(samples, count):
    time = samples["time"]
    state = samples["state"]
    phase = samples["phase"]
    if any(len(array) != count for array in samples.values()):
        raise ValueError("Raw sample arrays have different lengths.")
    if time.shape != (count,) or not np.isfinite(time).all() or not np.allclose(
        np.diff(time), 1 / FPS, atol=1e-6, rtol=0
    ):
        raise ValueError("Raw samples must be on a contiguous 30 Hz timeline.")
    if state.shape != (count, len(STATE_NAMES)) or not np.isfinite(state).all():
        raise ValueError("Expected finite eight-value states.")
    if np.any(np.abs(state[:, :7]) > 2 * np.pi + 1e-5) or np.any((state[:, 7] < 0) | (state[:, 7] > 1)):
        raise ValueError("Joint angles or gripper closure fall outside the data contract.")
    if np.any(np.abs(np.diff(state[:, :7], axis=0)) > np.pi):
        raise ValueError("Joint angles jump across a wrap boundary.")
    if phase.shape != (count,) or not np.isin(phase, (*PHASES, UNLABELED)).all():
        raise ValueError("Invalid task phase label.")


class RawEpisode:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["schema"] != 1 or self.manifest["fps"] != FPS:
            raise ValueError(f"Unsupported episode format: {self.root}")
        with np.load(self.root / "samples.npz", allow_pickle=False) as samples:
            self.samples = dict(samples)
        self.count = self.manifest["frames"]
        self.image_format = self.manifest.get("image_format", "npy")
        if self.image_format not in IMAGE_FORMATS:
            raise ValueError(f"Unsupported image format in manifest: {self.image_format!r}")
        _check_samples(self.samples, self.count)

    def images(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        frames = {}
        for camera in CAMERAS:
            path = image_path(self.root, camera, index, self.image_format)
            if self.image_format == "png":
                from PIL import Image
                with Image.open(path) as im:
                    frames[camera] = np.asarray(im, dtype=np.uint8)
            else:
                frames[camera] = np.load(path, allow_pickle=False)
        for frame in frames.values():
            check_image(frame)
        return frames

    def aligned(self, lead, *, stop=None):
        stop = self.count if stop is None else stop
        if lead not in (1, 2, 3) or not lead < stop <= self.count:
            raise ValueError("Choose a 1–3 tick label offset and a valid raw-frame boundary.")
        return self.samples["state"][:stop - lead], self.samples["state"][lead:stop]

    def audit(self, lead=1, *, stop=None):
        states, actions = self.aligned(lead, stop=stop)
        for index in range(self.count):
            self.images(index)
        checkpoints = []
        for phase in ("hover", "grasp", "release", "retreat"):
            indices = np.flatnonzero(self.samples["phase"][:len(states)] == phase)
            if len(indices):
                obs = int(indices[0])
                checkpoints.append({"phase": phase, "observation": obs, "target": obs + lead,
                                    "state": states[obs].tolist(), "action": actions[obs].tolist()})
        return {"source": self.manifest["source"], "success": self.manifest["success"],
                "raw_frames": self.count, "exportable_frames": len(states), "label_lead": lead,
                "export_stop_raw_frame": len(states) + lead, "trimmed_raw_frames": self.count - len(states) - lead,
                "checkpoints": checkpoints, "details": self.manifest["details"]}
