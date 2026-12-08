"""Tests for lossless compressed PNG episode storage and .npy backward compatibility."""
import numpy as np

from xarm_twin.act_data import CAMERAS, EpisodeWriter, IMAGE_SHAPE, RawEpisode


def _make_sample(t_idx: int) -> dict:
    return {
        "time": t_idx / 30.0,
        "state": np.zeros(8, dtype=np.float32),
        "phase": "hover",
    }


def test_png_episode_roundtrip_bit_exact(tmp_path):
    rng = np.random.default_rng(12345)
    frames = [
        {cam: rng.integers(0, 256, size=IMAGE_SHAPE, dtype=np.uint8) for cam in CAMERAS}
        for _ in range(3)
    ]
    png_dir = tmp_path / "ep-png"
    writer = EpisodeWriter(png_dir, "sim", image_format="png")
    for idx, imgs in enumerate(frames):
        writer.add(_make_sample(idx), imgs)
    writer.finish(True, details={"seed": 42, "action_kind": "ik"})

    ep = RawEpisode(png_dir)
    assert ep.image_format == "png"
    assert ep.manifest["image_format"] == "png"
    for idx, expected in enumerate(frames):
        loaded = ep.images(idx)
        for cam in CAMERAS:
            assert np.array_equal(loaded[cam], expected[cam])


def test_npy_episode_backward_compatible(tmp_path):
    rng = np.random.default_rng(6789)
    imgs = {cam: rng.integers(0, 256, size=IMAGE_SHAPE, dtype=np.uint8) for cam in CAMERAS}
    npy_dir = tmp_path / "ep-npy"
    writer = EpisodeWriter(npy_dir, "sim")
    writer.add(_make_sample(0), imgs)
    writer.add(_make_sample(1), imgs)
    writer.finish(True)

    ep = RawEpisode(npy_dir)
    assert ep.image_format == "npy"
    for cam in CAMERAS:
        assert np.array_equal(ep.images(0)[cam], imgs[cam])
