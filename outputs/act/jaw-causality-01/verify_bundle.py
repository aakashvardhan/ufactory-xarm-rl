"""Verify trial coverage, training receipts, and independent contact control offline."""
import hashlib

import numpy as np

from raw_audit import OUT, read_json
from sweep import ALL, ROLLOUT_ROOT, SEEDS, checkpoint, summarize


def main():
    checked = {}
    for variant in ALL:
        checked[variant] = {}
        for seed in SEEDS:
            key = f"{variant}-s{seed}"
            model = checkpoint(variant, seed)
            saved = read_json(model / "train_config.json")
            assert (saved["steps"], saved["batch_size"], saved["seed"]) == (5000, 8, seed), key
            score = read_json(OUT / f"{key}-recorded.json")
            gap = read_json(OUT / f"{key}-gap.json")
            assert set(score) == {"0", "9", "10"}, key
            assert set(gap["substitutions"]) == {"overhead_only", "wrist_only", "both"}, key
            rollout_dir = ROLLOUT_ROOT / key
            manifest = read_json(rollout_dir / "manifest.json")
            with (model / "model.safetensors").open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["sha256"], key
            assert manifest["max_steps"] == 3150 and manifest["physics_device"] == "cpu", key
            ids = set()
            trials = sorted(rollout_dir.glob("rollout-*.json"))
            successes = 0
            for path in trials:
                record = read_json(path)
                trace = np.load(path.with_suffix(".npy"), allow_pickle=False)
                assert trace.shape == (record["steps"], len(manifest["trace_columns"])), path
                assert np.isfinite(trace).all(), path
                ids.add(record["perturbation"])
                expected = search_delta(record["perturbation"])
                np.testing.assert_array_equal(record["delta_xyz_yaw_deg"], expected)
                successes += record["success"]
            assert set(range(7)) <= ids and len(ids) == len(trials), key
            checked[variant][seed] = successes, len(trials)
    control = read_json(OUT / "pilot-control-verified/result.json")
    assert control["success"] and not control["command_early"] and control["measured_early"]
    assert control["first_force_contact_tick"] - control["first_measured_close_tick"] == 15
    assert read_json(OUT / "preflight.json")["verified_action_is_next_state_intra_episode_rows"] == 22978
    summarize()
    for variant, seeds in checked.items():
        print(variant, [seeds[seed] for seed in SEEDS])
    print(f"Verified {sum(total for seeds in checked.values() for _, total in seeds.values())} complete trials.")


def search_delta(index):
    generator = np.random.default_rng(20261204)
    return generator.uniform(-1, 1, size=(index + 1, 6))[-1] * [.01, .01, 5, .01, .01, 5]


if __name__ == "__main__":
    main()
