"""Summarize all 3 live read-only bench shadow passes (and cross-check Seeds 42, 43, 44 on settled live frame step 10)."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(JAW_EXP))

from evaluate import Policy
from xarm_twin.act_data import orient_usb_rgb

PASSES = ("shadow-pass1-centered-02", "shadow-pass2-offcenter", "shadow-pass3-nocube")
CKPTS = {
    42: ROOT / "outputs/act/qualification-heldout-02/fit/checkpoints/005000/pretrained_model",
    43: JAW_EXP / "fits/baseline-s43/checkpoints/005000/pretrained_model",
    44: JAW_EXP / "fits/baseline-s44/checkpoints/005000/pretrained_model",
}


def main():
    summary = {"live_passes_seed44": {}, "cross_seed_live_frame_step10": {}}
    frames_step10 = {}
    for p in PASSES:
        d = json.loads((OUT / p / "shadow_log.json").read_text(encoding="utf-8"))
        steady = [r for r in d["logs"] if r["step"] >= 9]
        jaws = [r["pred_jaw_chunk_mean"] for r in steady]
        dj2s = [r["pred_dJ2_10tick_deg"] for r in steady]
        infs = [r["inference_ms"] for r in steady]
        ages = [r["input_age_ms"] for r in steady]
        summary["live_passes_seed44"][p] = {
            "bytes_sent": d["controller_application_bytes_sent"],
            "n_steps": d["n_steps"],
            "steady_steps": "9..15",
            "steady_jaw_mean": round(float(np.mean(jaws)), 4),
            "steady_jaw_max": round(float(np.max(jaws)), 4),
            "steady_dJ2_deg": round(float(np.mean(dj2s)), 3),
            "steady_inference_ms": round(float(np.mean(infs)), 1),
            "steady_input_age_ms": round(float(np.mean(ages)), 1),
            "tcp_mm": steady[0]["tcp_mm"],
        }
        r10 = d["logs"][10]
        top = orient_usb_rgb("top_cam", np.load(OUT / p / "frames/0010_top_raw.npy"))
        wri = orient_usb_rgb("gripper_cam", np.load(OUT / p / "frames/0010_wrist_raw.npy"))
        st = np.asarray([*np.deg2rad(r10["joints_deg"]), 0.0], dtype=np.float32)
        frames_step10[p] = (st, top, wri)
        print(
            f"{p:26s} | bytes_sent={d['controller_application_bytes_sent']} | "
            f"steady jaw={np.mean(jaws):+.4f} (max {np.max(jaws):+.4f}) | "
            f"dJ2={np.mean(dj2s):+.2f}deg | inf={np.mean(infs):.1f}ms | age={np.mean(ages):.1f}ms"
        )

    for seed, ckpt in CKPTS.items():
        pol = Policy(ckpt, masked=False)
        summary["cross_seed_live_frame_step10"][str(seed)] = {}
        print(f"\n--- Cross-seed check on live settled frame (step 10), Seed {seed} ---")
        for p in PASSES:
            st, top, wri = frames_step10[p]
            out = pol.predict(st[None, :], [top[None, ...], wri[None, ...]])[0, :10]
            jm = float(out[:, 7].mean())
            dj2 = float(np.rad2deg(out[9, 1] - st[1]))
            summary["cross_seed_live_frame_step10"][str(seed)][p] = {
                "jaw_mean": round(jm, 4),
                "dJ2_deg": round(dj2, 3),
            }
            print(f"  {p:26s}: jaw={jm:+.4f} | dJ2={dj2:+.2f}deg")

    (OUT / "shadow_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nWrote", OUT / "shadow_summary.json")


if __name__ == "__main__":
    main()
