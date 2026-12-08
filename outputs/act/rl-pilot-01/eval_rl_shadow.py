"""Offline WB=3200 shadow-probe drift check for ACT+RL checkpoints vs r18pt-30k.

Reuses evaluate_mode() directly from outputs/act/cotrain-gate-01/eval_cotrain_shadow.py
on the untouched saved WB=3200 raw streams (Probes 1-3, zero hardware commands).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RL_DIR))
sys.path.insert(0, str(GATE1_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from analyze_shadow_audit import load_pass_frames_and_states
from eval_cotrain_shadow import CAMERAS_ORDER, P1_WB3200, FlexPolicy, evaluate_mode
from act_rl_policy import REPLAN, apply_residual_to_chunk, load_rl_actor


class RLFlexPolicy:
    """Adapter with the exact FlexPolicy.predict() interface for ACT+RL .pt checkpoints."""

    def __init__(self, rl_checkpoint: Path):
        self.extractor, self.actor, self.ckpt_meta = load_rl_actor(rl_checkpoint, device="cuda")
        self.state_dim = 8

    def predict(self, q_rad: np.ndarray, top_imgs, wrist_imgs, jaw_val: float, domain_flag=None, batch_size: int = 8):
        n = len(q_rad)
        states = np.column_stack([q_rad, np.full(n, jaw_val, dtype=np.float64)]).astype(np.float32)
        chunks, inf_ms = [], []
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                sl = slice(start, min(start + batch_size, n))
                t_blk = np.ascontiguousarray(np.stack(top_imgs[sl]))
                w_blk = np.ascontiguousarray(np.stack(wrist_imgs[sl]))
                batch = {
                    "observation.state": torch.as_tensor(states[sl], dtype=torch.float32),
                    f"observation.images.{CAMERAS_ORDER[0]}": torch.from_numpy(t_blk).permute(0, 3, 1, 2).float() / 255.0,
                    f"observation.images.{CAMERAS_ORDER[1]}": torch.from_numpy(w_blk).permute(0, 3, 1, 2).float() / 255.0,
                }
                t0 = time.perf_counter()
                a_bc, feat = self.extractor.forward_batch(batch)
                res16, _, _ = self.actor.act(feat, deterministic=True)
                out = apply_residual_to_chunk(a_bc, res16, REPLAN).cpu().numpy()
                dt_ms = 1000.0 * (time.perf_counter() - t0) / len(out)
                chunks.append(out)
                inf_ms.extend([dt_ms] * len(out))
        return np.concatenate(chunks, axis=0), float(np.mean(inf_ms))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
    )
    ap.add_argument("--rl-checkpoint", action="append", required=True, help="Format: name=path.pt")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    all_passes = [
        *P1_WB3200.values(),
        "p2_cube_present",
        "p2_cube_absent",
        "p3_cube_present_v3",
        "p3_cube_absent",
    ]
    pass_data = {p: load_pass_frames_and_states(SHADOW_DIR / p) for p in all_passes}
    blind_ann = json.loads((SHADOW_DIR / "blind_annotations.json").read_text(encoding="utf-8"))

    results = {"models": {}}

    # Baseline r18pt-30k
    print("\n=== Shadow Eval: r18pt-30k (base) ===", flush=True)
    base_pol = FlexPolicy(args.base_checkpoint, masked_jaw=True)
    base_res = evaluate_mode(base_pol, pass_data, blind_ann, domain_flag=None)
    results["models"]["r18pt-30k"] = {
        "checkpoint": str(args.base_checkpoint),
        "state_dim": 8,
        "masked_jaw": True,
        "modes": {"none": base_res},
    }
    print(
        f"  [base] P1 gain={base_res['probe1']['mean_directional_gain_t10']:+.4f} "
        f"({base_res['probe1']['sign_agreement']}) "
        f"frozen_null={base_res['image_swap_controls']['p1_frozen_image_max_l2_mm']:.4f}mm | "
        f"P2 pres={base_res['probe2']['p2_cube_present']['jaw_0.00']['pred_jaw_mean']:+.4f} "
        f"abs={base_res['probe2']['p2_cube_absent']['jaw_0.00']['pred_jaw_mean']:+.4f} "
        f"contrast={base_res['probe2']['contrasts']['visual_cube_effect_jaw0']:+.4f}",
        flush=True,
    )
    del base_pol
    torch.cuda.empty_cache()

    for raw in args.rl_checkpoint:
        name, ckpt_s = raw.split("=", 1)
        ckpt = Path(ckpt_s)
        print(f"\n=== Shadow Eval: {name} ===", flush=True)
        pol = RLFlexPolicy(ckpt)
        res = evaluate_mode(pol, pass_data, blind_ann, domain_flag=None)
        results["models"][name] = {
            "checkpoint": str(ckpt),
            "state_dim": 8,
            "masked_jaw": True,
            "modes": {"none": res},
        }
        print(
            f"  [{name}] P1 gain={res['probe1']['mean_directional_gain_t10']:+.4f} "
            f"({res['probe1']['sign_agreement']}) "
            f"frozen_null={res['image_swap_controls']['p1_frozen_image_max_l2_mm']:.4f}mm | "
            f"P2 pres={res['probe2']['p2_cube_present']['jaw_0.00']['pred_jaw_mean']:+.4f} "
            f"abs={res['probe2']['p2_cube_absent']['jaw_0.00']['pred_jaw_mean']:+.4f} "
            f"contrast={res['probe2']['contrasts']['visual_cube_effect_jaw0']:+.4f} | "
            f"P3 abs_max={res['probe3']['p3_cube_absent']['max_pred_jaw_chunk_mean']:+.4f}",
            flush=True,
        )
        del pol
        torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote RL shadow eval -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
