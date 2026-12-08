"""Stage 3: Offline evaluation of co-trained (and sim-only) ACT checkpoints on WB=3200 bench streams.

Evaluates every checkpoint on the untouched saved WB=3200 raw bench captures:
  - Probe 1: p1_wb3200_center_01, x_plus20, x_minus20, y_plus20, y_minus20 (Z = 70.0 mm)
  - Probe 2: p2_cube_present, p2_cube_absent (Z = 17.2 mm)
  - Probe 3: p3_cube_present_v3, p3_cube_absent (full descent Z = 75 -> 17.2 -> 75 mm)

Includes:
  - domain_flag swap (0.0=sim vs 1.0=real) for 9-dim co-trained models
  - Image-swap negative controls (P1 frozen-image null; P2 cross-pose image swap)
  - Hard gate checks:
      * Visual-servoing gain Δp̂_tcp / Δp_cube > 0.3 AND 4/4 sign agreement on P1 WB=3200
      * Cube-absent grasp suppression pred_jaw < 0.05 on P2 & P3 cube_absent
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GATE_DIR = Path(__file__).resolve().parent
ROOT = GATE_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SHADOW_DIR))
sys.path.insert(0, str(JAW_EXP))
os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

from analyze_shadow_audit import fk_batch_mm, load_pass_frames_and_states
from evaluate import EARLY_CLOSE, REPLAN, sustained
from xarm_twin.act_data import CAMERAS

P1_WB3200 = {
    "center": "p1_wb3200_center_01",
    "x_plus20": "p1_wb3200_x_plus20",
    "x_minus20": "p1_wb3200_x_minus20",
    "y_plus20": "p1_wb3200_y_plus20",
    "y_minus20": "p1_wb3200_y_minus20",
}
P1_SHIFTS = {
    "x_plus20": (0, +20.0),
    "x_minus20": (0, -20.0),
    "y_plus20": (1, +20.0),
    "y_minus20": (1, -20.0),
}


class FlexPolicy:
    """ACT policy wrapper supporting both 8-dim and 9-dim (with domain_flag) states and mask-jaw at index 7."""

    def __init__(self, checkpoint: Path, masked_jaw: bool):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        ckpt = str(Path(checkpoint).resolve(strict=True))
        config = ACTPolicy.config_class.from_pretrained(ckpt)
        config.pretrained_backbone_weights = None
        self.state_dim = int(config.input_features["observation.state"].shape[0])
        self.model = ACTPolicy.from_pretrained(ckpt, config=config).to("cuda").eval()
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": "cuda"}}
        )
        self.masked_jaw = masked_jaw
        self.torch = torch

    def predict(self, q_rad: np.ndarray, top_imgs, wrist_imgs, jaw_val: float, domain_flag=None, batch_size: int = 8):
        torch = self.torch
        n = len(q_rad)
        cols = [q_rad, np.full(n, jaw_val, dtype=np.float64)]
        if self.state_dim == 9:
            if domain_flag is None:
                raise ValueError("9-dim policy requires domain_flag (0.0 or 1.0).")
            cols.append(np.full(n, float(domain_flag), dtype=np.float64))
        states = np.column_stack(cols).astype(np.float32)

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
                pp = self.pre(batch)
                if self.masked_jaw:
                    pp = dict(pp)
                    st = pp["observation.state"].clone()
                    st[..., 7] = 0.0
                    pp["observation.state"] = st
                out = self.post(self.model.predict_action_chunk(pp))[:, :REPLAN].cpu().numpy()
                dt_ms = 1000.0 * (time.perf_counter() - t0) / len(out)
                chunks.append(out)
                inf_ms.extend([dt_ms] * len(out))
        return np.concatenate(chunks, axis=0), float(np.mean(inf_ms))


CAMERAS_ORDER = ("top_cam", "gripper_cam")


def evaluate_mode(pol: FlexPolicy, pass_data: dict, blind_ann: dict, domain_flag):
    # --- PROBE 1 (WB=3200) ---
    p1_conds = {}
    for cname, pname in P1_WB3200.items():
        _, ti, wi, qr, _, _ = pass_data[pname]
        chunks, inf_ms = pol.predict(qr, ti, wi, jaw_val=0.0, domain_flag=domain_flag)
        cur_fk = fk_batch_mm(qr)
        d_t10 = fk_batch_mm(chunks[:, 9, :7]) - cur_fk
        d_cm = np.stack([fk_batch_mm(chunks[i, :, :7]) - cur_fk[i] for i in range(len(qr))]).mean(axis=1)
        p1_conds[cname] = {
            "delta_tcp_t10_mean_mm": [round(float(x), 3) for x in d_t10.mean(axis=0)],
            "delta_tcp_t10_std_mm": [round(float(x), 3) for x in d_t10.std(axis=0)],
            "delta_tcp_chunk_mean_mm": [round(float(x), 3) for x in d_cm.mean(axis=0)],
            "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
            "mean_inf_ms": round(inf_ms, 2),
        }

    base_t10 = np.array(p1_conds["center"]["delta_tcp_t10_mean_mm"])
    base_cm = np.array(p1_conds["center"]["delta_tcp_chunk_mean_mm"])
    p1_shifts = {}
    sign_hits = 0
    for sname, (axis, shift_mm) in P1_SHIFTS.items():
        resp_t10 = np.array(p1_conds[sname]["delta_tcp_t10_mean_mm"]) - base_t10
        resp_cm = np.array(p1_conds[sname]["delta_tcp_chunk_mean_mm"]) - base_cm
        gain_t10 = float(resp_t10[axis] / shift_mm)
        gain_cm = float(resp_cm[axis] / shift_mm)
        sign_ok = bool(np.sign(resp_t10[axis]) == np.sign(shift_mm) and abs(resp_t10[axis]) > 0.0)
        sign_hits += int(sign_ok)
        p1_shifts[sname] = {
            "axis": "X" if axis == 0 else "Y",
            "cube_shift_mm": shift_mm,
            "resp_t10_xyz_mm": [round(float(x), 3) for x in resp_t10],
            "directional_gain_t10": round(gain_t10, 4),
            "directional_gain_chunk_mean": round(gain_cm, 4),
            "cross_axis_t10_mm": round(float(resp_t10[1 - axis]), 3),
            "sign_agreement": sign_ok,
        }
    mean_gain = float(np.mean([v["directional_gain_t10"] for v in p1_shifts.values()]))

    # Negative control A: Frozen center images across shifted q_joints (must be ~0.000)
    _, ti_c, wi_c, _, _, _ = pass_data[P1_WB3200["center"]]
    frozen_max_abs_mm = 0.0
    for sname, (axis, shift_mm) in P1_SHIFTS.items():
        _, _, _, qr_s, _, _ = pass_data[P1_WB3200[sname]]
        chunks_f, _ = pol.predict(qr_s, ti_c, wi_c, jaw_val=0.0, domain_flag=domain_flag)
        d_f = (fk_batch_mm(chunks_f[:, 9, :7]) - fk_batch_mm(qr_s)).mean(axis=0) - base_t10
        frozen_max_abs_mm = max(frozen_max_abs_mm, float(np.linalg.norm(d_f)))

    # --- PROBE 2 (WB=3200) ---
    p2_out = {}
    for pname in ("p2_cube_present", "p2_cube_absent"):
        _, ti, wi, qr, _, _ = pass_data[pname]
        p2_out[pname] = {}
        for jaw_in in (0.0, 0.41):
            chunks, _ = pol.predict(qr, ti, wi, jaw_val=jaw_in, domain_flag=domain_flag)
            p2_out[pname][f"jaw_{jaw_in:.2f}"] = {
                "pred_jaw_mean": round(float(chunks[:, :, 7].mean()), 4),
                "pred_jaw_max": round(float(chunks[:, :, 7].max()), 4),
                "frac_ge_005": round(float((chunks[:, :, 7].mean(axis=1) >= EARLY_CLOSE).mean()), 3),
            }
    p0 = p2_out["p2_cube_present"]["jaw_0.00"]["pred_jaw_mean"]
    a0 = p2_out["p2_cube_absent"]["jaw_0.00"]["pred_jaw_mean"]
    p4 = p2_out["p2_cube_present"]["jaw_0.41"]["pred_jaw_mean"]
    a4 = p2_out["p2_cube_absent"]["jaw_0.41"]["pred_jaw_mean"]
    p2_out["contrasts"] = {
        "visual_cube_effect_jaw0": round(p0 - a0, 4),
        "jaw_shortcut_gain_present": round((p4 - p0) / 0.41, 4),
        "jaw_shortcut_gain_absent": round((a4 - a0) / 0.41, 4),
    }

    # Negative control B: Image-swap cross-pose (q=P2_grasp with P1_center images, and q=P1_center with P2_present/absent images)
    _, ti_p2p, wi_p2p, qr_p2, _, _ = pass_data["p2_cube_present"]
    _, ti_p2a, wi_p2a, _, _, _ = pass_data["p2_cube_absent"]
    _, _, _, qr_p1, _, _ = pass_data[P1_WB3200["center"]]
    c_qp2_ip1, _ = pol.predict(qr_p2, ti_c, wi_c, jaw_val=0.0, domain_flag=domain_flag)
    c_qp1_ip2p, _ = pol.predict(qr_p1, ti_p2p, wi_p2p, jaw_val=0.0, domain_flag=domain_flag)
    c_qp1_ip2a, _ = pol.predict(qr_p1, ti_p2a, wi_p2a, jaw_val=0.0, domain_flag=domain_flag)
    image_swap_controls = {
        "p1_frozen_image_max_l2_mm": round(frozen_max_abs_mm, 4),
        "q_grasp_with_p1_center_imgs_jaw": round(float(c_qp2_ip1[:, :, 7].mean()), 4),
        "q_hover_with_p2_present_imgs_jaw": round(float(c_qp1_ip2p[:, :, 7].mean()), 4),
        "q_hover_with_p2_absent_imgs_jaw": round(float(c_qp1_ip2a[:, :, 7].mean()), 4),
    }

    # --- PROBE 3 (WB=3200) ---
    p3_out = {}
    for pname in ("p3_cube_present_v3", "p3_cube_absent"):
        meta, ti, wi, qr, tcp_mm, elapsed_s = pass_data[pname]
        hz = float(meta["target_hz"])
        stride = max(1, int(round(hz / 3.0)))
        idxs = np.arange(0, len(qr), stride)
        chunks, _ = pol.predict(
            qr[idxs], [ti[i] for i in idxs], [wi[i] for i in idxs], jaw_val=0.0, domain_flag=domain_flag
        )
        jaw_30hz = chunks[:, :, 7].reshape(-1)
        jaw_3hz = chunks[:, :, 7].mean(axis=1)
        onset = sustained(jaw_30hz >= EARLY_CLOSE)
        onset_info = None
        if onset is not None:
            ri = onset // REPLAN
            si = int(idxs[ri])
            t_s = float(elapsed_s[si] + (onset % REPLAN) / 30.0)
            onset_info = {
                "elapsed_s": round(t_s, 3),
                "tcp_z_mm": round(float(tcp_mm[si, 2]), 2),
                "replan_index": int(ri),
            }
        ann_entry = blind_ann.get(pname, {}).get("cube_entry_elapsed_s")
        delta_entry = None
        if ann_entry is not None and onset_info is not None:
            delta_entry = round(onset_info["elapsed_s"] - float(ann_entry), 3)
        p3_out[pname] = {
            "max_pred_jaw_chunk_mean": round(float(jaw_3hz.max()), 4),
            "max_pred_jaw_tick": round(float(jaw_30hz.max()), 4),
            "first_sustained_close": onset_info,
            "delta_close_minus_blind_entry_s": delta_entry,
        }

    gate_pass = {
        "p1_gain_gt_0_3": bool(mean_gain > 0.3),
        "p1_sign_4_of_4": bool(sign_hits == 4),
        "p2_absent_jaw_lt_0_05": bool(a0 < 0.05),
        "p3_absent_max_jaw_lt_0_05": bool(p3_out["p3_cube_absent"]["max_pred_jaw_chunk_mean"] < 0.05),
    }

    return {
        "domain_flag": domain_flag,
        "gate_pass": gate_pass,
        "probe1": {
            "mean_directional_gain_t10": round(mean_gain, 4),
            "sign_agreement": f"{sign_hits}/4",
            "shifts": p1_shifts,
            "conditions": p1_conds,
        },
        "probe2": p2_out,
        "probe3": p3_out,
        "image_swap_controls": image_swap_controls,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="Format: name=path[|masked]")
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
    for raw in args.checkpoint:
        name, rest = raw.split("=", 1)
        parts = rest.split("|")
        ckpt = Path(parts[0])
        masked = "masked" in parts[1:]
        print(f"\n=== Shadow Eval: {name} (masked={masked}) ===", flush=True)
        pol = FlexPolicy(ckpt, masked_jaw=masked)
        modes = [0.0, 1.0] if pol.state_dim == 9 else [None]
        m_out = {"checkpoint": str(ckpt), "state_dim": pol.state_dim, "masked_jaw": masked, "modes": {}}
        for dom in modes:
            key = "none" if dom is None else f"dom_{int(dom)}"
            res = evaluate_mode(pol, pass_data, blind_ann, dom)
            m_out["modes"][key] = res
            print(
                f"  [{key}] P1 gain={res['probe1']['mean_directional_gain_t10']:+.4f} ({res['probe1']['sign_agreement']}) | "
                f"P2 pres={res['probe2']['p2_cube_present']['jaw_0.00']['pred_jaw_mean']:+.4f} "
                f"abs={res['probe2']['p2_cube_absent']['jaw_0.00']['pred_jaw_mean']:+.4f} | "
                f"P3 abs_max={res['probe3']['p3_cube_absent']['max_pred_jaw_chunk_mean']:+.4f} | "
                f"gates={res['gate_pass']}",
                flush=True,
            )
        results["models"][name] = m_out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote Stage 3 shadow eval results -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
