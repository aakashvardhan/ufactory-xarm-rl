"""Pre-RL controls for UnifiedResidualActor:
  1. A = 0 negative control (< 1e-5 parity, 0.0 frozen-ACT delta, 0.0 param drift, 0.0 KL).
  2. A = +1 positive sensitivity control (both arm_head & jaw_head update, 0.0 frozen-ACT delta).
  3. Saves init_actor_control.pt for deterministic repeatability null check in Isaac Lab.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from analyze_shadow_audit import load_pass_frames_and_states
from act_rl_unified import (
    PRIV_STATE_DIM,
    REPLAN,
    FrozenACTExtractor,
    PrivilegedCritic,
    UnifiedResidualActor,
    apply_residual_to_chunk,
    save_unified_checkpoint,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
    )
    ap.add_argument("--output", type=Path, default=UNIFIED_DIR / "pre_rl_parity_control.json")
    ap.add_argument("--save-init-ckpt", type=Path, default=UNIFIED_DIR / "init_actor_control.pt")
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(42)

    samples = []
    for pname in ("p1_wb3200_center_01", "p2_cube_present", "p2_cube_absent"):
        _, ti, wi, qr, _, _ = load_pass_frames_and_states(SHADOW_DIR / pname)
        state8 = np.concatenate([qr[0], [0.0]]).astype(np.float32)
        samples.append((pname, state8, ti[0], wi[0]))

    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt = str(args.base_checkpoint.resolve(strict=True))
    cfg = ACTPolicy.config_class.from_pretrained(ckpt)
    cfg.pretrained_backbone_weights = None
    ref_model = ACTPolicy.from_pretrained(ckpt, config=cfg).to(device).eval()
    ref_pre, ref_post = make_pre_post_processors(
        cfg, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": device}}
    )

    ref_chunks = {}
    with torch.inference_mode():
        for pname, st8, top_u8, wrist_u8 in samples:
            batch = {
                "observation.state": torch.as_tensor(st8[None, :], dtype=torch.float32),
                "observation.images.top_cam": torch.from_numpy(np.ascontiguousarray(top_u8[None])).permute(0, 3, 1, 2).float() / 255.0,
                "observation.images.gripper_cam": torch.from_numpy(np.ascontiguousarray(wrist_u8[None])).permute(0, 3, 1, 2).float() / 255.0,
            }
            pp = dict(ref_pre(batch))
            st = pp["observation.state"].clone()
            st[..., 7] = 0.0
            pp["observation.state"] = st
            ref_chunks[pname] = ref_post(ref_model.predict_action_chunk(pp))[0, :REPLAN].cpu().numpy()

    del ref_model
    torch.cuda.empty_cache()

    extractor = FrozenACTExtractor(ckpt, masked_jaw=True, device=device)
    actor = UnifiedResidualActor().to(device)
    critic = PrivilegedCritic(priv_dim=PRIV_STATE_DIM).to(device)
    save_unified_checkpoint(args.save_init_ckpt, actor, critic, ckpt, {"control": "init"})

    frozen_before = sum(float(p.detach().double().abs().sum().item()) for p in extractor.policy.parameters())

    feats_list, a_bc_list = [], []
    pre_diffs = {}
    with torch.no_grad():
        for pname, st8, top_u8, wrist_u8 in samples:
            a_bc, feat = extractor.forward_numpy(st8, top_u8, wrist_u8)
            res16, _, _ = actor.act(feat, deterministic=True)
            chunk = apply_residual_to_chunk(a_bc, res16, REPLAN)[0].cpu().numpy()
            pre_diffs[pname] = float(np.max(np.abs(chunk - ref_chunks[pname])))
            feats_list.append(feat)
            a_bc_list.append(a_bc)

    feats = torch.cat(feats_list, dim=0)
    a_bcs = torch.cat(a_bc_list, dim=0)

    arm_opt = torch.optim.Adam(actor.arm_parameters(), lr=3e-4)
    jaw_opt = torch.optim.Adam(actor.jaw_parameters(), lr=3e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    arm_before = [p.detach().clone() for p in actor.arm_parameters()]
    jaw_before = [p.detach().clone() for p in actor.jaw_parameters()]

    with torch.no_grad():
        res_sampled, old_lp_arm, old_lp_jaw, _ = actor.act_factorized(feats, deterministic=False)
    adv_zero = torch.zeros(len(samples), device=device)
    priv_dummy = torch.randn(len(samples), PRIV_STATE_DIM, device=device)
    returns_dummy = torch.randn(len(samples), device=device)

    for _ in range(4):
        lp_arm, lp_jaw, _, _, kl_arm, kl_jaw, _ = actor.evaluate_factorized(feats, res_sampled)
        r_arm = torch.exp(lp_arm - old_lp_arm)
        r_jaw = torch.exp(lp_jaw - old_lp_jaw)
        loss_arm = -torch.min(r_arm * adv_zero, torch.clamp(r_arm, 0.8, 1.2) * adv_zero).mean() + 0.05 * kl_arm.mean()
        loss_jaw = -torch.min(r_jaw * adv_zero, torch.clamp(r_jaw, 0.8, 1.2) * adv_zero).mean() + 0.05 * kl_jaw.mean()
        arm_opt.zero_grad(); jaw_opt.zero_grad()
        (loss_arm + loss_jaw).backward()
        arm_opt.step(); jaw_opt.step()
        v_loss = 0.5 * (critic(priv_dummy) - returns_dummy).pow(2).mean()
        critic_opt.zero_grad(); v_loss.backward(); critic_opt.step()

    arm_drift_zero = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.arm_parameters(), arm_before))
    jaw_drift_zero = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.jaw_parameters(), jaw_before))
    post_zero_diffs = {}
    with torch.no_grad():
        kl_zero = float(actor.kl_to_bc(feats).mean().item())
        for idx, (pname, _, _, _) in enumerate(samples):
            res16, _, _ = actor.act(feats[idx : idx + 1], deterministic=True)
            chunk = apply_residual_to_chunk(a_bcs[idx : idx + 1], res16, REPLAN)[0].cpu().numpy()
            post_zero_diffs[pname] = float(np.max(np.abs(chunk - ref_chunks[pname])))

    # Positive sensitivity control (A = +1)
    adv_pos = torch.ones(len(samples), device=device)
    lp_arm, lp_jaw, _, _, kl_arm, kl_jaw, _ = actor.evaluate_factorized(feats, res_sampled)
    loss_arm_pos = -(torch.exp(lp_arm - old_lp_arm) * adv_pos).mean() + 0.05 * kl_arm.mean()
    loss_jaw_pos = -(torch.exp(lp_jaw - old_lp_jaw) * adv_pos).mean() + 0.05 * kl_jaw.mean()
    arm_opt.zero_grad(); jaw_opt.zero_grad()
    (loss_arm_pos + loss_jaw_pos).backward()
    arm_opt.step(); jaw_opt.step()

    arm_drift_pos = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.arm_parameters(), arm_before))
    jaw_drift_pos = max(float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.jaw_parameters(), jaw_before))
    frozen_after = sum(float(p.detach().double().abs().sum().item()) for p in extractor.policy.parameters())

    max_pre = max(pre_diffs.values())
    max_post_zero = max(post_zero_diffs.values())
    passed = (
        max_pre < 1e-5
        and max_post_zero < 1e-5
        and arm_drift_zero < 1e-7
        and jaw_drift_zero < 1e-7
        and kl_zero < 1e-7
        and arm_drift_pos > 1e-5
        and jaw_drift_pos > 1e-5
        and abs(frozen_after - frozen_before) == 0.0
    )

    report = {
        "base_checkpoint": ckpt,
        "pre_update_max_abs_diff": pre_diffs,
        "post_zero_adv_max_abs_diff": post_zero_diffs,
        "max_pre_update_diff": max_pre,
        "max_post_zero_adv_diff": max_post_zero,
        "arm_param_drift_after_zero_adv": arm_drift_zero,
        "jaw_param_drift_after_zero_adv": jaw_drift_zero,
        "kl_after_zero_adv": kl_zero,
        "arm_param_drift_after_pos_adv": arm_drift_pos,
        "jaw_param_drift_after_pos_adv": jaw_drift_pos,
        "frozen_act_weight_abs_diff": abs(frozen_after - frozen_before),
        "all_parity_controls_pass": bool(passed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
