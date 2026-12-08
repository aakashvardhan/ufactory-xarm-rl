"""Zero-advantage (A = 0) negative control & wrapper parity verification for ACT + RL PPO.

Proves:
  1. Pre-update parity: FrozenACTExtractor + zero-init ResidualActor matches standalone
     ACTPolicy.predict_action_chunk on real WB=3200 frames (P1 center, P2 present, P2 absent)
     with max_abs_diff < 1e-5.
  2. Zero-advantage (A = 0) PPO update negative control: After a full PPO update step with
     advantages == 0 and KL anchor β·KL(π_θ || π_BC), actor parameters do not drift,
     KL == 0.0, and deterministic action parity remains < 1e-5.
  3. Positive sensitivity control (A = +1): Proves actor gradients flow cleanly while frozen
     ResNet-18 + ACT transformer weights change by exactly 0.0.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RL_DIR))
sys.path.insert(0, str(SHADOW_DIR))

from analyze_shadow_audit import load_pass_frames_and_states
from act_rl_policy import (
    PRIV_STATE_DIM,
    REPLAN,
    FrozenACTExtractor,
    PrivilegedCritic,
    ResidualActor,
    apply_residual_to_chunk,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=RL_DIR / "zero_adv_parity_control.json",
    )
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(42)

    # Load real WB=3200 frames for realistic parity testing
    samples = []
    for pname in ("p1_wb3200_center_01", "p2_cube_present", "p2_cube_absent"):
        _, ti, wi, qr, _, _ = load_pass_frames_and_states(SHADOW_DIR / pname)
        state8 = np.concatenate([qr[0], [0.0]]).astype(np.float32)
        samples.append((pname, state8, ti[0], wi[0]))

    # Reference ACTPolicy inference (exact policy_worker_gate.py path)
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

    # Build wrapper
    extractor = FrozenACTExtractor(ckpt, masked_jaw=True, device=device)
    actor = ResidualActor().to(device)
    critic = PrivilegedCritic(priv_dim=PRIV_STATE_DIM).to(device)

    # Snapshot frozen ACT weights checksum
    frozen_before = sum(float(p.detach().double().abs().sum().item()) for p in extractor.policy.parameters())

    # 1. Pre-update parity check
    feats_list, a_bc_list = [], []
    pre_diffs = {}
    with torch.no_grad():
        for pname, st8, top_u8, wrist_u8 in samples:
            a_bc, feat = extractor.forward_numpy(st8, top_u8, wrist_u8)
            res16, _, _ = actor.act(feat, deterministic=True)
            chunk = apply_residual_to_chunk(a_bc, res16, REPLAN)[0].cpu().numpy()
            max_diff = float(np.max(np.abs(chunk - ref_chunks[pname])))
            pre_diffs[pname] = max_diff
            feats_list.append(feat)
            a_bc_list.append(a_bc)

    feats = torch.cat(feats_list, dim=0)
    a_bcs = torch.cat(a_bc_list, dim=0)

    # 2. Zero-advantage (A = 0) PPO update negative control
    actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    actor_params_before = [p.detach().clone() for p in actor.parameters()]

    with torch.no_grad():
        res_sampled, old_logp, _ = actor.act(feats, deterministic=False)
    adv_zero = torch.zeros(len(samples), device=device)
    priv_dummy = torch.randn(len(samples), PRIV_STATE_DIM, device=device)
    returns_dummy = torch.randn(len(samples), device=device)
    kl_beta = 0.05

    for _ in range(4):
        new_logp, entropy, kl, _ = actor.evaluate(feats, res_sampled)
        ratio = torch.exp(new_logp - old_logp)
        surr1 = ratio * adv_zero
        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_zero
        policy_loss = -torch.min(surr1, surr2).mean()
        kl_loss = kl.mean()
        actor_loss = policy_loss + kl_beta * kl_loss

        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()

        v_pred = critic(priv_dummy)
        v_loss = 0.5 * (v_pred - returns_dummy).pow(2).mean()
        critic_opt.zero_grad()
        v_loss.backward()
        critic_opt.step()

    actor_drift_after_zero_adv = max(
        float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.parameters(), actor_params_before)
    )

    post_zero_adv_diffs = {}
    with torch.no_grad():
        kl_after_zero_adv = float(actor.kl_to_bc(feats).mean().item())
        for idx, (pname, _, _, _) in enumerate(samples):
            res16, _, _ = actor.act(feats[idx : idx + 1], deterministic=True)
            chunk = apply_residual_to_chunk(a_bcs[idx : idx + 1], res16, REPLAN)[0].cpu().numpy()
            post_zero_adv_diffs[pname] = float(np.max(np.abs(chunk - ref_chunks[pname])))

    # 3. Positive sensitivity control (A = +1)
    adv_pos = torch.ones(len(samples), device=device)
    new_logp, _, kl, _ = actor.evaluate(feats, res_sampled)
    ratio = torch.exp(new_logp - old_logp)
    pos_loss = -(ratio * adv_pos).mean() + kl_beta * kl.mean()
    actor_opt.zero_grad()
    pos_loss.backward()
    actor_opt.step()

    actor_drift_after_pos_adv = max(
        float((p.detach() - p0).abs().max().item()) for p, p0 in zip(actor.parameters(), actor_params_before)
    )
    frozen_after = sum(float(p.detach().double().abs().sum().item()) for p in extractor.policy.parameters())

    max_pre = max(pre_diffs.values())
    max_post_zero = max(post_zero_adv_diffs.values())
    passed = (
        max_pre < 1e-5
        and max_post_zero < 1e-5
        and actor_drift_after_zero_adv < 1e-7
        and kl_after_zero_adv < 1e-7
        and actor_drift_after_pos_adv > 1e-5
        and abs(frozen_after - frozen_before) == 0.0
    )

    report = {
        "base_checkpoint": ckpt,
        "pre_update_max_abs_diff": pre_diffs,
        "post_zero_adv_max_abs_diff": post_zero_adv_diffs,
        "max_pre_update_diff": max_pre,
        "max_post_zero_adv_diff": max_post_zero,
        "actor_param_drift_after_zero_adv": actor_drift_after_zero_adv,
        "kl_after_zero_adv": kl_after_zero_adv,
        "actor_param_drift_after_pos_adv": actor_drift_after_pos_adv,
        "frozen_act_weight_abs_diff": abs(frozen_after - frozen_before),
        "parity_lt_1e5_pass": bool(passed),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
