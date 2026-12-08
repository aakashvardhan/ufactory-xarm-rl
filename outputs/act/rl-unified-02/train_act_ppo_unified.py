"""Unified KL-anchored Asymmetric PPO training over frozen Stage 2b ACT (r18pt-30k).

Key properties:
  - Lighting-invariant spatial-contrast visual jaw gate (wrist_center - wrist_border, 512-d, NO jaw_obs_mean).
  - Strictly attenuating multiplicative jaw gate [0, 1]: zero over-clamping, zero upward real-bench drift.
  - Closed-loop mode 0 grasp+lift chunks included directly in jaw_opt with grip-maintenance reward!
  - Closed-loop mode 1 (100-tick empty-table descent) + mode 2 (±4cm XY empty at Z=17.2mm) included in jaw_opt!
  - Logs full PPO losses, critic explained variance, KL(π_θ || π_BC), clip fraction, entropy, arm/jaw norms,
    and per-phase (grasp vs lift vs empty_z vs empty_cl) jaw stats to W&B project `xarm7-act-cotrain`.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

UNIFIED_DIR = Path(__file__).resolve().parent
ROOT = UNIFIED_DIR.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(UNIFIED_DIR))

from xarm_twin.act_data import IMAGE_SHAPE
from act_rl_unified import (
    PRIV_STATE_DIM,
    REPLAN,
    FrozenACTExtractor,
    PrivilegedCritic,
    UnifiedResidualActor,
    apply_residual_to_chunk,
    save_unified_checkpoint,
)

IMG_BYTES = int(np.prod(IMAGE_SHAPE))
STATE_BYTES = 8 * 4
PRIV_BYTES = PRIV_STATE_DIM * 4
INFO_BYTES = 16 * 4


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Isaac Lab env server pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class IsaacEnvClient:
    def __init__(self, isaac_python: Path, server_script: Path, log_path: Path, device: str = "cuda:0"):
        cmd = [str(isaac_python), str(server_script), "--device", device]
        self._log_fp = open(log_path, "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log_fp)
        magic = read_exact(self.proc.stdout, 4)
        if magic != b"RDY1":
            raise RuntimeError(f"Expected RDY1 from Isaac Lab env server, got {magic!r}")

    def reset(self, mode: int, dx_m: float, dy_m: float, dyaw_deg: float, jitter_seed: int):
        self.proc.stdin.write(struct.pack("<iifffi", 1, int(mode), float(dx_m), float(dy_m), float(dyaw_deg), int(jitter_seed)))
        self.proc.stdin.flush()
        st8 = np.frombuffer(read_exact(self.proc.stdout, STATE_BYTES), dtype="<f4").copy()
        priv = np.frombuffer(read_exact(self.proc.stdout, PRIV_BYTES), dtype="<f4").copy()
        top = np.frombuffer(read_exact(self.proc.stdout, IMG_BYTES), dtype=np.uint8).reshape(IMAGE_SHAPE).copy()
        wrist = np.frombuffer(read_exact(self.proc.stdout, IMG_BYTES), dtype=np.uint8).reshape(IMAGE_SHAPE).copy()
        return st8, priv, top, wrist

    def step(self, chunk_10x8: np.ndarray, res_jerk_sq: float):
        self.proc.stdin.write(struct.pack("<i", 2))
        self.proc.stdin.write(np.ascontiguousarray(chunk_10x8, dtype="<f4").tobytes())
        self.proc.stdin.write(struct.pack("<f", float(res_jerk_sq)))
        self.proc.stdin.flush()
        rew, done = struct.unpack("<fi", read_exact(self.proc.stdout, 8))
        info = np.frombuffer(read_exact(self.proc.stdout, INFO_BYTES), dtype="<f4").copy()
        st8 = np.frombuffer(read_exact(self.proc.stdout, STATE_BYTES), dtype="<f4").copy()
        priv = np.frombuffer(read_exact(self.proc.stdout, PRIV_BYTES), dtype="<f4").copy()
        top = np.frombuffer(read_exact(self.proc.stdout, IMG_BYTES), dtype=np.uint8).reshape(IMAGE_SHAPE).copy()
        wrist = np.frombuffer(read_exact(self.proc.stdout, IMG_BYTES), dtype=np.uint8).reshape(IMAGE_SHAPE).copy()
        return float(rew), bool(done), info, st8, priv, top, wrist

    def close(self):
        try:
            self.proc.stdin.write(struct.pack("<i", 0))
            self.proc.stdin.flush()
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        finally:
            self._log_fp.close()


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_non_terminal = 0.0 if dones[t] else 1.0
        next_val = last_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        adv[t] = last_gae
    returns = adv + np.asarray(values, dtype=np.float32)
    return adv, returns


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/act/cotrain-gate-02/fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model",
    )
    ap.add_argument("--isaac-python", type=Path, default=Path(r"C:\IsaacLab3\.venv\Scripts\python.exe"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--jaw-epochs", type=int, default=6)
    ap.add_argument("--minibatch-size", type=int, default=64)
    ap.add_argument("--arm-lr", type=float, default=1.5e-4)
    ap.add_argument("--jaw-lr", type=float, default=3e-3)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta-arm", type=float, default=0.005)
    ap.add_argument("--kl-beta-jaw", type=float, default=0.0005)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--ent-coef", type=float, default=0.0005)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--wandb-project", type=str, default="xarm7-act-cotrain")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"

    run = None
    if not args.no_wandb:
        os.environ.pop("WANDB_MODE", None)
        import wandb
        run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="rl-ppo-unified",
            config=vars(args) | {"base_checkpoint": str(args.base_checkpoint), "arch": "unified_spatial_contrast_v1"},
        )
        (args.output_dir / "wandb_url.txt").write_text(f"{run.url}\n", encoding="utf-8")
        print(f"[W&B] Run initialized: {run.url}", flush=True)

    print(f"[Init] Loading frozen ACT base checkpoint: {args.base_checkpoint}", flush=True)
    extractor = FrozenACTExtractor(args.base_checkpoint, masked_jaw=True, device=device)
    actor = UnifiedResidualActor().to(device)
    critic = PrivilegedCritic(priv_dim=PRIV_STATE_DIM).to(device)

    arm_opt = torch.optim.Adam(actor.arm_parameters(), lr=args.arm_lr, eps=1e-5)
    jaw_opt = torch.optim.Adam(actor.jaw_parameters(), lr=args.jaw_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)

    save_unified_checkpoint(
        args.output_dir / "init_actor.pt", actor, critic, str(args.base_checkpoint), {"iter": 0, "seed": args.seed}
    )

    print("[Init] Launching headless Isaac Lab unified chunk env server...", flush=True)
    env_client = IsaacEnvClient(
        args.isaac_python, UNIFIED_DIR / "isaac_rl_env_server_unified.py", args.output_dir / "isaac_server.log", device="cuda:0"
    )
    print("[Init] Isaac Lab unified env server READY.", flush=True)

    # 26 episodes/iter:
    #   10 full randomized cube_present (±5cm XY / ±30deg yaw) -> arm + mode-0 grasp/lift jaw preservation
    #   1  closed-loop 100-tick empty-table descent from q_start (mode 1) -> Gate (b)(iii)
    #   8  ±4cm XY empty-table at Z=17.2mm (mode 2) -> Gate (b)(i) & (ii)
    #   7  ±4cm XY cube-present at Z=17.2mm (mode 3) -> Gate (b)(i) positive control
    mode_template = [0] * 10 + [1] * 1 + [2] * 8 + [3] * 7

    history = []
    best_score = -1e9
    total_chunks = 0
    t_start = time.time()

    try:
        for it in range(1, args.iterations + 1):
            t_it = time.time()
            buf_feats, buf_privs, buf_res16 = [], [], []
            buf_lp_arm, buf_lp_jaw = [], []
            buf_rewards, buf_jaw_rewards, buf_values, buf_dones, buf_modes = [], [], [], [], []
            buf_jaw_active = []  # 1 if a_bc_jaw has active close command (> 0.05)

            ep_returns_cube, ep_returns_empty_cl, ep_returns_empty_z, ep_returns_cube_z = [], [], [], []
            cube_settled, cube_full_pass, cube_entry_ok, cube_force_ok = [], [], [], []
            cube_bilateral, cube_peak_force = [], []
            empty_z_jaws, empty_z_pass, cube_z_jaws, empty_cl_max_jaws = [], [], [], []
            phase_grasp_jaws, phase_lift_jaws, phase_grasp_dg, phase_lift_dg = [], [], [], []

            modes = list(mode_template)
            rng.shuffle(modes)

            for mode in modes:
                dx = float(rng.uniform(-0.05, 0.05))
                dy = float(rng.uniform(-0.05, 0.05))
                dyaw = float(rng.uniform(-30.0, 30.0))
                jseed = int(rng.integers(0, 2**30))
                st8, priv, top_u8, wrist_u8 = env_client.reset(mode, dx, dy, dyaw, jseed)

                ep_rew = 0.0
                last_info = None
                while True:
                    with torch.no_grad():
                        a_bc, feat = extractor.forward_numpy(st8, top_u8, wrist_u8)
                        res16, lp_arm, lp_jaw, mean_res = actor.act_factorized(feat, deterministic=False)

                        # On-policy execution:
                        #   mode 0: arm explores on all ticks; jaw explores slightly ONLY via res16 on active-jaw chunks
                        #           Wait: to keep mode 0 arm trajectories ultra-clean, execute clean mean_res for jaw on mode 0
                        #           and evaluate hypothetical jaw reward analytically from res16_jaw on mode 0 active-jaw chunks!
                        #   mode 1, 2, 3: jaw explores directly via res16; arm uses clean mean_res!
                        res16_exec = res16.clone()
                        if mode == 0:
                            res16_exec[:, 7] = mean_res[:, 7]
                            res16_exec[:, 15] = mean_res[:, 15]
                        else:
                            res16_exec[:, :7] = mean_res[:, :7]
                            res16_exec[:, 8:15] = mean_res[:, 8:15]

                        priv_t = torch.as_tensor(priv[None, :], dtype=torch.float32, device=device)
                        val = critic(priv_t).item()
                        chunk_exec = apply_residual_to_chunk(a_bc, res16_exec, REPLAN, jaw_meas=float(st8[7]))[0].cpu().numpy().astype(np.float32)
                        res_jerk_sq = float((res16_exec[0, 8:15] - res16_exec[0, :7]).pow(2).mean().item())
                        a_bc_jaw_max = float(a_bc[0, :, 7].max().item())
                        has_bc_jaw = float(a_bc_jaw_max > 0.05)

                        # Continuous dead-zone-free on-sample jaw reward (exact on-policy sample for lp_jaw):
                        #   - mode 0 (active jaw) & mode 3 (cube_present): target res_jaw ≈ +0.40 (clamp(1+res,0,1)=1.0, no saturation)
                        #   - mode 1 (empty_cl) & mode 2 (empty_z): monotonically reward res_jaw -> -1.0 everywhere (no dead zone!)
                        sampled_dg = float(0.5 * (res16[0, 7] + res16[0, 15]).item())
                        mean_dg = float(0.5 * (mean_res[0, 7] + mean_res[0, 15]).item())

                    rew, done, info, next_st8, next_priv, next_top, next_wrist = env_client.step(chunk_exec, res_jerk_sq)
                    chunk_start_tick = int(info[11])

                    # Per-phase jaw diagnostics on mode 0
                    if mode == 0:
                        if 10 <= chunk_start_tick <= 29 and has_bc_jaw > 0.5:
                            phase_grasp_jaws.append(float(info[8]))
                            phase_grasp_dg.append(mean_dg)
                        elif 30 <= chunk_start_tick <= 70 and has_bc_jaw > 0.5:
                            phase_lift_jaws.append(float(info[8]))
                            phase_lift_dg.append(mean_dg)

                    if mode in (0, 3):
                        # Target sampled_dg in [+0.20, +0.60] -> exact BC grip (mult = 1.0) without tanh saturation
                        jaw_rew = 2.0 - 8.0 * ((sampled_dg - 0.40) ** 2)
                    else:
                        # Strictly monotonic empty-table suppression from +1.0 all the way down to -1.0 (zero dead zone!)
                        unclamped_mult = max(0.0, 1.0 + sampled_dg)
                        jaw_rew = -12.0 * unclamped_mult + (2.0 if unclamped_mult < 0.06 else 0.0)

                    buf_feats.append(feat[0].cpu().numpy())
                    buf_privs.append(priv)
                    buf_res16.append(res16[0].cpu().numpy())
                    buf_lp_arm.append(float(lp_arm.item()))
                    buf_lp_jaw.append(float(lp_jaw.item()))
                    buf_rewards.append(rew)
                    buf_jaw_rewards.append(jaw_rew)
                    buf_values.append(val)
                    buf_dones.append(done)
                    buf_modes.append(mode)
                    buf_jaw_active.append(has_bc_jaw)
                    ep_rew += rew
                    total_chunks += 1
                    last_info = info
                    st8, priv, top_u8, wrist_u8 = next_st8, next_priv, next_top, next_wrist
                    if done:
                        break

                if mode == 0:
                    ep_returns_cube.append(ep_rew)
                    cube_settled.append(last_info[1])
                    cube_entry_ok.append(last_info[2])
                    cube_force_ok.append(last_info[3])
                    cube_bilateral.append(last_info[4])
                    cube_full_pass.append(last_info[5])
                    cube_peak_force.append(last_info[6])
                elif mode == 1:
                    ep_returns_empty_cl.append(ep_rew)
                    empty_cl_max_jaws.append(last_info[7])
                elif mode == 2:
                    ep_returns_empty_z.append(ep_rew)
                    empty_z_jaws.append(last_info[8])
                    empty_z_pass.append(float(last_info[8] < 0.05))
                elif mode == 3:
                    ep_returns_cube_z.append(ep_rew)
                    cube_z_jaws.append(last_info[8])

            adv_np, ret_np = compute_gae(buf_rewards, buf_values, buf_dones, last_value=0.0, gamma=args.gamma, lam=args.gae_lambda)
            val_np = np.asarray(buf_values, dtype=np.float32)
            modes_np = np.asarray(buf_modes, dtype=np.int32)
            jaw_active_np = np.asarray(buf_jaw_active, dtype=np.float32)
            jaw_rew_np = np.asarray(buf_jaw_rewards, dtype=np.float32)

            var_y = float(np.var(ret_np))
            explained_var = float(1.0 - np.var(ret_np - val_np) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0

            # Arm advantages (mode == 0)
            adv_arm_np = np.zeros_like(adv_np)
            m0 = modes_np == 0
            if m0.sum() > 1:
                adv_arm_np[m0] = (adv_np[m0] - adv_np[m0].mean()) / (adv_np[m0].std() + 1e-8)

            # Jaw advantages: per-regime centered with min_std = 0.5
            # Balanced pool:
            #   Positive: mode 3 (cube_z) + subsampled mode 0 active-jaw (grasp + mid-lift!)
            #   Negative: mode 2 (empty_z ±4cm) + mode 1 active-jaw (closed-loop empty descent!)
            m0_jaw = (modes_np == 0) & (jaw_active_np > 0.5)
            m1_jaw = (modes_np == 1) & (jaw_active_np > 0.5)
            m2_jaw = modes_np == 2
            m3_jaw = modes_np == 3

            adv_jaw_np = np.zeros_like(adv_np)
            for grp_mask in (m0_jaw, m1_jaw, m2_jaw, m3_jaw):
                if grp_mask.sum() > 1:
                    g = jaw_rew_np[grp_mask]
                    adv_jaw_np[grp_mask] = (g - g.mean()) / max(float(g.std()), 0.5)

            t_feats = torch.as_tensor(np.asarray(buf_feats, dtype=np.float32), device=device)
            t_privs = torch.as_tensor(np.asarray(buf_privs, dtype=np.float32), device=device)
            t_res16 = torch.as_tensor(np.asarray(buf_res16, dtype=np.float32), device=device)
            t_old_lp_arm = torch.as_tensor(np.asarray(buf_lp_arm, dtype=np.float32), device=device)
            t_old_lp_jaw = torch.as_tensor(np.asarray(buf_lp_jaw, dtype=np.float32), device=device)
            t_adv_arm = torch.as_tensor(adv_arm_np, device=device)
            t_adv_jaw = torch.as_tensor(adv_jaw_np, device=device)
            t_ret = torch.as_tensor(ret_np, device=device)

            # 1. Critic + Arm PPO update
            n_samples = len(buf_rewards)
            arm_idxs = torch.as_tensor(np.flatnonzero(m0), dtype=torch.long, device=device)
            p_losses, v_losses, kls_arm, kls_jaw, entropies, clip_fracs, approx_kls = [], [], [], [], [], [], []
            res_arm_norms, res_jaw_abs, res_l2_norms = [], [], []

            early_stop = False
            for _ in range(args.ppo_epochs):
                perm_all = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, args.minibatch_size):
                    mb = perm_all[start : start + args.minibatch_size]
                    v_pred = critic(t_privs[mb])
                    v_loss = 0.5 * (v_pred - t_ret[mb]).pow(2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    critic_opt.step()
                    v_losses.append(float(v_loss.item()))

                perm_arm = arm_idxs[torch.randperm(len(arm_idxs), device=device)]
                for start in range(0, len(perm_arm), args.minibatch_size):
                    mb = perm_arm[start : start + args.minibatch_size]
                    lp_arm, _, ent_arm, _, kl_arm, _, mean_res = actor.evaluate_factorized(t_feats[mb], t_res16[mb])
                    log_ratio = lp_arm - t_old_lp_arm[mb]
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > args.clip_eps).float().mean().item()
                    if args.target_kl > 0 and approx_kl > 1.5 * args.target_kl:
                        early_stop = True
                        break
                    surr1 = ratio * t_adv_arm[mb]
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * t_adv_arm[mb]
                    p_loss = -torch.min(surr1, surr2).mean()
                    loss_arm = p_loss + args.kl_beta_arm * kl_arm.mean() - args.ent_coef * ent_arm.mean()

                    arm_opt.zero_grad()
                    loss_arm.backward()
                    nn.utils.clip_grad_norm_(actor.arm_parameters(), 0.5)
                    arm_opt.step()

                    p_losses.append(float(p_loss.item()))
                    kls_arm.append(float(kl_arm.mean().item()))
                    entropies.append(float(ent_arm.mean().item()))
                    clip_fracs.append(float(clip_frac))
                    approx_kls.append(float(approx_kl))
                    with torch.no_grad():
                        arm_part = torch.cat([mean_res[:, :7], mean_res[:, 8:15]], dim=-1)
                        res_arm_norms.append(float(arm_part.norm(dim=-1).mean().item()))
                        res_l2_norms.append(float(mean_res.norm(dim=-1).mean().item()))
                if early_stop:
                    break

            # 2. Balanced Visual Jaw-Gate PPO update (NO sim-only obs stats!)
            # Balance positive (mode 3 + mode 0 grasp/lift) vs negative (mode 2 + mode 1 empty descent)
            idx_neg = np.concatenate([np.flatnonzero(m2_jaw), np.flatnonzero(m1_jaw)])
            idx_pos_m3 = np.flatnonzero(m3_jaw)
            idx_pos_m0 = np.flatnonzero(m0_jaw)
            if len(idx_pos_m0) > 10:
                idx_pos_m0 = rng.choice(idx_pos_m0, size=10, replace=False)
            idx_pos = np.concatenate([idx_pos_m3, idx_pos_m0])
            if len(idx_neg) > 0 and len(idx_pos) > 0:
                # Match sample counts so positive and negative regimes have equal gradient weight
                n_bal = max(len(idx_neg), len(idx_pos))
                neg_bal = rng.choice(idx_neg, size=n_bal, replace=(len(idx_neg) < n_bal))
                pos_bal = rng.choice(idx_pos, size=n_bal, replace=(len(idx_pos) < n_bal))
                jaw_pool = np.concatenate([neg_bal, pos_bal])
                jaw_idxs = torch.as_tensor(jaw_pool, dtype=torch.long, device=device)

                for _ in range(args.jaw_epochs):
                    _, lp_jaw, _, ent_jaw, _, kl_jaw, mean_res = actor.evaluate_factorized(t_feats[jaw_idxs], t_res16[jaw_idxs])
                    log_ratio_j = lp_jaw - t_old_lp_jaw[jaw_idxs]
                    ratio_j = torch.exp(log_ratio_j)
                    surr1_j = ratio_j * t_adv_jaw[jaw_idxs]
                    surr2_j = torch.clamp(ratio_j, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * t_adv_jaw[jaw_idxs]
                    p_loss_j = -torch.min(surr1_j, surr2_j).mean()
                    loss_jaw = p_loss_j + args.kl_beta_jaw * kl_jaw.mean() - args.ent_coef * ent_jaw.mean()

                    jaw_opt.zero_grad()
                    loss_jaw.backward()
                    nn.utils.clip_grad_norm_(actor.jaw_parameters(), 1.0)
                    jaw_opt.step()

                    kls_jaw.append(float(kl_jaw.mean().item()))
                    with torch.no_grad():
                        jaw_part = torch.stack([mean_res[:, 7], mean_res[:, 15]], dim=-1)
                        res_jaw_abs.append(float(jaw_part.abs().mean().item()))

            with torch.no_grad():
                cur_std = torch.exp(actor.log_std).cpu().numpy()
                std_arm = float(np.mean(np.concatenate([cur_std[:7], cur_std[8:15]])))
                std_jaw = float(np.mean([cur_std[7], cur_std[15]]))

            kl_total = (float(np.mean(kls_arm)) if kls_arm else 0.0) + (float(np.mean(kls_jaw)) if kls_jaw else 0.0)
            metrics = {
                "iter": it,
                "total_chunks": total_chunks,
                "iter_sec": round(time.time() - t_it, 2),
                "train/reward_mean": float(np.mean(buf_rewards)),
                "train/ep_return_cube": float(np.mean(ep_returns_cube)) if ep_returns_cube else 0.0,
                "train/ep_return_empty_cl": float(np.mean(ep_returns_empty_cl)) if ep_returns_empty_cl else 0.0,
                "train/ep_return_empty_z": float(np.mean(ep_returns_empty_z)) if ep_returns_empty_z else 0.0,
                "train/ep_return_cube_z": float(np.mean(ep_returns_cube_z)) if ep_returns_cube_z else 0.0,
                "train/cube_settled_rate": float(np.mean(cube_settled)) if cube_settled else 0.0,
                "train/cube_full_pass_rate": float(np.mean(cube_full_pass)) if cube_full_pass else 0.0,
                "train/cube_entry_ok_rate": float(np.mean(cube_entry_ok)) if cube_entry_ok else 0.0,
                "train/cube_force_ok_rate": float(np.mean(cube_force_ok)) if cube_force_ok else 0.0,
                "train/cube_bilateral_rate": float(np.mean(cube_bilateral)) if cube_bilateral else 0.0,
                "train/cube_peak_force_n": float(np.mean(cube_peak_force)) if cube_peak_force else 0.0,
                "phase/grasp_jaw_cmd_mean": float(np.mean(phase_grasp_jaws)) if phase_grasp_jaws else 0.0,
                "phase/grasp_dg_mean": float(np.mean(phase_grasp_dg)) if phase_grasp_dg else 0.0,
                "phase/lift_jaw_cmd_mean": float(np.mean(phase_lift_jaws)) if phase_lift_jaws else 0.0,
                "phase/lift_dg_mean": float(np.mean(phase_lift_dg)) if phase_lift_dg else 0.0,
                "phase/empty_z_jaw_mean": float(np.mean(empty_z_jaws)) if empty_z_jaws else 0.0,
                "phase/empty_z_pass_lt005_rate": float(np.mean(empty_z_pass)) if empty_z_pass else 0.0,
                "phase/empty_cl_max_jaw": float(np.mean(empty_cl_max_jaws)) if empty_cl_max_jaws else 0.0,
                "phase/cube_z_jaw_mean": float(np.mean(cube_z_jaws)) if cube_z_jaws else 0.0,
                "loss/policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
                "loss/value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
                "loss/kl_to_bc": kl_total,
                "loss/kl_arm": float(np.mean(kls_arm)) if kls_arm else 0.0,
                "loss/kl_jaw": float(np.mean(kls_jaw)) if kls_jaw else 0.0,
                "diag/critic_explained_variance": explained_var,
                "diag/clip_fraction": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
                "diag/entropy": float(np.mean(entropies)) if entropies else 0.0,
                "diag/approx_kl_ppo": float(np.mean(approx_kls)) if approx_kls else 0.0,
                "diag/residual_arm_l2": float(np.mean(res_arm_norms)) if res_arm_norms else 0.0,
                "diag/residual_jaw_abs_mean": float(np.mean(res_jaw_abs)) if res_jaw_abs else 0.0,
                "diag/residual_norm_l2": float(np.mean(res_l2_norms)) if res_l2_norms else 0.0,
                "diag/std_arm_mean": std_arm,
                "diag/std_jaw_mean": std_jaw,
            }
            history.append(metrics)
            if run is not None:
                import wandb
                wandb.log(metrics, step=it)

            combined_score = (
                1.5 * metrics["train/cube_full_pass_rate"]
                + 1.0 * metrics["phase/empty_z_pass_lt005_rate"]
                - 2.0 * max(0.0, metrics["phase/empty_z_jaw_mean"] - 0.03)
                - 2.0 * max(0.0, metrics["phase/empty_cl_max_jaw"] - 0.03)
                + 0.4 * float(metrics["phase/cube_z_jaw_mean"] >= 0.30)
            )
            if combined_score >= best_score:
                best_score = combined_score
                save_unified_checkpoint(
                    args.output_dir / "best_actor.pt", actor, critic, str(args.base_checkpoint),
                    {"iter": it, "seed": args.seed, "metrics": metrics},
                )
            if it % 5 == 0 or it >= args.iterations - 3:
                save_unified_checkpoint(
                    args.output_dir / f"actor_iter{it:02d}.pt", actor, critic, str(args.base_checkpoint),
                    {"iter": it, "seed": args.seed, "metrics": metrics},
                )

            print(
                f"[Iter {it:02d}/{args.iterations}] {metrics['iter_sec']:5.1f}s | "
                f"cube={metrics['train/cube_full_pass_rate']:.2f} "
                f"empZ={metrics['phase/empty_z_jaw_mean']:.3f} empCL={metrics['phase/empty_cl_max_jaw']:.3f} "
                f"cubeZ={metrics['phase/cube_z_jaw_mean']:.3f} "
                f"lift_dg={metrics['phase/lift_dg_mean']:+.2f} "
                f"ev={explained_var:+.2f} kl={kl_total:.3f} clip={metrics['diag/clip_fraction']:.3f}",
                flush=True,
            )
    finally:
        save_unified_checkpoint(
            args.output_dir / "final_actor.pt", actor, critic, str(args.base_checkpoint),
            {"iter": len(history), "seed": args.seed, "elapsed_s": round(time.time() - t_start, 1)},
        )
        (args.output_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        env_client.close()
        if run is not None:
            run.finish()
        print(f"[Done] Saved history & checkpoints to {args.output_dir} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
