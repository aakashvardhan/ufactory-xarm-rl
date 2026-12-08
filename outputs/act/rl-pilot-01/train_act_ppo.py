"""Chunk-level KL-anchored Asymmetric PPO (v4 — Factorized Arm Residual + Multiplicative Visual Jaw Gate)
over frozen Stage 2b ACT (r18pt-30k).

Runs in .venv\\Scripts\\python.exe, spawns outputs/act/rl-pilot-01/isaac_rl_env_server.py in
C:\\IsaacLab3\\.venv\\Scripts\\python.exe, trains the decoupled arm-residual + multiplicative visual jaw-gate
actor and 47-dim privileged PhysX-state MLP critic, and logs all losses/diagnostics to W&B project
`xarm7-act-cotrain`.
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

RL_DIR = Path(__file__).resolve().parent
ROOT = RL_DIR.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RL_DIR))

from xarm_twin.act_data import IMAGE_SHAPE
from act_rl_policy import (
    PRIV_STATE_DIM,
    REPLAN,
    FrozenACTExtractor,
    PrivilegedCritic,
    ResidualActor,
    apply_residual_to_chunk,
    save_rl_checkpoint,
)

IMG_BYTES = int(np.prod(IMAGE_SHAPE))
STATE_BYTES = 8 * 4
PRIV_BYTES = PRIV_STATE_DIM * 4
INFO_BYTES = 12 * 4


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
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log_fp
        )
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
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--episodes-per-iter", type=int, default=20)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--jaw-epochs", type=int, default=4)
    ap.add_argument("--minibatch-size", type=int, default=64)
    ap.add_argument("--arm-lr", type=float, default=2e-4)
    ap.add_argument("--jaw-lr", type=float, default=0.015)
    ap.add_argument("--critic-lr", type=float, default=1e-3)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta-arm", type=float, default=0.005)
    ap.add_argument("--kl-beta-jaw", type=float, default=0.001)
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
    wandb_url = None
    if not args.no_wandb:
        import wandb
        run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            job_type="rl-ppo",
            config=vars(args) | {"base_checkpoint": str(args.base_checkpoint)},
        )
        wandb_url = run.url
        (args.output_dir / "wandb_url.txt").write_text(f"{wandb_url}\n", encoding="utf-8")
        print(f"[W&B] Run initialized: {wandb_url}", flush=True)

    print(f"[Init] Loading frozen ACT base checkpoint: {args.base_checkpoint}", flush=True)
    extractor = FrozenACTExtractor(args.base_checkpoint, masked_jaw=True, device=device)
    actor = ResidualActor().to(device)
    critic = PrivilegedCritic(priv_dim=PRIV_STATE_DIM).to(device)

    arm_opt = torch.optim.Adam(actor.arm_parameters(), lr=args.arm_lr, eps=1e-5)
    jaw_opt = torch.optim.Adam(actor.jaw_parameters(), lr=args.jaw_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, eps=1e-5)

    save_rl_checkpoint(
        args.output_dir / "init_actor.pt", actor, critic, str(args.base_checkpoint), {"iter": 0, "seed": args.seed}
    )

    print("[Init] Launching headless Isaac Lab chunk env server...", flush=True)
    env_client = IsaacEnvClient(
        args.isaac_python, RL_DIR / "isaac_rl_env_server.py", args.output_dir / "isaac_server.log", device="cuda:0"
    )
    print("[Init] Isaac Lab env server READY.", flush=True)

    # 28 episodes/iter:
    #   12 full randomized cube_present (±5cm XY / ±30deg yaw)
    #   8  cube_present_grasp_z (1-chunk Z=17.2mm positive contrast)
    #   8  empty_table_grasp_z (1-chunk Z=17.2mm empty-table negative control)
    mode_template = [0] * 12 + [3] * 8 + [2] * 8
    assert len(mode_template) == 28

    history = []
    best_score = -1e9
    total_chunks = 0
    t_start = time.time()

    try:
        for it in range(1, args.iterations + 1):
            t_it = time.time()
            buf_feats, buf_privs, buf_res16 = [], [], []
            buf_lp_arm, buf_lp_jaw = [], []
            buf_rewards, buf_values, buf_dones, buf_modes = [], [], [], []
            buf_has_bc_jaw = []

            ep_returns_cube, ep_returns_empty_z, ep_returns_cube_z = [], [], []
            cube_settled, cube_full_pass, cube_entry_ok, cube_force_ok = [], [], [], []
            cube_bilateral, cube_peak_force = [], []
            empty_z_jaws, empty_z_pass, cube_z_jaws = [], [], []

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
                        # Factorized on-policy execution: arm explores on mode 0 (jaw uses clean mean);
                        # jaw explores on mode 2, 3 (arm uses clean mean). Zero cross-head noise!
                        res16_exec = res16.clone()
                        if mode == 0:
                            res16_exec[:, 7] = mean_res[:, 7]
                            res16_exec[:, 15] = mean_res[:, 15]
                        else:
                            res16_exec[:, :7] = mean_res[:, :7]
                            res16_exec[:, 8:15] = mean_res[:, 8:15]
                        priv_t = torch.as_tensor(priv[None, :], dtype=torch.float32, device=device)
                        val = critic(priv_t).item()
                        chunk_exec = apply_residual_to_chunk(a_bc, res16_exec, REPLAN)[0].cpu().numpy().astype(np.float32)
                        res_jerk_sq = float((res16_exec[0, 8:15] - res16_exec[0, :7]).pow(2).mean().item())
                        has_bc_jaw = float(a_bc[0, :, 7].max().item() > 0.05)

                    rew, done, info, next_st8, next_priv, next_top, next_wrist = env_client.step(chunk_exec, res_jerk_sq)
                    buf_feats.append(feat[0].cpu().numpy())
                    buf_privs.append(priv)
                    buf_res16.append(res16[0].cpu().numpy())
                    buf_lp_arm.append(float(lp_arm.item()))
                    buf_lp_jaw.append(float(lp_jaw.item()))
                    buf_rewards.append(rew)
                    buf_values.append(val)
                    buf_dones.append(done)
                    buf_modes.append(mode)
                    buf_has_bc_jaw.append(has_bc_jaw)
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
                elif mode == 2:
                    ep_returns_empty_z.append(ep_rew)
                    empty_z_jaws.append(last_info[8])
                    empty_z_pass.append(float(last_info[8] < 0.05))
                elif mode == 3:
                    ep_returns_cube_z.append(ep_rew)
                    cube_z_jaws.append(last_info[8])

            # GAE & explained variance
            adv_np, ret_np = compute_gae(buf_rewards, buf_values, buf_dones, last_value=0.0, gamma=args.gamma, lam=args.gae_lambda)
            val_np = np.asarray(buf_values, dtype=np.float32)
            modes_np = np.asarray(buf_modes, dtype=np.int32)
            has_jaw_np = np.asarray(buf_has_bc_jaw, dtype=np.float32)

            var_y = float(np.var(ret_np))
            explained_var = float(1.0 - np.var(ret_np - val_np) / (var_y + 1e-8)) if var_y > 1e-8 else 0.0

            # Per-group normalized advantages:
            # - Arm updates on full closed-loop cube episodes (mode == 0)
            # - Jaw updates on balanced active-jaw chunks (mode == 2 empty_z, mode == 3 cube_z, mode == 1 empty_full, + mode == 0 where a_bc_jaw > 0.05)
            adv_arm_np = np.zeros_like(adv_np)
            m0 = modes_np == 0
            if m0.sum() > 1:
                adv_arm_np[m0] = (adv_np[m0] - adv_np[m0].mean()) / (adv_np[m0].std() + 1e-8)

            # For jaw: symmetric per-regime centering with clamped min std = 0.5 (prevents noise blow-up after convergence)
            adv_jaw_np = np.zeros_like(adv_np)
            for grp_mask in (modes_np == 2, modes_np == 3, modes_np == 1):
                if grp_mask.sum() > 1:
                    g = np.asarray(buf_rewards, dtype=np.float32)[grp_mask]
                    adv_jaw_np[grp_mask] = (g - g.mean()) / max(float(g.std()), 0.5)

            t_feats = torch.as_tensor(np.asarray(buf_feats, dtype=np.float32), device=device)
            t_privs = torch.as_tensor(np.asarray(buf_privs, dtype=np.float32), device=device)
            t_res16 = torch.as_tensor(np.asarray(buf_res16, dtype=np.float32), device=device)
            t_old_lp_arm = torch.as_tensor(np.asarray(buf_lp_arm, dtype=np.float32), device=device)
            t_old_lp_jaw = torch.as_tensor(np.asarray(buf_lp_jaw, dtype=np.float32), device=device)
            t_adv_arm = torch.as_tensor(adv_arm_np, device=device)
            t_adv_jaw = torch.as_tensor(adv_jaw_np, device=device)
            t_ret = torch.as_tensor(ret_np, device=device)

            # 1. Arm PPO + Critic update (on all chunks for critic, mode==0 for arm)
            n_samples = len(buf_rewards)
            arm_idxs = torch.as_tensor(np.flatnonzero(m0), dtype=torch.long, device=device)
            p_losses, v_losses, kls_arm, kls_jaw, entropies, clip_fracs, approx_kls = [], [], [], [], [], [], []
            res_arm_norms, res_jaw_abs, res_l2_norms = [], [], []

            early_stop = False
            for _ in range(args.ppo_epochs):
                # Critic update over all samples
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

                # Arm PPO update over mode == 0 chunks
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

            # 2. Balanced Visual Jaw-Gate PPO update (pure 2-D ratio_jaw on exact 8:8 mode 2 vs mode 3 contrast)
            idx_empty = np.flatnonzero(modes_np == 2)
            idx_cube_z = np.flatnonzero(modes_np == 3)
            if len(idx_empty) > 0 and len(idx_cube_z) > 0:
                jaw_pool = np.concatenate([idx_empty, idx_cube_z])
                jaw_idxs = torch.as_tensor(jaw_pool, dtype=torch.long, device=device)
                # Update unsupervised running mean/std over balanced jaw_pool features
                actor.update_jaw_obs_stats(t_feats[jaw_idxs], momentum=0.2)
                # Recompute old_lp_jaw under updated obs stats so ratio starts at exactly 1.0
                with torch.no_grad():
                    _, ref_lp_jaw, _, _, _, _, _ = actor.evaluate_factorized(t_feats[jaw_idxs], t_res16[jaw_idxs])

                for _ in range(args.jaw_epochs):
                    _, lp_jaw, _, ent_jaw, _, kl_jaw, mean_res = actor.evaluate_factorized(t_feats[jaw_idxs], t_res16[jaw_idxs])
                    log_ratio_j = lp_jaw - ref_lp_jaw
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
                "train/ep_return_empty_z": float(np.mean(ep_returns_empty_z)) if ep_returns_empty_z else 0.0,
                "train/ep_return_cube_z": float(np.mean(ep_returns_cube_z)) if ep_returns_cube_z else 0.0,
                "train/cube_settled_rate": float(np.mean(cube_settled)) if cube_settled else 0.0,
                "train/cube_full_pass_rate": float(np.mean(cube_full_pass)) if cube_full_pass else 0.0,
                "train/cube_entry_ok_rate": float(np.mean(cube_entry_ok)) if cube_entry_ok else 0.0,
                "train/cube_force_ok_rate": float(np.mean(cube_force_ok)) if cube_force_ok else 0.0,
                "train/cube_bilateral_rate": float(np.mean(cube_bilateral)) if cube_bilateral else 0.0,
                "train/cube_peak_force_n": float(np.mean(cube_peak_force)) if cube_peak_force else 0.0,
                "train/empty_z_jaw_mean": float(np.mean(empty_z_jaws)) if empty_z_jaws else 0.0,
                "train/empty_z_pass_lt005_rate": float(np.mean(empty_z_pass)) if empty_z_pass else 0.0,
                "train/cube_z_jaw_mean": float(np.mean(cube_z_jaws)) if cube_z_jaws else 0.0,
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
                metrics["train/cube_full_pass_rate"]
                + 1.0 * metrics["train/empty_z_pass_lt005_rate"]
                - 1.5 * max(0.0, metrics["train/empty_z_jaw_mean"] - 0.04)
                + 0.4 * float(metrics["train/cube_z_jaw_mean"] >= 0.25)
            )
            if combined_score >= best_score:
                best_score = combined_score
                save_rl_checkpoint(
                    args.output_dir / "best_actor.pt",
                    actor,
                    critic,
                    str(args.base_checkpoint),
                    {"iter": it, "seed": args.seed, "metrics": metrics},
                )
            if it % 5 == 0 or it >= args.iterations - 3:
                save_rl_checkpoint(
                    args.output_dir / f"actor_iter{it:02d}.pt",
                    actor,
                    critic,
                    str(args.base_checkpoint),
                    {"iter": it, "seed": args.seed, "metrics": metrics},
                )

            print(
                f"[Iter {it:02d}/{args.iterations}] {metrics['iter_sec']:5.1f}s | "
                f"cube_pass={metrics['train/cube_full_pass_rate']:.2f} "
                f"empty_z_jaw={metrics['train/empty_z_jaw_mean']:.3f} "
                f"cube_z_jaw={metrics['train/cube_z_jaw_mean']:.3f} "
                f"ev={explained_var:+.2f} kl={kl_total:.3f} "
                f"clip={metrics['diag/clip_fraction']:.3f} "
                f"arm_l2={metrics['diag/residual_arm_l2']:.4f} "
                f"jaw_abs={metrics['diag/residual_jaw_abs_mean']:.3f}",
                flush=True,
            )
    finally:
        save_rl_checkpoint(
            args.output_dir / "final_actor.pt",
            actor,
            critic,
            str(args.base_checkpoint),
            {"iter": len(history), "seed": args.seed, "elapsed_s": round(time.time() - t_start, 1)},
        )
        (args.output_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        env_client.close()
        if run is not None:
            run.finish()
        print(f"[Done] Saved history & checkpoints to {args.output_dir} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
