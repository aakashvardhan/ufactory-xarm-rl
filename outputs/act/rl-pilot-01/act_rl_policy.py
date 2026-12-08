"""Chunk-level Asymmetric PPO wrapper over frozen Stage 2b ACT (r18pt-30k).

Architecture (v3 — Decoupled Arm Residual + Multiplicative Visual Jaw Gate):
  - Frozen ResNet-18 backbone + frozen ACT Transformer encoder/decoder + frozen action_head
    (all requires_grad=False, eval() mode, jaw masked at normalized state index 7).
  - Trainable decoupled residual actor over frozen ACT features:
      * Arm residual head: 14 dims (Δa_arm_start ∈ R^7, Δa_arm_end ∈ R^7),
        smoothly linearly interpolated across REPLAN=10 ticks, additive:
            a_arm[t] = a_bc_arm[t] + Δa_arm[t]
      * Multiplicative jaw-gate head: 2 dims (Δg_jaw_start, Δg_jaw_end ∈ (-1, +1)),
        smoothly linearly interpolated across REPLAN=10 ticks, multiplicative:
            a_jaw[t] = a_bc_jaw[t] * clamp(1.0 + Δg_jaw[t], 0.0, 2.0)
        Why multiplicative?
          1. When a_bc_jaw == 0 (descent), a_jaw == 0 identically (zero premature-close noise!).
          2. When Δg_jaw == 0 (init & A=0 control), a_jaw == a_bc_jaw identically (exact 0.0 parity!).
          3. On empty table (a_bc_jaw ≈ 0.42), Δg_jaw ≈ -0.95 suppresses jaw < 0.02 in ~2.7 stds!
  - Exact closed-form KL anchor to BC prior π_BC = N(0, diag(σ_0^2)):
        KL(π_θ || π_BC) = 0.5 * sum(exp(2*(log_σ - log_σ0)) + (μ/σ0)^2 - 1 - 2*(log_σ - log_σ0))
  - Trainable privileged PhysX-state MLP critic V_φ(s_priv) (only used during training).
"""
from __future__ import annotations

import math
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

REPLAN = 10
CAMERAS_ORDER = ("top_cam", "gripper_cam")

# Bounds: ±0.08 rad (~4.6 deg) on arm joints 1..7; ±1.0 multiplicative gate on jaw (1+g in [0, 2])
DEFAULT_ARM_SCALE = 0.08
DEFAULT_JAW_SCALE = 1.00
# Initial exploration std (also defines the BC Gaussian anchor π_BC = N(0, σ_0^2))
DEFAULT_ARM_STD0 = 0.012
DEFAULT_JAW_STD0 = 0.25

# Feature layout:
#   [0:512]     top_fmap mean
#   [512:1024]  top_fmap max
#   [1024:1536] wrist_fmap mean      \  wrist visual slice [1024:1536] + [2048:2560]
#   [1536:2048] wrist_fmap max       |  (52.9% and 69.6% relative diff cube vs empty!)
#   [2048:2560] wrist_fmap center    /
#   [2560:3072] decoder_out[0]
#   [3072:3584] decoder_out[:10].mean
#   [3584:3592] norm_state_masked (8)
#   [3592:3672] a_bc_chunk_flat (80)
VISUAL_FEAT_DIM = 512 * 5  # 2560
WRIST_GATE_DIM = 512 * 2   # 1024 (wrist_mean + wrist_center)
ACTOR_FEAT_DIM = 512 * 7 + 8 + REPLAN * 8  # 3672
PRIV_STATE_DIM = 47

# Indices inside the 16-dim residual vector:
#   [0..6] = Δa_arm_start, [7] = Δg_jaw_start, [8..14] = Δa_arm_end, [15] = Δg_jaw_end
ARM_IDXS = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
JAW_IDXS = [7, 15]


def make_scale_vector(arm_scale: float = DEFAULT_ARM_SCALE, jaw_scale: float = DEFAULT_JAW_SCALE) -> torch.Tensor:
    one = [arm_scale] * 7 + [jaw_scale]
    return torch.tensor(one + one, dtype=torch.float32)  # (16,)


def make_std0_vector(arm_std: float = DEFAULT_ARM_STD0, jaw_std: float = DEFAULT_JAW_STD0) -> torch.Tensor:
    one = [arm_std] * 7 + [jaw_std]
    return torch.tensor(one + one, dtype=torch.float32)  # (16,)


def expand_residual_16_to_chunk(res16: torch.Tensor, replan: int = REPLAN) -> torch.Tensor:
    """Linearly interpolate (B, 16) -> (B, REPLAN, 8) smoothly with zero high-frequency jerk."""
    start = res16[..., :8].unsqueeze(-2)  # (..., 1, 8)
    end = res16[..., 8:].unsqueeze(-2)    # (..., 1, 8)
    t = torch.linspace(0.0, 1.0, replan, device=res16.device, dtype=res16.dtype).view(
        *([1] * (res16.ndim - 1)), replan, 1
    )
    return start + t * (end - start)


def apply_residual_to_chunk(a_bc: torch.Tensor, res16: torch.Tensor, replan: int = REPLAN) -> torch.Tensor:
    """Apply additive arm residual + multiplicative jaw gate to a_bc (B, REPLAN, 8)."""
    res_chunk = expand_residual_16_to_chunk(res16, replan)
    out = a_bc.clone()
    out[..., :7] = a_bc[..., :7] + res_chunk[..., :7]
    jaw_mult = torch.clamp(1.0 + res_chunk[..., 7], 0.0, 2.0)
    out[..., 7] = a_bc[..., 7] * jaw_mult
    return out


class FrozenACTExtractor(nn.Module):
    """Wraps frozen r18pt-30k ACTPolicy to return exact a_BC chunk AND compact visual+decoder features."""

    def __init__(self, checkpoint: Path | str, masked_jaw: bool = True, device: str = "cuda"):
        super().__init__()
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        ckpt = str(Path(checkpoint).resolve(strict=True))
        config = ACTPolicy.config_class.from_pretrained(ckpt)
        config.pretrained_backbone_weights = None
        self.policy = ACTPolicy.from_pretrained(ckpt, config=config).to(device).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=ckpt, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.masked_jaw = masked_jaw
        self.device_str = device
        self.checkpoint = ckpt

    @torch.no_grad()
    def forward_numpy(
        self, state8: np.ndarray, top_rgb_u8: np.ndarray, wrist_rgb_u8: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = {
            "observation.state": torch.as_tensor(state8[None, :], dtype=torch.float32),
            "observation.images.top_cam": torch.from_numpy(
                np.ascontiguousarray(top_rgb_u8[None, ...])
            ).permute(0, 3, 1, 2).float() / 255.0,
            "observation.images.gripper_cam": torch.from_numpy(
                np.ascontiguousarray(wrist_rgb_u8[None, ...])
            ).permute(0, 3, 1, 2).float() / 255.0,
        }
        return self.forward_batch(batch)

    @torch.no_grad()
    def forward_batch(self, raw_batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact parity with ACTPolicy.predict_action_chunk while also extracting pooled visual+decoder features."""
        self.policy.eval()
        pp = self.pre(raw_batch)
        if self.masked_jaw:
            pp = dict(pp)
            st = pp["observation.state"].clone()
            st[..., 7] = 0.0
            pp["observation.state"] = st

        m = self.policy.model
        cfg = m.config
        images = [pp[key] for key in cfg.image_features]
        bsz = images[0].shape[0]
        device = pp["observation.state"].device

        latent_sample = torch.zeros((bsz, cfg.latent_dim), dtype=torch.float32, device=device)
        encoder_in_tokens = [m.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(m.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if cfg.robot_state_feature:
            encoder_in_tokens.append(m.encoder_robot_state_input_proj(pp["observation.state"]))

        fmaps = []
        for img in images:
            cam_fmap = m.backbone(img)["feature_map"]  # (B, 512, 15, 20)
            fmaps.append(cam_fmap)
            cam_pos_embed = m.encoder_cam_feat_pos_embed(cam_fmap).to(dtype=cam_fmap.dtype)
            cam_proj = m.encoder_img_feat_input_proj(cam_fmap)
            cam_proj = einops.rearrange(cam_proj, "b c h w -> (h w) b c")
            cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
            encoder_in_tokens.extend(list(cam_proj))
            encoder_in_pos_embed.extend(list(cam_pos_embed))

        encoder_in_tokens = torch.stack(encoder_in_tokens, dim=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, dim=0)

        encoder_out = m.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (cfg.chunk_size, bsz, cfg.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = m.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=m.decoder_pos_embed.weight.unsqueeze(1),
        )
        decoder_out = decoder_out.transpose(0, 1)  # (B, chunk_size, 512)
        actions_norm = m.action_head(decoder_out)
        a_bc = self.post(actions_norm)[:, :REPLAN, :].to(device=device, dtype=torch.float32)  # (B, 10, 8)

        # Compact visual + decoder + proprio features for the residual actor
        top_fmap, wrist_fmap = fmaps[0].float(), fmaps[1].float()
        top_mean = top_fmap.mean(dim=(2, 3))
        top_max = top_fmap.amax(dim=(2, 3))
        wrist_mean = wrist_fmap.mean(dim=(2, 3))
        wrist_max = wrist_fmap.amax(dim=(2, 3))
        h, w = wrist_fmap.shape[2], wrist_fmap.shape[3]
        wrist_center = wrist_fmap[:, :, h // 4 : (3 * h) // 4 + 1, w // 4 : (3 * w) // 4].mean(dim=(2, 3))

        dec0 = decoder_out[:, 0, :].float()
        dec_mean = decoder_out[:, :REPLAN, :].float().mean(dim=1)
        st_masked = pp["observation.state"].float()
        a_bc_flat = a_bc.reshape(bsz, REPLAN * 8)

        feat = torch.cat(
            [top_mean, top_max, wrist_mean, wrist_max, wrist_center, dec0, dec_mean, st_masked, a_bc_flat],
            dim=-1,
        )
        return a_bc, feat


class ResidualActor(nn.Module):
    """Zero-initialized decoupled arm-residual + multiplicative jaw-gate Gaussian policy."""

    def __init__(
        self,
        feat_dim: int = ACTOR_FEAT_DIM,
        hidden_dim: int = 256,
        arm_scale: float = DEFAULT_ARM_SCALE,
        jaw_scale: float = DEFAULT_JAW_SCALE,
        arm_std0: float = DEFAULT_ARM_STD0,
        jaw_std0: float = DEFAULT_JAW_STD0,
    ):
        super().__init__()
        # Separate arm and jaw branches prevent gradient interference between
        # empty-table jaw suppression and cube-present arm trajectory refinement
        self.arm_net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
        )
        self.arm_head = nn.Linear(hidden_dim // 2, 14)
        nn.init.zeros_(self.arm_head.weight)
        nn.init.zeros_(self.arm_head.bias)

        # Running-mean-centered unit-norm linear visual jaw gate over [wrist_mean, wrist_center] (1024 -> 1).
        # Standard unsupervised PPO observation centering reduces the cube-vs-empty condition number from 24:1 to 1:1.
        self.register_buffer("jaw_obs_mean", torch.zeros(WRIST_GATE_DIM))
        self.register_buffer("jaw_obs_std", torch.ones(WRIST_GATE_DIM))
        self.register_buffer("jaw_obs_inited", torch.tensor(0, dtype=torch.long))
        self.jaw_head = nn.Linear(WRIST_GATE_DIM, 1)
        nn.init.zeros_(self.jaw_head.weight)
        nn.init.zeros_(self.jaw_head.bias)

        self.register_buffer("residual_scale", make_scale_vector(arm_scale, jaw_scale))
        std0 = make_std0_vector(arm_std0, jaw_std0)
        self.register_buffer("std0", std0)
        self.register_buffer("log_std0", torch.log(std0))
        self.log_std = nn.Parameter(torch.log(std0).clone())

    def arm_parameters(self):
        return list(self.arm_net.parameters()) + list(self.arm_head.parameters())

    def jaw_parameters(self):
        return list(self.jaw_head.parameters())

    def _wrist_vis(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.cat([feat[..., 1024:1536], feat[..., 2048:2560]], dim=-1)

    @torch.no_grad()
    def update_jaw_obs_stats(self, feat: torch.Tensor, momentum: float = 0.2):
        wv = self._wrist_vis(feat)
        b_mean = wv.mean(dim=0)
        b_std = wv.std(dim=0).clamp_min(0.1)
        if int(self.jaw_obs_inited.item()) == 0:
            self.jaw_obs_mean.copy_(b_mean)
            self.jaw_obs_std.copy_(b_std)
            self.jaw_obs_inited.fill_(1)
        else:
            self.jaw_obs_mean.mul_(1.0 - momentum).add_(momentum * b_mean)
            self.jaw_obs_std.mul_(1.0 - momentum).add_(momentum * b_std)

    def _raw_mean(self, feat: torch.Tensor) -> torch.Tensor:
        arm14 = self.arm_head(self.arm_net(feat))  # (B, 14)
        wv = self._wrist_vis(feat)
        wv_norm = ((wv - self.jaw_obs_mean) / self.jaw_obs_std).clamp(-5.0, 5.0) / math.sqrt(WRIST_GATE_DIM)
        jaw1 = self.jaw_head(wv_norm)  # (B, 1)
        raw16 = torch.cat(
            [arm14[..., :7], jaw1, arm14[..., 7:], jaw1],
            dim=-1,
        )
        return self.residual_scale * torch.tanh(raw16)

    def dist(self, feat: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        mean = self._raw_mean(feat)
        log_std = self.log_std.clamp(min=math.log(1e-3), max=math.log(0.60))
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std), mean, std

    def kl_to_bc_per_dim(self, feat: torch.Tensor) -> torch.Tensor:
        """Exact analytic KL(N(μ_θ, σ_θ^2) || N(0, σ_0^2)) per dim, shape (B, 16)."""
        mean = self._raw_mean(feat)
        log_std = self.log_std.clamp(min=math.log(1e-3), max=math.log(0.60)).expand_as(mean)
        d_log = log_std - self.log_std0
        var_ratio = torch.exp(2.0 * d_log) + (mean / self.std0).pow(2)
        return 0.5 * (var_ratio - 1.0 - 2.0 * d_log)

    def kl_to_bc(self, feat: torch.Tensor) -> torch.Tensor:
        return self.kl_to_bc_per_dim(feat).sum(dim=-1)

    def act(self, feat: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean, _ = self.dist(feat)
        res16 = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(res16).sum(dim=-1)
        return res16, log_prob, mean

    def act_factorized(self, feat: torch.Tensor, deterministic: bool = False):
        dist, mean, _ = self.dist(feat)
        res16 = mean if deterministic else dist.sample()
        lp_all = dist.log_prob(res16)
        lp_arm = lp_all[..., ARM_IDXS].sum(dim=-1)
        lp_jaw = lp_all[..., JAW_IDXS].sum(dim=-1)
        return res16, lp_arm, lp_jaw, mean

    def evaluate(self, feat: torch.Tensor, res16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean, _ = self.dist(feat)
        log_prob = dist.log_prob(res16).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        kl = self.kl_to_bc(feat)
        return log_prob, entropy, kl, mean

    def evaluate_factorized(self, feat: torch.Tensor, res16: torch.Tensor):
        dist, mean, _ = self.dist(feat)
        lp_all = dist.log_prob(res16)
        ent_all = dist.entropy()
        kl_all = self.kl_to_bc_per_dim(feat)
        lp_arm = lp_all[..., ARM_IDXS].sum(dim=-1)
        lp_jaw = lp_all[..., JAW_IDXS].sum(dim=-1)
        ent_arm = ent_all[..., ARM_IDXS].sum(dim=-1)
        ent_jaw = ent_all[..., JAW_IDXS].sum(dim=-1)
        kl_arm = kl_all[..., ARM_IDXS].sum(dim=-1)
        kl_jaw = kl_all[..., JAW_IDXS].sum(dim=-1)
        return lp_arm, lp_jaw, ent_arm, ent_jaw, kl_arm, kl_jaw, mean


class PrivilegedCritic(nn.Module):
    """Privileged PhysX-state MLP value function (asymmetric PPO, training-only)."""

    def __init__(self, priv_dim: int = PRIV_STATE_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(priv_dim),
            nn.Linear(priv_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, priv_state: torch.Tensor) -> torch.Tensor:
        return self.net(priv_state).squeeze(-1)


def save_rl_checkpoint(
    path: Path,
    actor: ResidualActor,
    critic: PrivilegedCritic,
    base_checkpoint: str,
    meta: dict | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_checkpoint": str(base_checkpoint),
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_cfg": {
            "feat_dim": ACTOR_FEAT_DIM,
            "hidden_dim": actor.arm_net[1].out_features,
            "arm_scale": float(actor.residual_scale[0].item()),
            "jaw_scale": float(actor.residual_scale[7].item()),
            "arm_std0": float(actor.std0[0].item()),
            "jaw_std0": float(actor.std0[7].item()),
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


class ResidualActorV3(nn.Module):
    """Backward-compatible loader for v3 checkpoints (2-layer MLP jaw_net over full feat_dim)."""

    def __init__(
        self,
        feat_dim: int = ACTOR_FEAT_DIM,
        hidden_dim: int = 256,
        arm_scale: float = DEFAULT_ARM_SCALE,
        jaw_scale: float = DEFAULT_JAW_SCALE,
        arm_std0: float = DEFAULT_ARM_STD0,
        jaw_std0: float = DEFAULT_JAW_STD0,
    ):
        super().__init__()
        self.arm_net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
        )
        self.arm_head = nn.Linear(hidden_dim // 2, 14)
        self.jaw_net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
        )
        self.jaw_head = nn.Linear(hidden_dim // 2, 2)
        self.register_buffer("residual_scale", make_scale_vector(arm_scale, jaw_scale))
        std0 = make_std0_vector(arm_std0, jaw_std0)
        self.register_buffer("std0", std0)
        self.register_buffer("log_std0", torch.log(std0))
        self.log_std = nn.Parameter(torch.log(std0).clone())

    def act(self, feat: torch.Tensor, deterministic: bool = True):
        arm14 = self.arm_head(self.arm_net(feat))
        jaw2 = self.jaw_head(self.jaw_net(feat))
        raw16 = torch.cat([arm14[..., :7], jaw2[..., 0:1], arm14[..., 7:], jaw2[..., 1:2]], dim=-1)
        mean = self.residual_scale * torch.tanh(raw16)
        return mean, torch.zeros(feat.shape[0], device=feat.device), mean


def load_rl_actor(path: Path | str, device: str = "cuda") -> tuple[FrozenACTExtractor, nn.Module, dict]:
    ckpt = torch.load(str(Path(path).resolve(strict=True)), map_location=device, weights_only=False)
    cfg = ckpt["actor_cfg"]
    sd = ckpt["actor_state_dict"]
    extractor = FrozenACTExtractor(ckpt["base_checkpoint"], masked_jaw=True, device=device)
    if "jaw_obs_mean" in sd:
        actor = ResidualActor(**cfg).to(device)
    else:
        actor = ResidualActorV3(**cfg).to(device)
    actor.load_state_dict(sd)
    actor.eval()
    return extractor, actor, ckpt
