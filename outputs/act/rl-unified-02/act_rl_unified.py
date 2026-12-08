"""Unified Chunk-level Asymmetric PPO wrapper over frozen Stage 2b ACT (r18pt-30k).

Key improvements over rl-pilot-01 (from Part 1 causal & feature-shift audit):
  1. Lighting-invariant per-frame spatial contrast for visual jaw gate:
         wrist_contrast = wrist_center - wrist_border  (512-d from raw ResNet-18 layer4 (512, 15, 20))
     Zero sim-only running mean/std buffers (no jaw_obs_mean covariate shift!).
  2. Strictly attenuating / identity-preserving multiplicative jaw gate:
         jaw_mult = clamp(1.0 + Δg_jaw, 0.0, 1.0)
         a_jaw[t] = a_bc_jaw[t] * jaw_mult
     Guarantees:
       - Exact 0.0 parity at init & A = 0 negative control (Δg_jaw = 0 -> jaw_mult = 1.0).
       - Zero unilateral over-clamping on cube_present (jaw_mult <= 1.0).
       - Mathematically zero upward drift on real WB=3200 P2/P3 cube_absent vs r18pt-30k.
       - Clean empty-table suppression (< 0.05) when Δg_jaw -> -1.0.
  3. Decoupled arm residual branch (same proven architecture as ppo-v3-s42) with exact analytic
     KL(π_θ || π_BC) anchor and frozen ResNet-18 + ACT Transformer.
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

DEFAULT_ARM_SCALE = 0.08
DEFAULT_JAW_SCALE = 1.00
DEFAULT_ARM_STD0 = 0.012
DEFAULT_JAW_STD0 = 0.25

# Feature layout:
#   [0:3672]    exact arm feature layout (top_mean, top_max, wrist_mean, wrist_max, wrist_center,
#               dec0, dec_mean, st_masked(8), a_bc_flat(80))
#   [3672:4184] wrist_contrast = wrist_center - wrist_border (512-d, lighting-invariant spatial contrast)
ARM_FEAT_DIM = 512 * 7 + 8 + REPLAN * 8   # 3672
JAW_CONTRAST_DIM = 512
ACTOR_FEAT_DIM = ARM_FEAT_DIM + JAW_CONTRAST_DIM  # 4184
PRIV_STATE_DIM = 47

ARM_IDXS = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
JAW_IDXS = [7, 15]


def make_scale_vector(arm_scale: float = DEFAULT_ARM_SCALE, jaw_scale: float = DEFAULT_JAW_SCALE) -> torch.Tensor:
    one = [arm_scale] * 7 + [jaw_scale]
    return torch.tensor(one + one, dtype=torch.float32)


def make_std0_vector(arm_std: float = DEFAULT_ARM_STD0, jaw_std: float = DEFAULT_JAW_STD0) -> torch.Tensor:
    one = [arm_std] * 7 + [jaw_std]
    return torch.tensor(one + one, dtype=torch.float32)


def expand_residual_16_to_chunk(res16: torch.Tensor, replan: int = REPLAN) -> torch.Tensor:
    """Linearly interpolate (B, 16) -> (B, REPLAN, 8) smoothly with zero high-frequency jerk."""
    start = res16[..., :8].unsqueeze(-2)
    end = res16[..., 8:].unsqueeze(-2)
    t = torch.linspace(0.0, 1.0, replan, device=res16.device, dtype=res16.dtype).view(
        *([1] * (res16.ndim - 1)), replan, 1
    )
    return start + t * (end - start)


def apply_residual_to_chunk(
    a_bc: torch.Tensor,
    res16: torch.Tensor,
    replan: int = REPLAN,
    jaw_meas: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Apply additive arm residual + grasp-initiation-scoped multiplicative jaw gate in [0, 1].

    When jaw_meas (measured gripper closure in [0, 1]) is provided:
      - jaw_meas <= 0.08 (open / grasp initiation / all empty-table controls): w_gate = 1.0 (full visual gate)
      - jaw_meas >= 0.18 (physically closed / mid-lift & carry): w_gate = 0.0 (jaw_mult = 1.0, full BC grip)
      - smooth linear ramp in between.
    """
    res_chunk = expand_residual_16_to_chunk(res16, replan)
    out = a_bc.clone()
    out[..., :7] = a_bc[..., :7] + res_chunk[..., :7]
    dg_att = torch.clamp(res_chunk[..., 7], -1.0, 0.0)
    if jaw_meas is None:
        w_gate = 1.0
    else:
        jm = torch.as_tensor(jaw_meas, dtype=a_bc.dtype, device=a_bc.device)
        if jm.ndim == 0:
            jm = jm.view(1, 1)
        elif jm.ndim == 1:
            jm = jm.unsqueeze(-1)
        w_gate = torch.clamp((0.18 - jm) / 0.10, 0.0, 1.0)
    jaw_mult = 1.0 + w_gate * dg_att
    out[..., 7] = a_bc[..., 7] * jaw_mult
    return out


class FrozenACTExtractor(nn.Module):
    """Wraps frozen r18pt-30k ACTPolicy to return exact a_BC chunk + arm features + wrist spatial contrast."""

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
        self._mask_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_spatial_masks(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h, w, str(device))
        if key not in self._mask_cache:
            cm = torch.zeros((h, w), dtype=torch.bool, device=device)
            cm[h // 4 : (3 * h) // 4 + 1, w // 4 : (3 * w) // 4] = True
            self._mask_cache[key] = (cm, ~cm)
        return self._mask_cache[key]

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
        """Exact parity with ACTPolicy.predict_action_chunk + spatial-contrast wrist features."""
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
        decoder_out = decoder_out.transpose(0, 1)
        actions_norm = m.action_head(decoder_out)
        a_bc = self.post(actions_norm)[:, :REPLAN, :].to(device=device, dtype=torch.float32)

        top_fmap, wrist_fmap = fmaps[0].float(), fmaps[1].float()
        top_mean = top_fmap.mean(dim=(2, 3))
        top_max = top_fmap.amax(dim=(2, 3))
        wrist_mean = wrist_fmap.mean(dim=(2, 3))
        wrist_max = wrist_fmap.amax(dim=(2, 3))

        h, w = wrist_fmap.shape[2], wrist_fmap.shape[3]
        center_mask, border_mask = self._get_spatial_masks(h, w, wrist_fmap.device)
        wrist_center = wrist_fmap[:, :, center_mask].mean(dim=-1)
        wrist_border = wrist_fmap[:, :, border_mask].mean(dim=-1)
        wrist_contrast = wrist_center - wrist_border  # (B, 512) lighting-invariant spatial contrast

        dec0 = decoder_out[:, 0, :].float()
        dec_mean = decoder_out[:, :REPLAN, :].float().mean(dim=1)
        st_masked = pp["observation.state"].float()
        a_bc_flat = a_bc.reshape(bsz, REPLAN * 8)

        feat = torch.cat(
            [top_mean, top_max, wrist_mean, wrist_max, wrist_center, dec0, dec_mean, st_masked, a_bc_flat, wrist_contrast],
            dim=-1,
        )
        return a_bc, feat


class UnifiedResidualActor(nn.Module):
    """Zero-initialized decoupled arm residual + lighting-invariant spatial-contrast jaw gate."""

    def __init__(
        self,
        arm_feat_dim: int = ARM_FEAT_DIM,
        jaw_contrast_dim: int = JAW_CONTRAST_DIM,
        hidden_dim: int = 256,
        jaw_hidden_dim: int = 64,
        arm_scale: float = DEFAULT_ARM_SCALE,
        jaw_scale: float = DEFAULT_JAW_SCALE,
        arm_std0: float = DEFAULT_ARM_STD0,
        jaw_std0: float = DEFAULT_JAW_STD0,
    ):
        super().__init__()
        self.arm_feat_dim = arm_feat_dim
        self.jaw_contrast_dim = jaw_contrast_dim

        # Decoupled arm residual branch
        self.arm_net = nn.Sequential(
            nn.LayerNorm(arm_feat_dim),
            nn.Linear(arm_feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
        )
        self.arm_head = nn.Linear(hidden_dim // 2, 14)
        nn.init.zeros_(self.arm_head.weight)
        nn.init.zeros_(self.arm_head.bias)

        # Lighting-invariant spatial-contrast visual jaw gate (NO sim-only running mean/std buffers!)
        # Per-frame LayerNorm(jaw_hidden_dim) breaks the 21:1 gripper-finger conditioning cleanly.
        self.jaw_net = nn.Sequential(
            nn.Linear(jaw_contrast_dim, jaw_hidden_dim),
            nn.LayerNorm(jaw_hidden_dim),
            nn.Tanh(),
        )
        self.jaw_head = nn.Linear(jaw_hidden_dim, 1)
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
        return list(self.jaw_net.parameters()) + list(self.jaw_head.parameters())

    def _raw_mean(self, feat: torch.Tensor) -> torch.Tensor:
        arm_feat = feat[..., : self.arm_feat_dim]
        wrist_contrast = feat[..., self.arm_feat_dim : self.arm_feat_dim + self.jaw_contrast_dim]
        arm14 = self.arm_head(self.arm_net(arm_feat))
        jaw_in = wrist_contrast / math.sqrt(self.jaw_contrast_dim)
        jaw1 = self.jaw_head(self.jaw_net(jaw_in))
        raw16 = torch.cat([arm14[..., :7], jaw1, arm14[..., 7:], jaw1], dim=-1)
        return self.residual_scale * torch.tanh(raw16)

    def dist(self, feat: torch.Tensor) -> tuple[Normal, torch.Tensor, torch.Tensor]:
        mean = self._raw_mean(feat)
        log_std = self.log_std.clamp(min=math.log(1e-3), max=math.log(0.60))
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std), mean, std

    def kl_to_bc_per_dim(self, feat: torch.Tensor) -> torch.Tensor:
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

    def evaluate(self, feat: torch.Tensor, res16: torch.Tensor):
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


def save_unified_checkpoint(
    path: Path,
    actor: UnifiedResidualActor,
    critic: PrivilegedCritic,
    base_checkpoint: str,
    meta: dict | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "unified_spatial_contrast_v1",
        "base_checkpoint": str(base_checkpoint),
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_cfg": {
            "arm_feat_dim": actor.arm_feat_dim,
            "jaw_contrast_dim": actor.jaw_contrast_dim,
            "hidden_dim": actor.arm_net[1].out_features,
            "jaw_hidden_dim": actor.jaw_net[0].out_features,
            "arm_scale": float(actor.residual_scale[0].item()),
            "jaw_scale": float(actor.residual_scale[7].item()),
            "arm_std0": float(actor.std0[0].item()),
            "jaw_std0": float(actor.std0[7].item()),
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_unified_actor(path: Path | str, device: str = "cuda") -> tuple[FrozenACTExtractor, UnifiedResidualActor, dict]:
    ckpt = torch.load(str(Path(path).resolve(strict=True)), map_location=device, weights_only=False)
    extractor = FrozenACTExtractor(ckpt["base_checkpoint"], masked_jaw=True, device=device)
    actor = UnifiedResidualActor(**ckpt["actor_cfg"]).to(device)
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()
    return extractor, actor, ckpt
