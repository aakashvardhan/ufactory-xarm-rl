"""Stage 3c Decoupled Visual x Height Conjunctive Jaw-Gate Actor & Extractor.

Preserves exact 0.0 diff on frozen r18pt-30k ACT backbone and v5-s43-final's
arm_net, arm_head, log_std, residual_scale, std0, log_std0.

Jaw gate architecture (selected by Step 2 frozen-layer4 trajectory-grouped CV):
  - Visual branch: [wrist_center, wrist_border] (1024-d from frozen layer4) -> Linear(1024,64) -> LN -> Tanh -> Linear(64,1) -> L_vis
  - Height branch: exact analytical xArm7 URDF FK tcp_z_mm(q1..q7) (NO jaw_meas) -> L_z = exp(log_z_slope) * (z_thresh_mm - tcp_z_mm)
  - Smooth conjunction (log-odds soft-AND): jaw_logit = -logaddexp(-L_vis, -L_z)
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

STAGE3C_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = STAGE3C_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(UNIFIED_DIR) not in sys.path:
    sys.path.insert(0, str(UNIFIED_DIR))

from act_rl_unified import (
    ARM_FEAT_DIM,
    DEFAULT_ARM_SCALE,
    DEFAULT_ARM_STD0,
    DEFAULT_JAW_SCALE,
    DEFAULT_JAW_STD0,
    REPLAN,
    FrozenACTExtractor,
    UnifiedResidualActor,
    apply_residual_to_chunk,
    make_scale_vector,
    make_std0_vector,
)

# Official UFactory xArm7 URDF joint chain (exact match to analyze_shadow_audit.py / fk_tcp_mm)
XARM7_URDF_JOINTS = (
    ((0.0, 0.0, 0.267), 0.0),
    ((0.0, 0.0, 0.0), -math.pi / 2),
    ((0.0, -0.293, 0.0), math.pi / 2),
    ((0.0525, 0.0, 0.0), math.pi / 2),
    ((0.0775, -0.3425, 0.0), math.pi / 2),
    ((0.0, 0.0, 0.0), math.pi / 2),
    ((0.076, 0.097, 0.0), -math.pi / 2),
)
TCP_OFFSET_M = 0.172
JAW_CB_DIM = 1024  # [wrist_center (512), wrist_border (512)]
STAGE3C_FEAT_DIM = ARM_FEAT_DIM + JAW_CB_DIM + 1  # 3672 + 1024 + 1 (tcp_z_mm) = 4697


def fk_tcp_z_mm_torch(q7_rad: torch.Tensor) -> torch.Tensor:
    """Exact batched analytical xArm7 URDF forward kinematics returning TCP Z in mm (robot base frame).
    Takes ONLY q1..q7 in radians (NO jaw_meas).
    """
    bsz = q7_rad.shape[0]
    device = q7_rad.device
    dtype = torch.float64
    q = q7_rad.to(dtype=dtype)

    T = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(bsz, 4, 4).clone()
    for idx, ((tx, ty, tz), rx) in enumerate(XARM7_URDF_JOINTS):
        # Fixed translation + Rx(rx)
        cx, sx = math.cos(rx), math.sin(rx)
        A = torch.tensor(
            [
                [1.0, 0.0, 0.0, tx],
                [0.0, cx, -sx, ty],
                [0.0, sx, cx, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=dtype,
            device=device,
        )
        T = torch.matmul(T, A)
        # Revolute Rz(q_i)
        qi = q[:, idx]
        cz = torch.cos(qi)
        sz = torch.sin(qi)
        Rz = torch.zeros((bsz, 4, 4), dtype=dtype, device=device)
        Rz[:, 0, 0] = cz
        Rz[:, 0, 1] = -sz
        Rz[:, 1, 0] = sz
        Rz[:, 1, 1] = cz
        Rz[:, 2, 2] = 1.0
        Rz[:, 3, 3] = 1.0
        T = torch.matmul(T, Rz)

    # TCP Z offset along local +Z
    tcp_z_m = T[:, 2, 3] + T[:, 2, 2] * TCP_OFFSET_M
    return (tcp_z_m * 1000.0).to(dtype=q7_rad.dtype)


class Stage3cExtractor(nn.Module):
    """Wraps FrozenACTExtractor to return exact a_bc + [arm_feat(3672), wrist_center(512), wrist_border(512), tcp_z_mm(1)]."""

    def __init__(self, checkpoint: Path | str, masked_jaw: bool = True, device: str = "cuda"):
        super().__init__()
        self.base = FrozenACTExtractor(checkpoint, masked_jaw=masked_jaw, device=device)
        self.policy = self.base.policy
        self.pre = self.base.pre
        self.post = self.base.post
        self.device_str = device
        self.checkpoint = self.base.checkpoint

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
        a_bc, base_feat = self.base.forward_batch(raw_batch)
        # base_feat layout:
        #   [0:3672]    arm_feat (includes wrist_center at [4*512 : 5*512])
        #   [3672:4184] wrist_contrast = wrist_center - wrist_border
        arm_feat = base_feat[:, :ARM_FEAT_DIM]
        wrist_center = base_feat[:, 4 * 512 : 5 * 512]
        wrist_contrast = base_feat[:, ARM_FEAT_DIM : ARM_FEAT_DIM + 512]
        wrist_border = wrist_center - wrist_contrast
        q7 = raw_batch["observation.state"][:, :7].to(device=base_feat.device, dtype=torch.float32)
        tcp_z_mm = fk_tcp_z_mm_torch(q7).unsqueeze(-1)
        feat3c = torch.cat([arm_feat, wrist_center, wrist_border, tcp_z_mm], dim=-1)
        return a_bc, feat3c


class Stage3cResidualActor(nn.Module):
    """Frozen v5-s43-final arm residual + Stage 3c decoupled visual x height conjunctive jaw gate."""

    def __init__(
        self,
        arm_feat_dim: int = ARM_FEAT_DIM,
        jaw_cb_dim: int = JAW_CB_DIM,
        hidden_dim: int = 256,
        jaw_hidden_dim: int = 64,
        arm_scale: float = DEFAULT_ARM_SCALE,
        jaw_scale: float = DEFAULT_JAW_SCALE,
        arm_std0: float = DEFAULT_ARM_STD0,
        jaw_std0: float = DEFAULT_JAW_STD0,
    ):
        super().__init__()
        self.arm_feat_dim = arm_feat_dim
        self.jaw_cb_dim = jaw_cb_dim

        # Exact v5-s43-final arm branch (frozen)
        self.arm_net = nn.Sequential(
            nn.LayerNorm(arm_feat_dim),
            nn.Linear(arm_feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
        )
        self.arm_head = nn.Linear(hidden_dim // 2, 14)

        # Stage 3c visual jaw branch over [wrist_center, wrist_border] (1024-d)
        self.jaw_vis_net = nn.Sequential(
            nn.Linear(jaw_cb_dim, jaw_hidden_dim),
            nn.LayerNorm(jaw_hidden_dim),
            nn.Tanh(),
        )
        self.jaw_vis_head = nn.Linear(jaw_hidden_dim, 1)

        # Monotonic height gate over analytical FK tcp_z_mm(q1..q7) (NO jaw_meas)
        self.z_thresh_mm = nn.Parameter(torch.tensor(42.5, dtype=torch.float32))
        self.log_z_slope = nn.Parameter(torch.tensor(math.log(0.9), dtype=torch.float32))

        self.register_buffer("residual_scale", make_scale_vector(arm_scale, jaw_scale))
        std0 = make_std0_vector(arm_std0, jaw_std0)
        self.register_buffer("std0", std0)
        self.register_buffer("log_std0", torch.log(std0))
        self.log_std = nn.Parameter(torch.log(std0).clone())

    @classmethod
    def from_v5_final(cls, base_actor: UnifiedResidualActor) -> "Stage3cResidualActor":
        actor = cls(
            arm_feat_dim=base_actor.arm_feat_dim,
            jaw_cb_dim=JAW_CB_DIM,
            hidden_dim=base_actor.arm_net[1].out_features,
            jaw_hidden_dim=64,
            arm_scale=float(base_actor.residual_scale[0].item()),
            jaw_scale=float(base_actor.residual_scale[7].item()),
            arm_std0=float(base_actor.std0[0].item()),
            jaw_std0=float(base_actor.std0[7].item()),
        )
        actor.arm_net.load_state_dict(copy.deepcopy(base_actor.arm_net.state_dict()))
        actor.arm_head.load_state_dict(copy.deepcopy(base_actor.arm_head.state_dict()))
        actor.log_std.data.copy_(base_actor.log_std.data)
        actor.residual_scale.copy_(base_actor.residual_scale)
        actor.std0.copy_(base_actor.std0)
        actor.log_std0.copy_(base_actor.log_std0)
        return actor

    def jaw_components(self, cb1024: torch.Tensor, tcp_z_mm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l_vis = self.jaw_vis_head(self.jaw_vis_net(cb1024 / math.sqrt(self.jaw_cb_dim))).squeeze(-1)
        slope = torch.exp(self.log_z_slope.clamp(min=math.log(0.2), max=math.log(2.5)))
        l_z = slope * (self.z_thresh_mm - tcp_z_mm.squeeze(-1))
        # Exact log-odds soft-AND: <= min(l_vis, l_z)
        jaw_logit = -torch.logaddexp(-l_vis, -l_z)
        return jaw_logit, l_vis, l_z

    def _raw_mean(self, feat: torch.Tensor) -> torch.Tensor:
        arm_feat = feat[..., : self.arm_feat_dim]
        cb1024 = feat[..., self.arm_feat_dim : self.arm_feat_dim + self.jaw_cb_dim]
        tcp_z_mm = feat[..., self.arm_feat_dim + self.jaw_cb_dim : self.arm_feat_dim + self.jaw_cb_dim + 1]
        arm14 = self.arm_head(self.arm_net(arm_feat))
        jaw_logit, _, _ = self.jaw_components(cb1024, tcp_z_mm)
        jaw1 = jaw_logit.unsqueeze(-1)
        raw16 = torch.cat([arm14[..., :7], jaw1, arm14[..., 7:], jaw1], dim=-1)
        return self.residual_scale * torch.tanh(raw16)

    def act(self, feat: torch.Tensor, deterministic: bool = True) -> tuple[torch.Tensor, None, torch.Tensor]:
        mean = self._raw_mean(feat)
        return mean, None, mean


def save_stage3c_checkpoint(path: Path, actor: Stage3cResidualActor, base_checkpoint: str, meta: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "stage3c_cb1024_z_conjunction_v1",
        "base_checkpoint": str(base_checkpoint),
        "actor_state_dict": actor.state_dict(),
        "actor_cfg": {
            "arm_feat_dim": actor.arm_feat_dim,
            "jaw_cb_dim": actor.jaw_cb_dim,
            "hidden_dim": actor.arm_net[1].out_features,
            "jaw_hidden_dim": actor.jaw_vis_net[0].out_features,
            "arm_scale": float(actor.residual_scale[0].item()),
            "jaw_scale": float(actor.residual_scale[7].item()),
            "arm_std0": float(actor.std0[0].item()),
            "jaw_std0": float(actor.std0[7].item()),
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_stage3c_actor(path: Path | str, device: str = "cuda") -> tuple[Stage3cExtractor, Stage3cResidualActor, dict]:
    ckpt = torch.load(str(Path(path).resolve(strict=True)), map_location=device, weights_only=False)
    assert ckpt.get("arch") == "stage3c_cb1024_z_conjunction_v1", f"Unexpected arch: {ckpt.get('arch')}"
    extractor = Stage3cExtractor(ckpt["base_checkpoint"], masked_jaw=True, device=device)
    actor = Stage3cResidualActor(**ckpt["actor_cfg"]).to(device)
    actor.load_state_dict(ckpt["actor_state_dict"])
    actor.eval()
    return extractor, actor, ckpt
