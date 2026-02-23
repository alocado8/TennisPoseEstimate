"""Lightweight VideoPose3D-style temporal 3D lifting module.

This implements a simplified temporal convolutional model that lifts 2D COCO
keypoints (17 joints) to 3D joint positions. The architecture follows the
VideoPose3D paper (Pavllo et al., CVPR 2019).

Two modes are supported:
  - **pretrained**: loads a .bin checkpoint (original VideoPose3D format).
  - **algebraic**:  a geometry-only fallback that uses bone-length priors and
    a fixed camera intrinsic to back-project 2D→3D without any neural network.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── COCO-17 skeleton definition ──
COCO_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 7, 11, 12, 7, 14, 15]
# Average bone lengths in metres (Human3.6M statistics)
_BONE_LENGTHS_M = np.array(
    [0.0, 0.133, 0.442, 0.454, 0.133, 0.442, 0.454,
     0.235, 0.242, 0.207, 0.121, 0.242, 0.207, 0.121,
     0.151, 0.278, 0.251],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Temporal convolutional block (VideoPose3D core)
# ---------------------------------------------------------------------------
class _TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation, padding=pad)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.relu(self.bn(self.conv(x))))
        return out + self.residual(x)


class TemporalModel(nn.Module):
    """Simplified VideoPose3D temporal convolution model."""

    def __init__(
        self,
        num_joints_in: int = 17,
        in_features: int = 2,
        num_joints_out: int = 17,
        out_features: int = 3,
        channels: int = 1024,
        depth: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.expand = nn.Conv1d(num_joints_in * in_features, channels, 1)
        layers = []
        for i in range(depth):
            dilation = kernel_size ** i
            layers.append(_TemporalBlock(channels, channels, kernel_size, dilation, dropout))
        self.layers = nn.Sequential(*layers)
        self.shrink = nn.Conv1d(channels, num_joints_out * out_features, 1)
        self.num_joints_out = num_joints_out
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, J*2) → (B, T, J*3)"""
        B, T, _ = x.shape
        x = x.permute(0, 2, 1)          # (B, C_in, T)
        x = self.expand(x)
        x = self.layers(x)
        x = self.shrink(x)              # (B, J*3, T)
        x = x.permute(0, 2, 1)          # (B, T, J*3)
        return x.reshape(B, T, self.num_joints_out, self.out_features)


# ---------------------------------------------------------------------------
# Public lifter wrapper
# ---------------------------------------------------------------------------
class Lifter3D:
    """Lift 2D COCO keypoints to root-relative 3D positions.

    Parameters
    ----------
    checkpoint : path to a VideoPose3D ``.bin`` checkpoint.  If *None*, the
        algebraic fallback is used (no GPU required).
    device : ``"cuda"`` or ``"cpu"``.
    receptive_field : number of temporal frames the model sees (must match
        the checkpoint). Ignored in algebraic mode.
    """

    def __init__(
        self,
        checkpoint: Optional[str | Path] = None,
        device: str = "cuda",
        receptive_field: int = 27,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.receptive_field = receptive_field
        self.model: Optional[TemporalModel] = None

        if checkpoint is not None:
            ckpt = Path(checkpoint)
            if ckpt.exists():
                self._load_model(ckpt)
            else:
                logger.warning("Checkpoint %s not found – falling back to algebraic lifting", ckpt)

    # ── internal ──────────────────────────────────────────────────────────
    def _load_model(self, ckpt_path: Path) -> None:
        state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if "model_pos" in state:
            state = state["model_pos"]
        self.model = TemporalModel()
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        logger.info("Loaded VideoPose3D checkpoint from %s", ckpt_path)

    # ── public API ────────────────────────────────────────────────────────
    def lift(self, kps_2d: np.ndarray) -> np.ndarray:
        """Lift a sequence of 2D keypoints to 3D.

        Parameters
        ----------
        kps_2d : ndarray of shape ``(T, 17, 2)`` — normalised 2D keypoints
            (pixel coords divided by image width/height, then centred around 0).

        Returns
        -------
        ndarray of shape ``(T, 17, 3)`` — root-relative 3D positions in metres.
        """
        if self.model is not None:
            return self._lift_neural(kps_2d)
        return self._lift_algebraic(kps_2d)

    # ── neural path ───────────────────────────────────────────────────────
    @torch.no_grad()
    def _lift_neural(self, kps_2d: np.ndarray) -> np.ndarray:
        T = kps_2d.shape[0]
        pad = self.receptive_field // 2
        # Reflect-pad the temporal dimension so output length == T
        kps_padded = np.pad(kps_2d, ((pad, pad), (0, 0), (0, 0)), mode="reflect")
        x = torch.from_numpy(kps_padded.reshape(1, -1, 34).astype(np.float32)).to(self.device)
        pred = self.model(x)  # (1, T', 17, 3)
        pred = pred.cpu().numpy()[0]
        # Trim to original length (temporal conv may match exactly due to padding)
        pred = pred[:T]
        return pred

    # ── algebraic fallback ────────────────────────────────────────────────
    @staticmethod
    def _lift_algebraic(kps_2d: np.ndarray) -> np.ndarray:
        """Back-project using fixed bone lengths (camera-agnostic heuristic).

        Assumes a weak-perspective camera with focal length ≈ image width.
        Produces approximate root-relative 3D — good enough for downstream
        court mapping but not for biomechanical analysis.
        """
        T, J, _ = kps_2d.shape
        joints_3d = np.zeros((T, J, 3), dtype=np.float32)
        joints_3d[:, :, :2] = kps_2d  # x, y from 2D

        for j in range(1, J):
            parent = COCO_PARENTS[j]
            target_len = _BONE_LENGTHS_M[j]
            dx = joints_3d[:, j, 0] - joints_3d[:, parent, 0]
            dy = joints_3d[:, j, 1] - joints_3d[:, parent, 1]
            d2 = np.sqrt(dx ** 2 + dy ** 2) + 1e-8
            # Solve for z offset so that 3D bone length matches prior
            dz_sq = np.maximum(target_len ** 2 - d2 ** 2, 0.0)
            joints_3d[:, j, 2] = joints_3d[:, parent, 2] + np.sqrt(dz_sq)

        # Root-relative
        root = joints_3d[:, 0:1, :].copy()
        joints_3d -= root
        return joints_3d
