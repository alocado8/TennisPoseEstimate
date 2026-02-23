"""CourtTransformer — map pixel / 3D skeleton coordinates to the real-world
tennis-court coordinate system.

Coordinate convention (ITF standard singles court):
  - Origin: **baseline centre mark** (bottom baseline, mid-point).
  - +X  → towards the right sideline (when facing the net).
  - +Y  → towards the net / far baseline.
  - +Z  → upward (away from the ground).
  - Units: **metres**.

Court dimensions (singles):
  - Length  = 23.77 m  (baseline to baseline)
  - Width   = 8.23 m   (sideline to sideline)
  - Service line at 6.40 m from net; net at 11.885 m from each baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── ITF standard court geometry (metres) ──
COURT_LENGTH = 23.77
COURT_WIDTH = 8.23  # singles
HALF_WIDTH = COURT_WIDTH / 2
NET_Y = COURT_LENGTH / 2  # 11.885 m

# Default world positions of the four court corners (in the court frame).
# Order: bottom-left, bottom-right, top-right, top-left  (as seen from camera
# behind the near baseline).
DEFAULT_COURT_CORNERS_WORLD = np.array(
    [
        [-HALF_WIDTH, 0.0],           # near-left  (baseline)
        [HALF_WIDTH, 0.0],            # near-right (baseline)
        [HALF_WIDTH, COURT_LENGTH],   # far-right
        [-HALF_WIDTH, COURT_LENGTH],  # far-left
    ],
    dtype=np.float64,
)


@dataclass
class CourtCalibration:
    """Stores the homography and rigid-body transform produced by calibration."""
    H: np.ndarray                 # 3×3 pixel → court homography
    R: Optional[np.ndarray]       # 3×3 rotation (world → court)
    t: Optional[np.ndarray]       # (3,) translation (world → court)
    pixel_corners: np.ndarray     # (4, 2) pixel coords used for calibration
    world_corners: np.ndarray     # (4, 2) court coords used for calibration
    reprojection_error: float     # pixels


class CourtTransformer:
    """Transform pixel / 3D coordinates into the tennis-court frame.

    Parameters
    ----------
    pixel_corners : (4, 2) array of the four court corners **in pixel coords**,
        ordered bottom-left → bottom-right → top-right → top-left.
    world_corners : (4, 2) override for world positions (default = ITF singles).
    """

    def __init__(
        self,
        pixel_corners: Sequence | np.ndarray,
        world_corners: Optional[Sequence | np.ndarray] = None,
    ):
        self.pixel_corners = np.asarray(pixel_corners, dtype=np.float64).reshape(4, 2)
        self.world_corners = (
            np.asarray(world_corners, dtype=np.float64).reshape(4, 2)
            if world_corners is not None
            else DEFAULT_COURT_CORNERS_WORLD.copy()
        )
        self.calibration = self._calibrate()

    # ── calibration ───────────────────────────────────────────────────────
    def _calibrate(self) -> CourtCalibration:
        """Compute the homography from pixel to world court coordinates."""
        H, mask = cv2.findHomography(
            self.pixel_corners, self.world_corners, method=0  # exact 4-point
        )
        if H is None:
            raise ValueError("Homography computation failed — check corner coordinates.")

        # Reprojection error
        projected = cv2.perspectiveTransform(
            self.pixel_corners.reshape(1, -1, 2), H
        ).reshape(-1, 2)
        err = float(np.sqrt(np.mean((projected - self.world_corners) ** 2)))
        logger.info("Court homography computed. Reprojection error: %.4f m", err)

        # For 3D→court we also store a rigid transform.
        # We derive R, t from the homography assuming Z_world = 0 plane.
        R, t = self._decompose_rigid(H)

        return CourtCalibration(
            H=H, R=R, t=t,
            pixel_corners=self.pixel_corners,
            world_corners=self.world_corners,
            reprojection_error=err,
        )

    @staticmethod
    def _decompose_rigid(H: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Best-effort rigid decomposition of H.

        For a planar homography mapping ground-plane pixels → metres, we can
        extract a 2D rotation + translation.  This is used by
        ``transform_skeleton_3d`` to rotate 3D joints consistently.
        """
        try:
            # Normalise so that H[2,2] == 1
            H = H / H[2, 2]
            # 2D rotation angle from the upper-left 2×2 block
            cos_a = (H[0, 0] + H[1, 1]) / 2
            sin_a = (H[1, 0] - H[0, 1]) / 2
            angle = np.arctan2(sin_a, cos_a)
            R3 = np.array([
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ], dtype=np.float64)
            t3 = np.array([H[0, 2], H[1, 2], 0.0], dtype=np.float64)
            return R3, t3
        except Exception:
            return None, None

    # ── public: 2D pixel → court XY ──────────────────────────────────────
    def pixel_to_world(
        self,
        points: np.ndarray,
        homography_matrix: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Project 2D pixel points onto the court ground plane.

        Parameters
        ----------
        points : (N, 2) pixel coordinates.
        homography_matrix : override homography; uses calibrated one by default.

        Returns
        -------
        (N, 2) court-frame XY coordinates in metres.
        """
        H = homography_matrix if homography_matrix is not None else self.calibration.H
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, H)
        return out.reshape(-1, 2)

    # ── public: 3D skeleton → court frame ─────────────────────────────────
    def transform_skeleton_3d(
        self,
        joints_3d: np.ndarray,
        root_pixel: np.ndarray,
    ) -> np.ndarray:
        """Place a root-relative 3D skeleton into the court coordinate frame.

        Steps:
          1. Map the root (hip) pixel position onto the court ground → (cx, cy).
          2. Rotate the skeleton by the court rotation so +Y aligns with the
             court's +Y (towards the net).
          3. Translate so the root sits at (cx, cy, 0).

        Parameters
        ----------
        joints_3d : (17, 3) root-relative 3D keypoints in metres.
        root_pixel : (2,) pixel coordinate of the skeleton root (hip midpoint).

        Returns
        -------
        (17, 3) joints in the court coordinate frame.
        """
        # Step 1: ground position
        court_xy = self.pixel_to_world(root_pixel.reshape(1, 2))[0]  # (2,)

        # Step 2: rotate skeleton
        R = self.calibration.R
        if R is not None:
            rotated = (R @ joints_3d.T).T  # (17, 3)
        else:
            rotated = joints_3d.copy()

        # Step 3: translate root to court position
        rotated[:, 0] += court_xy[0]
        rotated[:, 1] += court_xy[1]
        # Z stays root-relative (ground level = 0 at root)

        return rotated
