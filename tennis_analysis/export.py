"""Data refinement & JSON export.

Produces a compact ``tennis_data.json`` with the schema::

    {
      "meta": { "fps": 120.0, "width": 3840, "height": 2160, "n_frames": 1234 },
      "frames": [
        {
          "fid": 0,
          "court_xy": [1.23, 4.56],
          "j3d": [[x,y,z], ...]   // 17 joints, root-relative, metres, 3 decimals
        },
        ...
      ]
    }

Target file size: < 1 MB  (achieved by rounding to 3 decimals and omitting
low-confidence frames).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from tennis_analysis.engine import FrameResult, VideoMeta
from tennis_analysis.court import CourtTransformer

logger = logging.getLogger(__name__)

# 3 decimal places → sub-millimetre precision, keeps file small
_PRECISION = 3


def _round_list(arr: np.ndarray) -> list:
    """Convert ndarray to nested Python list rounded to _PRECISION."""
    return np.round(arr, _PRECISION).tolist()


def refine_results(
    results: Sequence[FrameResult],
    court: CourtTransformer,
    min_score: float = 0.3,
) -> list[dict]:
    """Filter and transform raw pipeline results into export-ready dicts.

    Parameters
    ----------
    results : per-frame pipeline output (must already contain 3D keypoints).
    court : calibrated :class:`CourtTransformer`.
    min_score : drop frames where the *mean* 2D keypoint score is below this.

    Returns
    -------
    list of dicts ready for JSON serialisation.
    """
    frames: list[dict] = []
    for r in results:
        if r.keypoints_3d is None:
            continue
        if r.scores_2d.mean() < min_score:
            continue

        # Root pixel = midpoint of left-hip (11) and right-hip (12) in COCO-17
        root_px = (r.keypoints_2d[11] + r.keypoints_2d[12]) / 2.0
        court_xy = court.pixel_to_world(root_px.reshape(1, 2))[0]

        # Place skeleton in court frame
        j3d_court = court.transform_skeleton_3d(r.keypoints_3d, root_px)

        # Make root-relative again (for compactness — court_xy gives absolute pos)
        j3d_rel = j3d_court - j3d_court[0:1, :]

        frames.append({
            "fid": int(r.frame_id),
            "court_xy": _round_list(court_xy),
            "j3d": _round_list(j3d_rel),
        })

    return frames


def export_to_json(
    results: Sequence[FrameResult],
    meta: VideoMeta,
    court: CourtTransformer,
    output_path: str | Path = "tennis_data.json",
    min_score: float = 0.3,
) -> Path:
    """Full export pipeline: refine → serialise → write.

    Returns the output path so callers can report file size.
    """
    frames = refine_results(results, court, min_score=min_score)

    payload = {
        "meta": {
            "fps": round(meta.fps, 2),
            "width": meta.width,
            "height": meta.height,
            "n_frames": len(frames),
        },
        "frames": frames,
    }

    out = Path(output_path)
    with open(out, "w") as f:
        json.dump(payload, f, separators=(",", ":"))  # compact

    size_kb = out.stat().st_size / 1024
    logger.info("Exported %d frames → %s (%.1f KB)", len(frames), out, size_kb)
    if size_kb > 1024:
        logger.warning(
            "Output exceeds 1 MB target (%.1f KB). Consider increasing frame_step "
            "or min_score to reduce volume.",
            size_kb,
        )
    return out
