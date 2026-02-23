#!/usr/bin/env python
"""Tennis Pose Analysis — main pipeline script.

Usage examples:

    # Full run on a 4K clip (process every 4th frame → effective 30 fps)
    python run_pipeline.py --video match.mp4 --frame-step 4

    # Quick test (first 100 frames only)
    python run_pipeline.py --video match.mp4 --max-frames 100

    # Specify court corners manually (bottom-left, bottom-right, top-right, top-left)
    python run_pipeline.py --video match.mp4 \\
        --court-pixels 520,980 1400,980 1350,420 570,420

    # Use explicit model paths
    python run_pipeline.py --video match.mp4 \\
        --det-config configs/rtmdet_m.py --det-ckpt checkpoints/rtmdet_m.pth \\
        --pose-config configs/vitpose_l.py --pose-ckpt checkpoints/vitpose_l.pth
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from tennis_analysis.engine import InferenceEngine
from tennis_analysis.court import CourtTransformer
from tennis_analysis.export import export_to_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("tennis_pipeline")


def parse_court_pixels(raw: list[str]) -> np.ndarray:
    """Parse '520,980 1400,980 ...' into (4, 2) array."""
    pts = []
    for tok in raw:
        x, y = tok.split(",")
        pts.append([float(x), float(y)])
    if len(pts) != 4:
        raise ValueError(f"Expected 4 court corner points, got {len(pts)}")
    return np.array(pts, dtype=np.float64)


# Sensible defaults for a typical broadcast 4K frame (approximate).
DEFAULT_COURT_PIXELS = np.array([
    [640, 1080],      # bottom-left
    [1600, 1080],     # bottom-right
    [1480, 540],      # top-right
    [760, 540],       # top-left
], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tennis single-player pose analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--video", required=True, help="Path to input video (4K 120fps recommended)")
    parser.add_argument("--output", default="tennis_data.json", help="Output JSON path")
    parser.add_argument("--frame-step", type=int, default=1, help="Process every N-th frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process (for debugging)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--det-score-thr", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--min-kp-score", type=float, default=0.3, help="Min mean keypoint score to keep frame")

    # Model paths (optional — auto-detected if setup_env.py was run)
    parser.add_argument("--det-config", default=None)
    parser.add_argument("--det-ckpt", default=None)
    parser.add_argument("--pose-config", default=None)
    parser.add_argument("--pose-ckpt", default=None)
    parser.add_argument("--lifter-ckpt", default=None, help="VideoPose3D .bin checkpoint (optional)")

    # Court corners
    parser.add_argument(
        "--court-pixels", nargs=4, default=None, metavar="X,Y",
        help="Four court corner pixel coords: BL BR TR TL (e.g. 520,980 1400,980 1350,420 570,420)",
    )
    args = parser.parse_args()

    # ── 1. Court calibration ──────────────────────────────────────────
    if args.court_pixels is not None:
        px_corners = parse_court_pixels(args.court_pixels)
    else:
        logger.warning(
            "No --court-pixels given; using default approximate corners. "
            "For accurate results, specify the four court corner pixels."
        )
        px_corners = DEFAULT_COURT_PIXELS

    court = CourtTransformer(pixel_corners=px_corners)
    logger.info("Court calibration done (reproj error: %.4f m)", court.calibration.reprojection_error)

    # ── 2. Inference engine ───────────────────────────────────────────
    engine = InferenceEngine(
        det_config=args.det_config,
        det_checkpoint=args.det_ckpt,
        pose_config=args.pose_config,
        pose_checkpoint=args.pose_ckpt,
        lifter_checkpoint=args.lifter_ckpt,
        device=args.device,
        det_score_thr=args.det_score_thr,
    )

    # ── 3. Run pipeline ──────────────────────────────────────────────
    results, meta = engine.run(
        args.video,
        max_frames=args.max_frames,
        frame_step=args.frame_step,
    )

    if not results:
        logger.error("No person detected in any frame. Exiting.")
        sys.exit(1)

    # ── 4. Export ─────────────────────────────────────────────────────
    out_path = export_to_json(
        results, meta, court,
        output_path=args.output,
        min_score=args.min_kp_score,
    )
    logger.info("Done. Output: %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)


if __name__ == "__main__":
    main()
