"""InferenceEngine — Top-down detection → 2D pose → 3D lifting pipeline.

Designed for 4K 120 fps tennis broadcast video. Processes one frame at a time
to keep peak VRAM usage low, then batches the 2D results into the temporal
3D lifter.

Typical usage::

    engine = InferenceEngine(device="cuda")
    results = engine.run("match_clip.mp4")
    # results is a list[FrameResult] with per-frame 2D & 3D keypoints
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class FrameResult:
    frame_id: int
    bbox: np.ndarray              # (4,) — x1 y1 x2 y2
    keypoints_2d: np.ndarray      # (17, 2) — pixel coords
    scores_2d: np.ndarray         # (17,)
    keypoints_3d: Optional[np.ndarray] = None  # (17, 3) — root-relative metres


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    total_frames: int


# ---------------------------------------------------------------------------
# InferenceEngine
# ---------------------------------------------------------------------------
class InferenceEngine:
    """End-to-end single-person tennis pose estimation.

    Parameters
    ----------
    det_config / det_checkpoint : RTMDet model files.  If *None* the engine
        tries the default mim-downloaded locations under ``./checkpoints``.
    pose_config / pose_checkpoint : RTMPose model files.
    lifter_checkpoint : Optional VideoPose3D ``.bin`` file for neural 3D lifting.
    device : ``"cuda"`` or ``"cpu"``.
    det_score_thr : minimum detection confidence to keep a person box.
    """

    def __init__(
        self,
        det_config: Optional[str] = None,
        det_checkpoint: Optional[str] = None,
        pose_config: Optional[str] = None,
        pose_checkpoint: Optional[str] = None,
        lifter_checkpoint: Optional[str] = None,
        device: str = "cuda",
        det_score_thr: float = 0.5,
    ):
        self.device = device
        self.det_score_thr = det_score_thr

        # Lazy-imported to keep module importable without mmdet/mmpose installed
        self._det_model = None
        self._pose_model = None
        self._lifter = None

        self._det_cfg = det_config
        self._det_ckpt = det_checkpoint
        self._pose_cfg = pose_config
        self._pose_ckpt = pose_checkpoint
        self._lifter_ckpt = lifter_checkpoint

    # ── lazy init ─────────────────────────────────────────────────────────
    def _ensure_models(self) -> None:
        if self._det_model is not None:
            return
        self._init_detector()
        self._init_pose_estimator()
        self._init_lifter()

    def _init_detector(self) -> None:
        from mmdet.apis import init_detector
        cfg = self._det_cfg or self._find_config("mmdet", "rtmdet_m")
        ckpt = self._det_ckpt or self._find_checkpoint("rtmdet_m")
        logger.info("Loading detector  cfg=%s  ckpt=%s", cfg, ckpt)
        self._det_model = init_detector(cfg, ckpt, device=self.device)

    def _init_pose_estimator(self) -> None:
        from mmpose.apis import init_model as init_pose_model
        cfg = self._pose_cfg or self._find_config("mmpose", "td-hm_ViTPose-large")
        ckpt = self._pose_ckpt or self._find_checkpoint("td-hm_ViTPose-large")
        logger.info("Loading pose model  cfg=%s  ckpt=%s", cfg, ckpt)
        self._pose_model = init_pose_model(cfg, ckpt, device=self.device)

    def _init_lifter(self) -> None:
        from tennis_analysis.lifter import Lifter3D
        self._lifter = Lifter3D(checkpoint=self._lifter_ckpt, device=self.device)

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _find_config(package: str, prefix: str) -> str:
        """Search mim's default config dirs for a matching config file."""
        try:
            import mmengine
            pkg_path = Path(mmengine.utils.package_utils.get_installed_path(package))
        except Exception:
            pkg_path = None

        # Also search a local configs/ directory
        search_dirs = [Path("configs"), Path("checkpoints")]
        if pkg_path is not None:
            search_dirs.insert(0, pkg_path / ".mim" / "configs")

        for d in search_dirs:
            if not d.exists():
                continue
            for p in sorted(d.rglob("*.py")):
                if prefix in p.stem:
                    return str(p)
        raise FileNotFoundError(
            f"Cannot find config matching '{prefix}' for {package}. "
            "Run setup_env.py first or pass explicit paths."
        )

    @staticmethod
    def _find_checkpoint(prefix: str) -> str:
        ckpt_dir = Path("checkpoints")
        if ckpt_dir.exists():
            for p in sorted(ckpt_dir.rglob("*.pth")):
                if prefix.split("_")[0] in p.stem:
                    return str(p)
        raise FileNotFoundError(
            f"Cannot find checkpoint matching '{prefix}' under checkpoints/. "
            "Run setup_env.py first or pass explicit paths."
        )

    # ── single-frame detection ────────────────────────────────────────────
    def _detect(self, img: np.ndarray) -> Optional[np.ndarray]:
        """Return the highest-confidence person bbox (x1,y1,x2,y2) or None."""
        from mmdet.apis import inference_detector

        result = inference_detector(self._det_model, img)
        # mmdet 3.x returns DetDataSample
        pred = result.pred_instances
        # Filter to person class (class 0 in COCO)
        person_mask = pred.labels == 0
        if not person_mask.any():
            return None
        scores = pred.scores[person_mask]
        bboxes = pred.bboxes[person_mask]
        best = scores.argmax()
        if scores[best] < self.det_score_thr:
            return None
        return bboxes[best].cpu().numpy()

    # ── single-frame 2D pose ──────────────────────────────────────────────
    def _estimate_2d(self, img: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (keypoints (17,2), scores (17,)) for the given bbox crop."""
        from mmpose.apis import inference_topdown
        from mmpose.structures import PoseDataSample
        from mmengine.structures import InstanceData

        # Build the bboxes structure expected by mmpose
        inst = InstanceData()
        inst.bboxes = np.array([bbox], dtype=np.float32)
        inst.bbox_scores = np.array([1.0], dtype=np.float32)

        results: list[PoseDataSample] = inference_topdown(
            self._pose_model, img, bboxes=inst.bboxes, bbox_format="xyxy"
        )
        if not results:
            return np.zeros((17, 2), dtype=np.float32), np.zeros(17, dtype=np.float32)

        kps = results[0].pred_instances.keypoints[0]       # (17, 2)
        scores = results[0].pred_instances.keypoint_scores[0]  # (17,)
        return kps.astype(np.float32), scores.astype(np.float32)

    # ── video reader ──────────────────────────────────────────────────────
    @staticmethod
    def _open_video(path: str | Path) -> tuple[cv2.VideoCapture, VideoMeta]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {path}")
        meta = VideoMeta(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS),
            total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        logger.info("Video: %dx%d @ %.1f fps, %d frames", meta.width, meta.height, meta.fps, meta.total_frames)
        return cap, meta

    # ── main entry point ──────────────────────────────────────────────────
    def run(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
        frame_step: int = 1,
    ) -> tuple[list[FrameResult], VideoMeta]:
        """Run the full pipeline on a video.

        Parameters
        ----------
        video_path : path to input video file.
        max_frames : stop after this many *processed* frames (useful for debugging).
        frame_step : process every N-th frame (e.g. 4 → 30 fps from 120 fps).

        Returns
        -------
        (results, meta) where *results* is a list of :class:`FrameResult` and
        *meta* carries video dimensions / fps.
        """
        self._ensure_models()
        cap, meta = self._open_video(video_path)

        results: list[FrameResult] = []
        frame_idx = 0
        processed = 0

        pbar = tqdm(total=meta.total_frames if max_frames is None else max_frames, desc="Frames")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            bbox = self._detect(frame)
            if bbox is None:
                frame_idx += 1
                continue

            kps, scores = self._estimate_2d(frame, bbox)
            results.append(FrameResult(
                frame_id=frame_idx,
                bbox=bbox,
                keypoints_2d=kps,
                scores_2d=scores,
            ))
            processed += 1
            pbar.update(1)
            if max_frames is not None and processed >= max_frames:
                break
            frame_idx += 1

        cap.release()
        pbar.close()

        # ── 3D lifting (batch over all collected frames) ──────────────
        if results:
            self._lift_to_3d(results, meta)

        logger.info("Pipeline finished: %d frames processed, %d with detections", frame_idx, len(results))
        return results, meta

    def _lift_to_3d(self, results: list[FrameResult], meta: VideoMeta) -> None:
        """Run the temporal 3D lifter on all collected 2D keypoints."""
        # Normalise 2D keypoints: centre on image, scale to [-0.5, 0.5]
        kps_stack = np.stack([r.keypoints_2d for r in results], axis=0)  # (T, 17, 2)
        kps_norm = kps_stack.copy()
        kps_norm[:, :, 0] = (kps_norm[:, :, 0] / meta.width) - 0.5
        kps_norm[:, :, 1] = (kps_norm[:, :, 1] / meta.height) - 0.5

        kps_3d = self._lifter.lift(kps_norm)  # (T, 17, 3)
        for i, res in enumerate(results):
            res.keypoints_3d = kps_3d[i]
