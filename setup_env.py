#!/usr/bin/env python
"""One-click environment bootstrap for Google Colab / Linux (L20).

Usage:
    python setup_env.py            # full install
    python setup_env.py --check    # verify install only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import shutil


# ── Version pins ──
MMENGINE_VER = "mmengine>=0.10"
MMDET_VER = "mmdet>=3.2"
MMPOSE_VER = "mmpose>=1.3"

# Checkpoint URLs (RTMDet-m for detection, RTMPose-l for 2D pose)
RTMDET_CONFIG = "rtmdet_m_8xb32-300e_coco"
RTMDET_CKPT = (
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
    "rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth"
)

RTMPOSE_CONFIG = "td-hm_ViTPose-large_8xb64-210e_coco-256x192"
RTMPOSE_CKPT = (
    "https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/"
    "coco/td-hm_ViTPose-large_8xb64-210e_coco-256x192-53609f55_20230314.pth"
)


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  >> {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def install_pip_requirements() -> None:
    """Install base pip packages from requirements.txt."""
    print("\n[1/3] Installing pip requirements …")
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"])


def install_openmmlab() -> None:
    """Install OpenMMLab stack via mim."""
    print("\n[2/3] Installing OpenMMLab via mim …")
    mim = shutil.which("mim") or f"{sys.executable} -m mim"
    mim_cmd = mim.split() if isinstance(mim, str) and " " in mim else [mim]

    for pkg in [MMENGINE_VER, MMDET_VER, MMPOSE_VER]:
        _run([*mim_cmd, "install", pkg])


def download_checkpoints() -> None:
    """Pre-download model checkpoints via mim."""
    print("\n[3/3] Downloading model checkpoints …")
    mim_cmd = [sys.executable, "-m", "mim"]
    _run([*mim_cmd, "download", "mmdet", "--config", RTMDET_CONFIG, "--dest", "checkpoints"], check=False)
    _run([*mim_cmd, "download", "mmpose", "--config", RTMPOSE_CONFIG, "--dest", "checkpoints"], check=False)


def verify() -> None:
    """Quick smoke-test: import the three libs and print versions."""
    print("\n── Verification ──")
    for lib in ("mmengine", "mmdet", "mmpose", "torch", "cv2"):
        try:
            mod = __import__(lib)
            ver = getattr(mod, "__version__", "OK")
            print(f"  {lib:12s} {ver}")
        except ImportError:
            print(f"  {lib:12s} NOT INSTALLED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup tennis analysis environment")
    parser.add_argument("--check", action="store_true", help="Only verify existing install")
    args = parser.parse_args()

    if args.check:
        verify()
        return

    install_pip_requirements()
    install_openmmlab()
    download_checkpoints()
    verify()
    print("\nSetup complete.")


if __name__ == "__main__":
    main()
