#!/usr/bin/env python
"""One-click environment bootstrap for Google Colab / Linux (L20).

Usage:
    python setup_env.py            # full install
    python setup_env.py --check    # verify install only

Handles the Python 3.12 setuptools/pkg_resources breakage that affects
openmim and many OpenMMLab packages.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

# ── Checkpoint direct-download URLs ──
CHECKPOINTS = {
    "rtmdet_m": {
        "url": (
            "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
            "rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth"
        ),
        "filename": "rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth",
    },
    "rtmpose_l": {
        "url": (
            "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
            "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth"
        ),
        "filename": "rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth",
    },
}


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    """Run a shell command, printing it first."""
    print(f"  >> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def _pip(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return _run([sys.executable, "-m", "pip", *args], check=check)


# ──────────────────────────────────────────────────────────────────────────
# Step 0: fix setuptools for Python ≥ 3.12
# ──────────────────────────────────────────────────────────────────────────
def fix_setuptools() -> None:
    """Upgrade setuptools so pkg_resources works on Python 3.12+.

    Python 3.12 removed ``pkgutil.ImpImporter``.  Old setuptools (<70)
    still references it through ``pkg_resources``, which crashes any tool
    that does ``import setuptools`` — including openmim.
    """
    if sys.version_info >= (3, 12):
        print("\n[0/4] Upgrading setuptools for Python 3.12+ compatibility …")
        _pip("install", "--upgrade", "setuptools>=70.0", "-q")
    else:
        print("\n[0/4] Python <3.12 — setuptools OK, skipping upgrade.")


# ──────────────────────────────────────────────────────────────────────────
# Step 1: pip requirements
# ──────────────────────────────────────────────────────────────────────────
def install_pip_requirements() -> None:
    print("\n[1/4] Installing pip requirements …")
    _pip("install", "-r", "requirements.txt", "-q")


# ──────────────────────────────────────────────────────────────────────────
# Step 2: OpenMMLab via mim (with pip fallback)
# ──────────────────────────────────────────────────────────────────────────
def install_openmmlab() -> None:
    print("\n[2/4] Installing OpenMMLab packages …")
    packages = ["mmengine>=0.10", "mmcv>=2.1", "mmdet>=3.2", "mmpose>=1.3"]

    # Try mim first — it handles config/model registry integration
    try:
        _run([sys.executable, "-m", "mim", "install", "--no-cache-dir", packages[0]])
        for pkg in packages[1:]:
            _run([sys.executable, "-m", "mim", "install", "--no-cache-dir", pkg])
        return
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  ⚠  mim install failed — falling back to direct pip install …")

    # Fallback: install from PyPI + OpenMMLab index
    for pkg in packages:
        _pip(
            "install", pkg,
            "-f", "https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html",
            "-q",
            check=False,
        )


# ──────────────────────────────────────────────────────────────────────────
# Step 3: download checkpoints
# ──────────────────────────────────────────────────────────────────────────
def download_checkpoints() -> None:
    print("\n[3/4] Downloading model checkpoints …")
    os.makedirs("checkpoints", exist_ok=True)
    for name, info in CHECKPOINTS.items():
        dest = os.path.join("checkpoints", info["filename"])
        if os.path.isfile(dest):
            print(f"  ✓ {name} already exists, skipping.")
            continue
        print(f"  Downloading {name} …")
        _run(["wget", "-q", "--show-progress", "-O", dest, info["url"]], check=False)


# ──────────────────────────────────────────────────────────────────────────
# Step 4: verify
# ──────────────────────────────────────────────────────────────────────────
def verify() -> None:
    print("\n[4/4] Verification")
    print("─" * 40)
    for lib in ("setuptools", "mmengine", "mmcv", "mmdet", "mmpose", "torch", "cv2", "numpy"):
        try:
            mod = __import__(lib)
            ver = getattr(mod, "__version__", "OK")
            print(f"  {lib:14s} {ver}")
        except ImportError:
            print(f"  {lib:14s} ✗ NOT INSTALLED")
    # Check checkpoints
    for name, info in CHECKPOINTS.items():
        dest = os.path.join("checkpoints", info["filename"])
        status = "✓" if os.path.isfile(dest) else "✗ MISSING"
        print(f"  ckpt/{name:10s} {status}")
    print("─" * 40)


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup tennis analysis environment")
    parser.add_argument("--check", action="store_true", help="Only verify existing install")
    args = parser.parse_args()

    if args.check:
        verify()
        return

    fix_setuptools()
    install_pip_requirements()
    install_openmmlab()
    download_checkpoints()
    verify()
    print("\n✓ Setup complete.")


if __name__ == "__main__":
    main()
