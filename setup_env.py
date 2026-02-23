#!/usr/bin/env python
"""One-click environment bootstrap for Google Colab / Linux (L20).

Usage:
    python setup_env.py            # full install
    python setup_env.py --check    # verify install only

Handles:
  - Python 3.12 setuptools/pkg_resources breakage
  - Pre-built mmcv wheel selection (auto-detects CUDA & torch)
  - Strict install ordering (setuptools → mmengine → mmcv → mmdet → mmpose)
"""

from __future__ import annotations

import argparse
import os
import re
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
# Detect CUDA / torch versions for mmcv wheel selection
# ──────────────────────────────────────────────────────────────────────────
def _detect_torch_cuda() -> tuple[str, str]:
    """Return (torch_ver, cuda_tag) for the mmcv wheel index URL.

    Examples of returned pairs:
        ("2.4", "cu121"),  ("2.5", "cu124"),  ("2.1", "cu118")
    """
    try:
        out = subprocess.check_output(
            [sys.executable, "-c",
             "import torch; print(torch.__version__); print(torch.version.cuda or 'cpu')"],
            text=True,
        ).strip().splitlines()
        torch_raw = out[0]  # e.g. "2.5.1+cu124"
        cuda_raw = out[1]   # e.g. "12.4" or "cpu"
    except Exception:
        return "2.4", "cu121"  # safe default for recent Colab

    # Torch major.minor
    m = re.match(r"(\d+\.\d+)", torch_raw)
    torch_ver = m.group(1) if m else "2.4"

    # CUDA tag
    if cuda_raw == "cpu":
        cuda_tag = "cpu"
    else:
        cuda_tag = "cu" + cuda_raw.replace(".", "")  # "12.4" → "cu124"

    return torch_ver, cuda_tag


# ──────────────────────────────────────────────────────────────────────────
# Step 0: fix setuptools BEFORE anything else
# ──────────────────────────────────────────────────────────────────────────
def fix_setuptools() -> None:
    """Force-replace setuptools so pkg_resources works on Python 3.12+.

    Python 3.12 removed ``pkgutil.ImpImporter``.  Old setuptools (<70)
    still references it, crashing any tool that does ``import setuptools``.
    We use ``--force-reinstall`` because a plain ``--upgrade`` may no-op
    if pip thinks the constraint is already satisfied.
    """
    if sys.version_info >= (3, 12):
        print("\n[0/5] Force-upgrading setuptools for Python 3.12+ …")
        _pip("install", "--force-reinstall", "--no-cache-dir",
             "setuptools>=75.0", "-q")
    else:
        print("\n[0/5] Python <3.12 — setuptools OK.")


# ──────────────────────────────────────────────────────────────────────────
# Step 1: pip requirements (NO openmim — it re-pulls broken setuptools)
# ──────────────────────────────────────────────────────────────────────────
def install_pip_requirements() -> None:
    print("\n[1/5] Installing pip requirements …")
    _pip("install", "-r", "requirements.txt", "-q")


# ──────────────────────────────────────────────────────────────────────────
# Step 2: OpenMMLab — strict order, pre-built mmcv wheel
# ──────────────────────────────────────────────────────────────────────────
def install_openmmlab() -> None:
    """Install mmengine → mmcv (pre-built) → mmdet → mmpose in order."""
    torch_ver, cuda_tag = _detect_torch_cuda()
    print(f"\n[2/5] Installing OpenMMLab (torch={torch_ver}, cuda={cuda_tag}) …")

    # The wheel index URL pattern:
    # https://download.openmmlab.com/mmcv/dist/{cuda_tag}/torch{torch_ver}/index.html
    mmcv_index = (
        f"https://download.openmmlab.com/mmcv/dist/{cuda_tag}/torch{torch_ver}/index.html"
    )
    print(f"  mmcv wheel index: {mmcv_index}")

    # 2a. mmengine (pure-Python, no build issues)
    _pip("install", "mmengine>=0.10", "-q")

    # 2b. mmcv — MUST use pre-built wheel (C++ extensions)
    #     Try the exact torch version first, fall back to nearby versions
    installed = False
    versions_to_try = [torch_ver]
    major, minor = torch_ver.split(".")
    # Also try adjacent minor versions as fallback
    for delta in [1, -1, 2]:
        alt = f"{major}.{int(minor) + delta}"
        if alt not in versions_to_try:
            versions_to_try.append(alt)

    for tv in versions_to_try:
        idx = f"https://download.openmmlab.com/mmcv/dist/{cuda_tag}/torch{tv}/index.html"
        result = _pip(
            "install", "mmcv>=2.1",
            "-f", idx,
            "--no-cache-dir", "-q",
            check=False,
        )
        if result.returncode == 0:
            installed = True
            break
        print(f"  mmcv wheel not found for torch{tv}/{cuda_tag}, trying next …")

    if not installed:
        print("  ⚠ Pre-built mmcv wheel not found. Trying source build …")
        _pip("install", "mmcv>=2.1", "--no-cache-dir", "-q", check=False)

    # 2c. mmdet (depends on mmengine + mmcv)
    _pip("install", "mmdet>=3.2", "--no-cache-dir", "-q")

    # 2d. mmpose (depends on mmengine + mmcv + mmdet)
    _pip("install", "mmpose>=1.3", "--no-cache-dir", "-q")


# ──────────────────────────────────────────────────────────────────────────
# Step 3: download checkpoints
# ──────────────────────────────────────────────────────────────────────────
def download_checkpoints() -> None:
    print("\n[3/5] Downloading model checkpoints …")
    os.makedirs("checkpoints", exist_ok=True)
    for name, info in CHECKPOINTS.items():
        dest = os.path.join("checkpoints", info["filename"])
        if os.path.isfile(dest):
            print(f"  {name} already present, skipping.")
            continue
        print(f"  Downloading {name} …")
        _run(["wget", "-q", "--show-progress", "-O", dest, info["url"]], check=False)


# ──────────────────────────────────────────────────────────────────────────
# Step 4: download RTMPose / RTMDet configs from installed packages
# ──────────────────────────────────────────────────────────────────────────
def ensure_configs() -> None:
    """Verify that config files are reachable inside installed packages."""
    print("\n[4/5] Checking model configs …")
    script = (
        "from mmengine.utils.package_utils import get_installed_path; "
        "import pathlib; "
        "for pkg in ['mmdet','mmpose']: "
        "  p = pathlib.Path(get_installed_path(pkg)) / '.mim' / 'configs'; "
        "  n = len(list(p.rglob('*.py'))) if p.exists() else 0; "
        "  print(f'  {pkg}: {n} configs under {p}')"
    )
    _run([sys.executable, "-c", script], check=False)


# ──────────────────────────────────────────────────────────────────────────
# Step 5: verify (runs in subprocess to avoid stale in-process modules)
# ──────────────────────────────────────────────────────────────────────────
def verify() -> None:
    print("\n[5/5] Verification")
    print("-" * 44)

    # Run version checks in a clean subprocess (avoids stale cached imports)
    script = (
        "libs = ['setuptools','mmengine','mmcv','mmdet','mmpose','torch','cv2','numpy']\n"
        "for lib in libs:\n"
        "    try:\n"
        "        mod = __import__(lib)\n"
        "        ver = getattr(mod, '__version__', 'OK')\n"
        "        print(f'  {lib:14s} {ver}')\n"
        "    except Exception as e:\n"
        "        print(f'  {lib:14s} FAILED ({e.__class__.__name__})')\n"
    )
    _run([sys.executable, "-c", script], check=False)

    # Check checkpoints (this is fine in-process)
    for name, info in CHECKPOINTS.items():
        dest = os.path.join("checkpoints", info["filename"])
        status = "present" if os.path.isfile(dest) else "MISSING"
        print(f"  ckpt/{name:10s} {status}")
    print("-" * 44)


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
    ensure_configs()
    verify()
    print("\nSetup complete.")


if __name__ == "__main__":
    main()
