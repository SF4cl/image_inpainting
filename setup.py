#!/usr/bin/env python3
"""Environment setup script for Image Restoration Lab.

Usage:
    python setup.py [--conda | --venv]

This script sets up the Python environment, installs dependencies,
and verifies the installation.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
REQUIREMENTS = PROJECT_ROOT / "image_restoration_lab" / "requirements.txt"
ENV_YML = PROJECT_ROOT / "image_restoration_lab" / "environment.yml"


def run(cmd, **kwargs):
    """Run a command and check its return code."""
    print(f"  \033[36m$ {' '.join(cmd)}\033[0m")
    result = subprocess.run(cmd, cwd=kwargs.pop("cwd", PROJECT_ROOT), **kwargs)
    if result.returncode != 0:
        print(f"\033[31mCommand failed (exit {result.returncode})\033[0m")
        sys.exit(result.returncode)


def setup_conda():
    """Create/update conda environment from environment.yml."""
    env_name = "image-restoration"

    # Check if conda is available
    try:
        subprocess.run(["conda", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\033[31mconda not found. Install Miniconda first: https://docs.conda.io/en/latest/miniconda.html\033[0m")
        sys.exit(1)

    # Check if environment exists
    result = subprocess.run(["conda", "env", "list"], capture_output=True, text=True)
    if env_name in result.stdout:
        print(f"Updating existing conda environment: {env_name}")
        run(["conda", "env", "update", "-f", str(ENV_YML), "--prune"])
    else:
        print(f"Creating conda environment: {env_name}")
        run(["conda", "env", "create", "-f", str(ENV_YML)])

    print(f"\n\033[32mEnvironment '{env_name}' ready.\033[0m")
    print(f"  Activate: conda activate {env_name}")


def setup_venv():
    """Create a venv and install requirements."""
    venv_dir = PROJECT_ROOT / "venv"

    if not venv_dir.exists():
        print("Creating virtual environment...")
        run([sys.executable, "-m", "venv", str(venv_dir)])

    # Determine pip path
    if sys.platform == "win32":
        pip = str(venv_dir / "Scripts" / "pip")
        python = str(venv_dir / "Scripts" / "python")
    else:
        pip = str(venv_dir / "bin" / "pip")
        python = str(venv_dir / "bin" / "python")

    print("Upgrading pip...")
    run([python, "-m", "pip", "install", "--upgrade", "pip"])

    print("Installing dependencies...")
    run([pip, "install", "-r", str(REQUIREMENTS)])

    print(f"\n\033[32mVirtual environment ready.\033[0m")
    if sys.platform == "win32":
        print(f"  Activate: {venv_dir}\\Scripts\\activate")
    else:
        print(f"  Activate: source {venv_dir}/bin/activate")


def verify():
    """Verify the environment is working."""
    checks = [
        ("numpy", "numpy"),
        ("Pillow", "PIL"),
        ("scikit-image", "skimage"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("lpips", "lpips"),
        ("kornia", "kornia"),
        ("albumentations", "albumentations"),
    ]

    print("\nVerifying installation...")
    all_ok = True
    for name, module in checks:
        try:
            __import__(module)
            print(f"  \033[32m✓\033[0m {name}")
        except ImportError:
            print(f"  \033[31m✗\033[0m {name} (not installed)")
            all_ok = False

    if all_ok:
        print(f"\n\033[32mAll dependencies installed successfully.\033[0m")
    else:
        print(f"\n\033[33mSome dependencies are missing. Re-run setup.\033[0m")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Image Restoration Lab - Environment Setup")
    parser.add_argument("--conda", action="store_true", help="Use conda environment")
    parser.add_argument("--venv", action="store_true", help="Use virtualenv (default)")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing environment")
    args = parser.parse_args()

    if args.verify_only:
        verify()
        return

    if args.conda:
        setup_conda()
    else:
        setup_venv()

    verify()


if __name__ == "__main__":
    main()
