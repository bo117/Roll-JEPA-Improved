"""Install dependencies inside fresh InkStone train/eval containers.

The prepare task's system packages and pip installs do not persist; only /data does.
"""
import importlib.util
import subprocess
import sys

import pipeline_prepare as prep

TRAIN_MODULES = {
    "h5py": "h5py",
    "cv2": "opencv-python-headless",
    "imageio": "imageio",
    "omegaconf": "omegaconf",
    "tqdm": "tqdm",
    "tensorboard": "tensorboard",
}

EVAL_PACKAGES = [
    "h5py", "opencv-python-headless", "imageio", "imageio-ffmpeg", "omegaconf", "tqdm",
    "mujoco==3.3.7", "robosuite==1.4.1", "gym==0.26.2", "bddl==1.0.1",
    "easydict", "cloudpickle", "future", "PyOpenGL==3.1.10", "scipy", "matplotlib",
]


def main():
    mode = sys.argv[1]
    if mode == "train":
        missing = [package for module, package in TRAIN_MODULES.items()
                   if importlib.util.find_spec(module) is None]
        if missing:
            prep.pip_install(missing)
        try:
            import torch.utils.tensorboard  # noqa: F401
        except Exception as exc:
            prep.log("tensorboard unavailable; training will use stdout logs only:", repr(exc))
        prep.log("TRAIN_RUNTIME_READY", "installed=", missing)
        return

    if mode == "eval":
        prep.ensure_gl()
        prep.pip_install(EVAL_PACKAGES)
        if (prep.LIBSRC / "setup.py").is_file():
            r = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q",
                 "--no-deps", "--no-build-isolation", "-e", str(prep.LIBSRC)],
                capture_output=True, text=True,
            )
            prep.log("LIBERO pip rc", r.returncode, r.stderr[-300:] if r.returncode else "")
        prep.log("EVAL_RUNTIME_READY")
        return

    raise SystemExit(f"unknown bootstrap mode: {mode}")


if __name__ == "__main__":
    main()
