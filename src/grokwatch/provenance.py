"""Environment, hashes and seeds recorded with every session."""
from __future__ import annotations

import hashlib
import os
import platform
import random
import subprocess
import sys

import numpy as np


def seed_everything(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch(deterministic: bool = True):
    """Strict FP32 (no TF32) and deterministic kernels where PyTorch provides them."""
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def no_power_throttling() -> bool:
    """On Windows, opt this process out of power throttling (EcoQoS), which otherwise parks a background process on
    slow cores at low clock. Affects only this process; no-op elsewhere."""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    s = State(1, 0x1 | 0x4, 0)   # execution speed and timer resolution: not throttled
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))


def device(choice: str = "auto"):
    import torch

    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def environment(dev) -> dict:
    import scipy
    import torch

    env = {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
           "machine": platform.machine(), "cpu_count": os.cpu_count(), "torch": torch.__version__,
           "numpy": np.__version__, "scipy": scipy.__version__, "device": str(dev), "cuda": torch.version.cuda,
           "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    try:
        import psutil

        env["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        env["ram_gb"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 2 ** 30, 2), cudnn=torch.backends.cudnn.version())
    return env


def git_commit(path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
