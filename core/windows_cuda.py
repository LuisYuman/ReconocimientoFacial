"""Windows helpers for CUDA DLL discovery."""

from __future__ import annotations

import os
import sys


def add_torch_cuda_dll_directory() -> None:
    """Expose PyTorch CUDA DLLs to ONNX Runtime on Windows."""
    if sys.platform != "win32":
        return

    try:
        import torch
    except Exception:
        return

    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(lib_dir):
        os.add_dll_directory(lib_dir)

