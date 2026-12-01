"""D058: whether this machine has the build's GPU backend, and its name as `device(t)` reports it.
Metal on macOS; CUDA elsewhere when the NVIDIA driver is loaded."""
import os
import sys

BACKEND = "metal" if sys.platform == "darwin" else "cuda"
GPU = sys.platform == "darwin" or os.path.exists("/proc/driver/nvidia/version")
