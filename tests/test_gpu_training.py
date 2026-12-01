"""D062: gradients and training on device tensors match the CPU and stay on the device."""
import pathlib
import subprocess
import sys
from gpu import BACKEND, GPU

if not GPU:
    print("GPU_TRAINING_SKIP: requires a GPU backend")
else:
    source = pathlib.Path(__file__).parent / "regression" / "gpu_training_pass.lana"
    result = subprocess.run([sys.argv[1], "run", str(source)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [BACKEND, BACKEND, BACKEND, "GPU_TRAINING_PASS"], result.stdout
    print("GPU_TRAINING_PASS")
