"""D062: gradients and training on device tensors match the CPU and stay on the device."""
import pathlib
import subprocess
import sys
import tempfile
from gpu import BACKEND, GPU

if not GPU:
    print("GPU_TRAINING_SKIP: requires a GPU backend")
else:
    source = pathlib.Path(__file__).parent / "regression" / "gpu_training_pass.lana"
    result = subprocess.run([sys.argv[1], "run", str(source)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [BACKEND, BACKEND, BACKEND, "GPU_TRAINING_PASS"], result.stdout
    # D063: a non-finite device gradient (sqrt at 0) fails without a partial result.
    with tempfile.TemporaryDirectory(prefix="lana-gpu-nonfinite-") as directory:
        head = 'let gpu = grant(capability("gpu"), "use");\nlet w = to_device(tensor([0.0, 4.0], dtype: "f32"), "gpu", gpu);\n'
        for name, body in [
            ("grad", 'fn f(w) { return sum(sqrt(w)); }\nprint(grad(f, w));\n'),
            ("train", 'fn model(p, x) { return sum(sqrt(p) * x); }\nfn loss(y, t) { return (y - t) * (y - t); }\n'
                      'let token = grant(capability("train"), "use");\n'
                      'let data = [[to_device(tensor([1.0, 1.0], dtype: "f32"), "gpu", gpu), 3.0]];\n'
                      'print(train(model, data, loss, sgd(0.1), w, 1, 1));\n'),
        ]:
            program = pathlib.Path(directory) / (name + ".lana")
            program.write_text(head + body)
            failed = subprocess.run([sys.argv[1], "run", str(program)], capture_output=True, text=True, timeout=60)
            assert failed.returncode != 0 and "LANA_ERR_INVALID_PARAMETERS" in failed.stderr, (name, failed.stderr)
            assert failed.stdout == "", (name, failed.stdout)
    print("GPU_TRAINING_PASS")
