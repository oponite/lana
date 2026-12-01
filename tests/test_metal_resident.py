"""Real source-to-Metal smoke check; Linux retains the CPU test suite."""
import pathlib
import subprocess
import sys
import tempfile
from gpu import GPU

if not GPU:
    print("METAL_RESIDENT_SKIP: requires macOS Metal")
else:
    source = pathlib.Path(__file__).parent / "regression" / "metal_resident_chain.lana"
    result = subprocess.run([sys.argv[1], "run", str(source)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[[11], [0]]", result.stdout
    with tempfile.TemporaryDirectory(prefix="lana-metal-rejections-") as directory:
        for name, text, error in [
            ("wrong_capability", source.read_text().replace('capability("gpu")', 'capability("net")'), "LANA_ERR_CAPABILITY"),
            ("unsupported_dtype", source.read_text().replace('"f32"', '"f64"'), "LANA_ERR_UNSUPPORTED_OPERATION"),
        ]:
            fixture = pathlib.Path(directory) / (name + ".lana")
            fixture.write_text(text)
            rejected = subprocess.run([sys.argv[1], "run", str(fixture)], capture_output=True, text=True, timeout=60)
            assert rejected.returncode != 0, name
            assert error in rejected.stderr + rejected.stdout, (name, rejected.stderr)
    revoked = pathlib.Path(__file__).parent / "regression" / "metal_revoked_capability.lana"
    result = subprocess.run([sys.argv[1], "run", str(revoked)], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and "LANA_ERR_CAPABILITY" in result.stderr, result.stderr
    assert result.stdout.split() == ["[[2,", "4],", "[6,", "8]]", "4", "20"], result.stdout
    print("METAL_RESIDENT_PASS")
