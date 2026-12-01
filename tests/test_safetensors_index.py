"""safetensors_index (D050) from Lana source: a valid file's entries match its header and read back
through read_tensor, metadata comes back as strings, and the error contract. Standard library only.
"""
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

CLI = sys.argv[1]
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-safetensors-"))


def safetensors(path, header, data, pad=0):
    raw = json.dumps(header).encode() + b" " * pad
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return 8 + len(raw)


def run(source):
    path = WORK / "program.lana"
    path.write_text(source)
    return subprocess.run([CLI, "run", str(path)], capture_output=True, text=True, timeout=120)


def error(path):
    result = run(f"let x = safetensors_index({json.dumps(str(path))});\n")
    assert result.returncode != 0, result.stdout
    return re.search(r"LANA_ERR_[A-Z_]+", result.stderr).group(0)


# A valid file: three tensors in a gap-free order other than the header's, padding after the
# header, and metadata.
words = [7, 1 << 31, 12345, 4294967295]
halves = [0.5, -2.0, 65504.0]
floats = [1.25, -3.5]
# bf16 bit patterns of 1.0078125, -2 and 0.5 (D057).
brains = [0x3F81, 0xC000, 0x3F00]
data = (struct.pack("<4I", *words) + struct.pack("<3e", *halves) + b"\0" + struct.pack("<2f", *floats)
        + struct.pack("<3H", *brains))
header = {
    "__metadata__": {"format": "lana", "layout": "1"},
    "b.half": {"dtype": "F16", "shape": [3], "data_offsets": [16, 22]},
    "a.words": {"dtype": "U32", "shape": [2, 2], "data_offsets": [0, 16]},
    "c.float": {"dtype": "F32", "shape": [1, 2], "data_offsets": [23, 31]},
    "d.brain": {"dtype": "BF16", "shape": [3], "data_offsets": [31, 37]},
}
good = WORK / "good.safetensors"
start = safetensors(good, header, data, pad=5)
source = (
    f"let index = safetensors_index({json.dumps(str(good))});\n"
    'let names = ["a.words", "b.half", "c.float", "d.brain"];\n'
    "let i = 0;\n"
    "while (i < 4) {\n"
    "    let e = index[names[i]];\n"
    '    print(json_stringify([e[0], e[1], e[2]]));\n'
    f"    print(to_cpu(read_tensor({json.dumps(str(good))}, e[0], e[1], e[2])));\n"
    "    i = i + 1;\n"
    "}\n"
    'print(index["__metadata__"]["format"]);\n'
    "print(array_length(map_keys(index)));\n"
)
result = run(source)
assert result.returncode == 0, result.stderr
lines = result.stdout.splitlines()
expected = [("u32", [2, 2], 0), ("f16", [3], 16), ("f32", [1, 2], 23), ("bf16", [3], 31)]
for i, (dtype, shape, offset) in enumerate(expected):
    assert json.loads(lines[2 * i]) == [dtype, shape, start + offset], lines[2 * i]
assert lines[1] == "[[7, 2147483648], [12345, 4294967295]]", lines[1]
assert lines[3] == "[0.5, -2, 65504]", lines[3]
assert lines[5] == "[[1.25, -3.5]]", lines[5]
assert lines[7] == "[1.0078125, -2, 0.5]", lines[7]
assert lines[8] == "lana" and lines[9] == "5", lines[8:]
print(f"valid file: 4 entries at file offsets from {start}, read back exactly; metadata kept")

# The error contract.
cases = []


def case(label, header, data=b"\0" * 16, code="LANA_ERR_INVALID_PARAMETERS", raw=None):
    path = WORK / f"{len(cases)}.safetensors"
    if raw is not None:
        path.write_bytes(raw)
    else:
        safetensors(path, header, data)
    cases.append((label, path, code))


entry = {"dtype": "U32", "shape": [4], "data_offsets": [0, 16]}
case("shorter than 8 bytes", None, raw=b"\1\0\0")
case("header length past the end", None, raw=struct.pack("<Q", 1000) + b"{}")
case("header not an object", [entry])
case("not JSON", None, raw=struct.pack("<Q", 5) + b"{bad}")
case("not UTF-8", None, raw=struct.pack("<Q", 4) + b'{"\xff"')
case("trailing text", None, raw=struct.pack("<Q", 4) + b"{} x")
case("other dtype", {"t": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}})
case("negative shape", {"t": {"dtype": "U32", "shape": [-4], "data_offsets": [0, 16]}})
case("fractional offset", {"t": {"dtype": "U32", "shape": [4], "data_offsets": [0.5, 16]}})
case("three offsets", {"t": {"dtype": "U32", "shape": [4], "data_offsets": [0, 16, 16]}})
case("missing field", {"t": {"dtype": "U32", "shape": [4]}})
case("byte count mismatch", {"t": {"dtype": "U32", "shape": [3], "data_offsets": [0, 16]}})
case("past the end", {"t": {"dtype": "U32", "shape": [8], "data_offsets": [0, 32]}})
case("begin after end", {"t": {"dtype": "U32", "shape": [0], "data_offsets": [8, 4]}})
case("overlap", {"a": entry, "b": {"dtype": "U32", "shape": [2], "data_offsets": [8, 16]}})
case("repeated name", None, raw=(lambda h: struct.pack("<Q", len(h)) + h + b"\0" * 16)(
    b'{"t": {"dtype": "U32", "shape": [2], "data_offsets": [0, 8]}, '
    b'"t": {"dtype": "U32", "shape": [2], "data_offsets": [8, 16]}}'))
case("non-string metadata", {"__metadata__": {"layout": 1}, "t": entry})
case("missing file", None, code="LANA_ERR_IO", raw=b"")
cases[-1][1].unlink()
for label, path, code in cases:
    got = error(path)
    assert got == code, f"{label}: {got}, expected {code}"
    print(f"{label} -> {got}")
for call, code in [("safetensors_index(3)", "LANA_ERR_TYPE")]:
    result = run(f"let x = {call};\n")
    got = re.search(r"LANA_ERR_[A-Z_]+", result.stderr).group(0)
    assert result.returncode != 0 and got == code, f"{call}: {got}"
    print(f"{call} -> {got}")
print("SAFETENSORS_INDEX_PASS")
