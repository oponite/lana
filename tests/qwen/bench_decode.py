"""Decode and prefill speed of the pinned Qwen3-30B-A3B GPTQ-Int4 model on Metal, all weights
resident (batch 11, unit 7). Not part of tests/cases.json: it needs the converted 15.6 GB copy
(`python3 tests/qwen/checkpoint.py`). Machine-local evidence, not conformance.

Usage: python3 tests/qwen/bench_decode.py <lana-cli> [decode-tokens, default 32] [--stream E]
       [--prompt "word word ..."]

With --stream E, each layer streams its experts through a cache of E experts (D047) instead of
holding all 128, and the stats include the cache totals per decode token. Before each streamed run
the layer files are evicted from the macOS file cache, so misses read the SSD, not memory. --prompt
takes tokenizer vocabulary entries separated by spaces (default "The Ġcapital Ġof ĠFrance Ġis").

Two runs with --stats: one generates 1 token, the other 1 + N. Each warms up with one untimed
generation, then times a 1-token generation (prefill of the 5-token prompt plus one logits row)
and a (1 + N)-token one; decode time per token is their difference over N. The stats difference
over N gives dispatches and device waits per decode token.
"""
import ctypes
import json
import mmap
import os
import pathlib
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import checkpoint  # noqa: E402

ARGS = sys.argv[1:]
STREAM = 0
if "--stream" in ARGS:
    at = ARGS.index("--stream")
    STREAM = int(ARGS[at + 1])
    del ARGS[at:at + 2]
WORDS = ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
if "--prompt" in ARGS:
    at = ARGS.index("--prompt")
    WORDS = ARGS[at + 1].split(" ")
    del ARGS[at:at + 2]
CLI = ARGS[0]
N = int(ARGS[1]) if len(ARGS) > 1 else 32
ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
WORK = pathlib.Path(tempfile.mkdtemp(prefix="lana-qwen-bench-"))
LAYERS = 48
PROMPT, _, _ = checkpoint.prompt_ids(WORDS)
CONFIG = {"heads": 32, "kv_heads": 4, "head_dim": 128, "rope_base": 1000000,
          "capacity": len(PROMPT) + N + 1, "top_k": 8}
DIR = checkpoint.STACKED
FILES = {"layers": [[str(DIR / f"layer{l}.bin"), str(DIR / f"layer{l}.json")] for l in range(LAYERS)],
         "model": [str(DIR / "model.bin"), str(DIR / "model.json")]}


def program(max_new):
    source = (ROOT / "tests/qwen/qwen_layer.lana").read_text() + (ROOT / "tests/qwen/qwen_model.lana").read_text()
    return source + (
        'let token = grant(capability("gpu"), "use");\n'
        'let dev = "metal";\n'
        f"let files = result_value(json_parse({json.dumps(json.dumps(FILES))}));\n"
        "let layers = [];\n"
        "let l = 0;\n"
        'while (l < array_length(files["layers"])) { '
        f'array_push(layers, qwen_load_layer(files["layers"][l], dev, token, {STREAM})); '
        "l = l + 1; }\n"
        'let m = qwen_load_layer(files["model"], dev, token, 0);\n'
        f"let c = result_value(json_parse({json.dumps(json.dumps(CONFIG))}));\n"
        f"let prompt = {json.dumps(PROMPT)};\n"
        "qwen_generate(prompt, 1, [], layers, m, c, dev, token);\n"
        "let t0 = now();\n"
        "let one = qwen_generate(prompt, 1, [], layers, m, c, dev, token);\n"
        "let t1 = now();\n"
        f"let many = qwen_generate(prompt, {max_new}, [], layers, m, c, dev, token);\n"
        "let t2 = now();\n"
        'print(format("TIMES {} {}", t1 - t0, t2 - t1));\n'
        "print(many[0]);\n"
    )


def evict(path):
    """Drops a file's pages from the macOS file cache (msync with MS_INVALIDATE on a mapping)."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_long]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        assert addr not in (None, ctypes.c_void_p(-1).value), "mmap failed"
        assert libc.msync(addr, size, 2) == 0, "msync failed"  # MS_INVALIDATE
        libc.munmap(addr, size)
    finally:
        os.close(fd)


def run(max_new):
    if STREAM:
        for layer in FILES["layers"]:
            evict(layer[0])
    (WORK / "bench.lana").write_text(program(max_new))
    # Streamed: the non-expert weights (1.73 GB), the caches, and 512 MiB to spare.
    limit = 1650 + 512 + -(-STREAM * 48 * 2433024 // (1 << 20)) if STREAM else 17408
    result = subprocess.run([CLI, "run", str(WORK / "bench.lana"), "--memory-limit-mib", str(limit), "--stats"],
                            capture_output=True, text=True, timeout=7200)
    assert result.returncode == 0, result.stderr[-1500:]
    one, many = map(float, re.search(r"TIMES (\S+) (\S+)", result.stdout).groups())
    found = json.loads(re.search(r"LANAVM_STATS (\{.*\})", result.stderr).group(1))
    stats = {**found["device"], **{"cache_" + k: v for k, v in found["cache"].items()}}
    return one, many, stats, result.stdout


_, _, base, _ = run(1)
one, many, stats, out = run(1 + N)
decode = (many - one) / N
per_token = {k: (stats[k] - base[k]) / N for k in stats}
held = f"{STREAM} of 128 experts per layer streamed" if STREAM else "all weights resident"
print(f"qwen bench: prompt {len(PROMPT)} tokens, {N} decode tokens, {held}")
print(f"qwen bench: 1-token generation {one:.3f} s (prompt {len(PROMPT) / one:.1f} tokens/s including one logits row)")
print(f"qwen bench: decode {decode * 1000:.1f} ms per token = {1 / decode:.2f} tokens/s")
print(f"qwen bench: per decode token {per_token}")
print(f"qwen bench: tokens {out.splitlines()[-1]}")
