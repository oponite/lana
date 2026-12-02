"""A narrow loader for one layer of the pinned Qwen3-30B-A3B GPTQ-Int4 checkpoint (batch 9).

Test code outside the backend. It validates the whole safetensors header (dtypes, sizes, byte ranges
inside the payload and non-overlapping), checks one layer's names and shapes against the batch-2 table
and its GPTQ invariants, and downloads only that layer's byte ranges by HTTP range reads. Downloads are
cached in $LANA_GPU_CACHE (default ~/.cache/lana-gpu). `harness_weights` returns the layer under the
names tests/qwen/qwen3_moe.lana uses, with the separate expert tensors stacked into [128, ...] arrays.

The BF16 original is read the same way, one tensor at a time, for the quantization comparison only.
Run directly to validate and download layer 0.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np

GPTQ = "https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/resolve/9b534e4318b7ebc3c961a839f13eb18b1833f441/"
BF16 = "https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/"
CACHE = pathlib.Path(os.environ.get("LANA_GPU_CACHE", pathlib.Path.home() / ".cache/lana-gpu"))
HEADER_BYTES, PAYLOAD_BYTES, TENSORS = 9_080_000, 16_924_176_384, 74_739
H, HEADS, KV, D, E, I, VOCAB = 2048, 32, 4, 128, 128, 768, 151_936
SIZES = {"I32": 4, "F16": 2, "BF16": 2}
NUMPY = {"I32": "<u4", "F16": "<f2", "BF16": "<u2"}  # I32 words are read as u32: only the bits matter


def fetch(url, path, start=None, end=None, cap=8 << 20):
    """Bytes [start, end) of url (the whole file, at most `cap` bytes, without a range), cached at CACHE/path."""
    path = CACHE / path
    size = None if start is None else end - start
    if path.exists() and (size is None or path.stat().st_size == size):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    # --max-filesize refuses a server that ignores the range and starts sending the 16 GB file. It also
    # applies to the redirect's own small body, hence the 1 MiB floor.
    span = [] if size is None else ["-r", f"{start}-{end - 1}"]
    cap = cap if size is None else max(size, 1 << 20)
    subprocess.run(["curl", "-sSfL", "--retry", "3", "--max-filesize", str(cap), *span, "-o", str(part), url],
                   check=True, timeout=1800)
    assert size is None or part.stat().st_size == size, (url, start, end, part.stat().st_size)
    part.rename(path)
    return path


def header(url, name):
    """A safetensors header: (payload offset, entries without __metadata__, metadata)."""
    n = int.from_bytes(fetch(url, f"{name}.len", 0, 8).read_bytes(), "little")
    entries = json.loads(fetch(url, f"{name}.header.json", 8, 8 + n).read_bytes())
    return 8 + n, entries, entries.pop("__metadata__", {})


def check_entries(entries, payload=None):
    """Every entry's byte range matches its dtype and shape, lies inside the payload, and none overlap."""
    spans = []
    for name, e in entries.items():
        start, end = e["data_offsets"]
        assert e["dtype"] in SIZES, (name, e["dtype"])
        assert end - start == int(np.prod(e["shape"], dtype=np.int64)) * SIZES[e["dtype"]], (name, e)
        assert 0 <= start <= end and (payload is None or end <= payload), (name, e)
        spans.append((start, end, name))
    spans.sort()
    for (_, end, name), (start, _, other) in zip(spans, spans[1:]):
        assert end <= start, f"{name} overlaps {other}"


def gptq_header():
    base, entries, meta = header(GPTQ + "model.safetensors", "gptq/model")
    assert base == 8 + HEADER_BYTES and len(entries) == TENSORS, (base, len(entries))
    assert meta.get("gptq_bits") == "4" and meta.get("gptq_group_size") == "128", meta
    assert meta.get("gptq_desc_act") == "False" and meta.get("gptq_checkpoint_format") == "gptq", meta
    check_entries(entries, PAYLOAD_BYTES)
    assert max(e["data_offsets"][1] for e in entries.values()) == PAYLOAD_BYTES, "trailing payload bytes"
    config = json.loads(fetch(GPTQ + "config.json", "gptq/config.json").read_bytes())
    quant = config["quantization_config"]
    assert quant["bits"] == 4 and quant["group_size"] == 128 and quant["sym"] is True, quant
    assert quant["desc_act"] is False, quant
    return base, entries


def linears(layer):
    """Quantized linears of a layer and their (in, out)."""
    p = f"model.layers.{layer}."
    out = {p + "self_attn.q_proj": (H, HEADS * D), p + "self_attn.k_proj": (H, KV * D),
           p + "self_attn.v_proj": (H, KV * D), p + "self_attn.o_proj": (HEADS * D, H)}
    for e in range(E):
        for name, dims in (("gate", (H, I)), ("up", (H, I)), ("down", (I, H))):
            out[f"{p}mlp.experts.{e}.{name}_proj"] = dims
    return out


def expected(layer):
    """The batch-2 table: every tensor of one layer with its dtype and shape."""
    p = f"model.layers.{layer}."
    table = {p + "input_layernorm.weight": ("F16", [H]), p + "post_attention_layernorm.weight": ("F16", [H]),
             p + "self_attn.q_norm.weight": ("F16", [D]), p + "self_attn.k_norm.weight": ("F16", [D]),
             p + "mlp.gate.weight": ("F16", [E, H])}
    for name, (n, m) in linears(layer).items():
        table |= {name + ".qweight": ("I32", [n // 8, m]), name + ".qzeros": ("I32", [n // 128, m // 8]),
                  name + ".scales": ("F16", [n // 128, m]), name + ".g_idx": ("I32", [n])}
    return table


def load_layer(layer=0):
    """One layer's tensors as read-only arrays, validated, downloaded as contiguous runs."""
    base, entries = gptq_header()
    table = expected(layer)
    found = {k: v for k, v in entries.items() if k.startswith(f"model.layers.{layer}.")}
    assert found.keys() == table.keys(), sorted(found.keys() ^ table.keys())[:5]
    for name, (dtype, shape) in table.items():
        assert (found[name]["dtype"], found[name]["shape"]) == (dtype, shape), (name, found[name])
    spans = sorted((e["data_offsets"][0], e["data_offsets"][1], k) for k, e in found.items())
    runs = []  # [start, end, names]: adjacent tensors share one range request
    for start, end, name in spans:
        if runs and runs[-1][1] == start:
            runs[-1][1] = end
            runs[-1][2].append(name)
        else:
            runs.append([start, end, [name]])
    tensors = {}
    for start, end, names in runs:
        path = fetch(GPTQ + "model.safetensors", f"gptq/layer{layer}/{start}-{end}.bin", base + start, base + end)
        for name in names:
            dtype, shape = table[name]
            tensors[name] = np.memmap(path, NUMPY[dtype], "r", found[name]["data_offsets"][0] - start, tuple(shape))
    for name, (n, _) in linears(layer).items():
        assert np.array_equal(tensors[name + ".g_idx"], np.arange(n) // 128), f"{name}: g_idx is not i / 128"
        assert np.all(tensors[name + ".qzeros"] == 0x77777777), f"{name}: qzeros is not the symmetric zero"
    for name, (dtype, _) in table.items():
        if dtype == "F16":
            assert np.isfinite(tensors[name]).all(), f"{name}: non-finite value"
    return tensors


def harness_weights(layer=0):
    """The layer under the names qwen3_moe.lana's layer reads; experts stacked to [128, in/8, out] and [128, in/128, out].
    A converted layer (validated when it was written) is read in place instead of downloaded again."""
    if (STACKED / f"layer{layer}.json").exists():
        return stacked(f"layer{layer}")[1]
    t, p = load_layer(layer), f"model.layers.{layer}."
    w = {"input_norm": t[p + "input_layernorm.weight"], "post_norm": t[p + "post_attention_layernorm.weight"],
         "q_norm": t[p + "self_attn.q_norm.weight"], "k_norm": t[p + "self_attn.k_norm.weight"],
         "router": t[p + "mlp.gate.weight"]}
    for short in ("q_proj", "k_proj", "v_proj", "o_proj"):
        w[short + ".q"], w[short + ".s"] = t[f"{p}self_attn.{short}.qweight"], t[f"{p}self_attn.{short}.scales"]
    for short in ("gate", "up", "down"):
        names = [f"{p}mlp.experts.{e}.{short}_proj" for e in range(E)]
        w[short + ".q"] = np.stack([t[n + ".qweight"] for n in names])
        w[short + ".s"] = np.stack([t[n + ".scales"] for n in names])
    return w


def embedding_rows(ids):
    """f16 rows of model.embed_tokens.weight, one 4,096-byte range read each."""
    base, entries = gptq_header()
    e = entries["model.embed_tokens.weight"]
    assert (e["dtype"], e["shape"]) == ("F16", [VOCAB, H]), e
    row = H * 2
    rows = []
    for i in ids:
        assert 0 <= i < VOCAB, i
        start = base + e["data_offsets"][0] + i * row
        rows.append(np.fromfile(fetch(GPTQ + "model.safetensors", f"gptq/embed/{i}.bin", start, start + row), "<f2"))
    return np.stack(rows)


_bf16 = {}


def bf16(name, shape):
    """One tensor of the BF16 original as f64, fetched by its own range read."""
    if "index" not in _bf16:
        _bf16["index"] = json.loads(fetch(BF16 + "model.safetensors.index.json", "bf16/index.json").read_bytes())
    shard = _bf16["index"]["weight_map"][name]
    if shard not in _bf16:
        _bf16[shard] = header(BF16 + shard, f"bf16/{shard}")[:2]
        check_entries(_bf16[shard][1])
    base, entries = _bf16[shard]
    e = entries[name]
    assert (e["dtype"], e["shape"]) == ("BF16", list(shape)), (name, e)
    start, end = e["data_offsets"]
    words = np.fromfile(fetch(BF16 + shard, f"bf16/{name}.bin", base + start, base + end), "<u2")
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(shape)


STACKED = CACHE / "stacked"
LANA_DTYPE = {"<f2": "f16", "<u4": "u32"}


def stacked(name, directory=STACKED):
    """A converted file: its index {name: [dtype, shape, offset]} and read-only arrays over it."""
    index = json.loads((directory / f"{name}.json").read_text())
    return index, over(directory / f"{name}.bin", index)


def over(path, index):
    return {k: np.memmap(path, {"f16": "<f2", "u32": "<u4"}[d], "r", offset, tuple(shape))
            for k, (d, shape, offset) in index.items()}


def write_stacked(name, arrays, directory=STACKED):
    """Arrays as one raw little-endian file plus an index for read_tensor. The file is read back bit for
    bit before the index is renamed into place, so the index marks a complete conversion."""
    directory.mkdir(parents=True, exist_ok=True)
    index, offset, part = {}, 0, directory / f"{name}.bin.part"
    with open(part, "wb") as f:
        for key, a in arrays.items():
            index[key] = [LANA_DTYPE[a.dtype.str], list(a.shape), offset]
            data = np.ascontiguousarray(a).tobytes()
            f.write(data)
            offset += len(data)
    part.rename(directory / f"{name}.bin")
    (directory / f"{name}.json.part").write_text(json.dumps(index))
    loaded = over(directory / f"{name}.bin", index)
    for key, a in arrays.items():
        assert loaded[key].tobytes() == np.ascontiguousarray(a).tobytes(), f"{name}: {key} reads back differently"
    (directory / f"{name}.json.part").rename(directory / f"{name}.json")


def prompt_ids(words):
    """Token ids by direct lookup in the pinned tokenizer.json vocabulary (one entry per word, with
    BPE's leading-space marker), not a tokenizer; plus the two end-of-text ids, checked by content."""
    tok = json.loads(fetch(GPTQ + "tokenizer.json", "gptq/tokenizer.json", cap=32 << 20).read_bytes())
    vocab = tok["model"]["vocab"]
    added = {t["content"]: t["id"] for t in tok["added_tokens"]}
    stops = [added["<|endoftext|>"], added["<|im_end|>"]]
    assert stops == [151643, 151645], stops
    return [vocab[w] for w in words], stops, vocab


def model_arrays():
    """Embedding, lm_head and final norm, each by its own range read, validated."""
    base, entries = gptq_header()
    out = {}
    for key, name, shape in (("embed", "model.embed_tokens.weight", [VOCAB, H]),
                             ("lm_head", "lm_head.weight", [VOCAB, H]), ("norm", "model.norm.weight", [H])):
        e = entries[name]
        assert (e["dtype"], e["shape"]) == ("F16", shape), (name, e)
        start, end = e["data_offsets"]
        path = fetch(GPTQ + "model.safetensors", f"gptq/{name}.bin", base + start, base + end)
        out[key] = np.memmap(path, "<f2", "r", 0, tuple(shape))
        assert np.isfinite(out[key]).all(), f"{name}: non-finite value"
    return out


def convert(layers=48):
    """Every layer, then the model tensors: download, validate, write the stacked file, read it back,
    then delete the raw ranges (choice A). Resumable: a layer with an index is skipped."""
    for layer in range(layers):
        if not (STACKED / f"layer{layer}.json").exists():
            write_stacked(f"layer{layer}", harness_weights(layer))
            shutil.rmtree(CACHE / "gptq" / f"layer{layer}")
        print(f"layer {layer} converted", flush=True)
    if not (STACKED / "model.json").exists():
        write_stacked("model", model_arrays())
        for name in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
            (CACHE / "gptq" / f"{name}.bin").unlink()
    print("model tensors converted", flush=True)
    size = sum(f.stat().st_size for f in STACKED.iterdir())
    print(f"stacked: {size} bytes in {STACKED}; raw cache left: "
          f"{sum(f.stat().st_size for f in (CACHE / 'gptq').rglob('*') if f.is_file())} bytes")


LANA = CACHE / "lana" / "model.safetensors"
EXPERT_PARTS = [("gate.q", "gate.qweight"), ("gate.s", "gate.scales"), ("up.q", "up.qweight"),
                ("up.s", "up.scales"), ("down.q", "down.qweight"), ("down.s", "down.scales")]
SAFE_DTYPE = {"f16": "F16", "u32": "U32"}


def layout(layers, model):
    """The Lana-layout header (D050): per layer its non-expert tensors, then each expert's six tensors
    adjacent; then the model tensors. `layers` holds each layer's {stacked name: (dtype, shape)},
    experts stacked [E, ...]; `model` {name: (dtype, shape)}. Returns {name: (source, stacked name,
    expert or None)} in data order and the header."""
    plan, header, offset = {}, {"__metadata__": {"format": "lana", "layout": "1"}}, 0

    def add(name, source, key, expert, dtype, shape):
        nonlocal offset
        size = int(np.prod(shape)) * (2 if dtype == "f16" else 4)
        header[name] = {"dtype": SAFE_DTYPE[dtype], "shape": list(shape), "data_offsets": [offset, offset + size]}
        plan[name] = (source, key, expert)
        offset += size

    stacked_names = dict(EXPERT_PARTS)
    for layer, tensors in enumerate(layers):
        for key, (dtype, shape) in tensors.items():
            if key not in stacked_names:
                add(f"model.layers.{layer}.{key}", f"layer{layer}", key, None, dtype, shape)
        for expert in range(tensors["gate.q"][1][0]):
            for key, part in EXPERT_PARTS:
                dtype, shape = tensors[key]
                add(f"model.layers.{layer}.mlp.experts.{expert}.{part}", f"layer{layer}", key, expert,
                    dtype, shape[1:])
    for key, (dtype, shape) in model.items():
        add(f"model.{key}", "model", key, None, dtype, shape)
    return plan, header


def lana_layout(layers=48):
    """layout() from the stacked indexes on disk."""
    meta = lambda name: {k: (d, s) for k, (d, s, _) in json.loads((STACKED / f"{name}.json").read_text()).items()}
    plan, header = layout([meta(f"layer{l}") for l in range(layers)], meta("model"))
    header["__metadata__"]["model"] = "Qwen3-30B-A3B-GPTQ-Int4"
    return plan, header


def header_bytes(header):
    """The 8-byte length and the header, padded so the data starts 8-byte aligned; and that start."""
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 8)
    return np.uint64(len(raw)).tobytes() + raw, 8 + len(raw)


def write_lana(layers, model, path):
    """In-memory layers ({stacked name: array}, experts stacked) and model tensors as one Lana-layout
    file (D050), for the synthetic tests."""
    meta = lambda arrays: {k: (LANA_DTYPE[a.dtype.str], a.shape) for k, a in arrays.items()}
    plan, header = layout([meta(w) for w in layers], meta(model))
    head, start = header_bytes(header)
    sources = {f"layer{l}": w for l, w in enumerate(layers)} | {"model": model}
    with open(path, "wb") as f:
        f.write(head)
        for name, (source, key, expert) in plan.items():
            a = sources[source][key]
            f.write(np.ascontiguousarray(a if expert is None else a[expert]).tobytes())
    return path


class ExpertStack:
    """One stacked-name expert tensor over a Lana-layout file: `[e]` is expert e's array."""

    def __init__(self, parts):
        self.parts = parts
        self.shape = (len(parts),) + parts[0].shape
        self.nbytes = sum(p.nbytes for p in parts)

    def __getitem__(self, expert):
        return self.parts[expert]


def lana_weights(path=LANA):
    """A Lana-layout file as (layers, model): each layer {stacked name: array}, with expert tensors as
    ExpertStack views, and the model tensors; all read-only memmaps."""
    raw = pathlib.Path(path).read_bytes()[:8]
    n = int.from_bytes(raw, "little")
    with open(path, "rb") as f:
        f.seek(8)
        header = json.loads(f.read(n))
    start = 8 + n
    arrays = {k: np.memmap(path, {"F16": "<f2", "U32": "<u4"}[e["dtype"]], "r", start + e["data_offsets"][0],
                           tuple(e["shape"]))
              for k, e in header.items() if k != "__metadata__"}
    layers, parts = {}, dict((part, key) for key, part in EXPERT_PARTS)
    model = {}
    for name, a in arrays.items():
        bits = name.split(".")
        if bits[1] != "layers":
            model[".".join(bits[1:])] = a
            continue
        layer = layers.setdefault(int(bits[2]), {})
        if bits[3:5] == ["mlp", "experts"]:
            layer.setdefault(parts[".".join(bits[6:])], []).append(a)
        else:
            layer[".".join(bits[3:])] = a
    out = []
    for l in range(len(layers)):
        out.append({k: ExpertStack(v) if isinstance(v, list) else v for k, v in layers[l].items()})
    return out, model


def convert_lana(layers=48):
    """Stacked files -> one Lana-layout safetensors file, one stacked file at a time: write its
    tensors, read them back against the stacked bytes, then delete the stacked file and its index.
    Resumable: the header is saved first, and a stacked file that is gone was already written."""
    LANA.parent.mkdir(parents=True, exist_ok=True)
    part, saved = LANA.with_suffix(".part"), LANA.with_suffix(".header.json")
    if saved.exists():
        layout = json.loads(saved.read_text())
        plan, header = {k: tuple(v) for k, v in layout["plan"].items()}, layout["header"]
    else:
        assert not part.exists(), f"{part} exists without its saved header"
        plan, header = lana_layout(layers)
        saved.write_text(json.dumps({"plan": plan, "header": header}))
    head, start = header_bytes(header)
    if not part.exists():
        with open(part, "wb") as f:
            f.write(head)
    sources = list(dict.fromkeys(source for source, _, _ in plan.values()))
    for source in sources:
        if not (STACKED / f"{source}.json").exists():
            print(f"{source} already converted", flush=True)
            continue
        _, arrays = stacked(source)
        names = [n for n, (s, _, _) in plan.items() if s == source]

        def tensor(name):
            _, key, expert = plan[name]
            return np.ascontiguousarray(arrays[key] if expert is None else arrays[key][expert])

        with open(part, "r+b") as f:
            for name in names:
                f.seek(start + header[name]["data_offsets"][0])
                f.write(tensor(name).tobytes())
            f.flush()
            os.fsync(f.fileno())
        with open(part, "rb") as f:
            for name in names:
                begin, end = header[name]["data_offsets"]
                f.seek(start + begin)
                assert f.read(end - begin) == tensor(name).tobytes(), f"{name} reads back differently"
        del arrays
        (STACKED / f"{source}.bin").unlink()
        (STACKED / f"{source}.json").unlink()
        print(f"{source} converted and verified; stacked copy deleted", flush=True)
    assert part.stat().st_size == start + max(e["data_offsets"][1] for k, e in header.items()
                                              if k != "__metadata__")
    part.rename(LANA)
    saved.unlink()
    print(f"{LANA}: {len(header) - 1} tensors, {LANA.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["lana"]:
        convert_lana()
    else:
        convert(int(sys.argv[1]) if len(sys.argv) > 1 else 48)
