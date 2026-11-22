"""numpy f64 reference for tests/qwen/qwen_layer.lana and qwen_model.lana (batches 7, 9 and 10).

`Layer.check` checks every stage of one layer call against f64 computed from Lana's own previous-stage
outputs, with the error bounds of batches 3 to 7, so a failure names the first divergence.
`Layer.forward` runs a whole layer in f64 from its input, for end-to-end comparisons.
Dimensions come from the weights; `config` holds top_k and rope_base.
"""
import numpy as np

U = 2.0**-24
TINY = 2 * float(np.finfo(np.float32).tiny)
EPS = float(np.float32(0.000001))


def decode(words, group_scales):
    """Independent GPTQ decode: W[i, o] = scale[i // 128, o] * (nibble - 8), row i = 8r + j."""
    shifts = (4 * np.arange(8, dtype=np.uint64))[None, :, None]
    nibbles = ((words.astype(np.uint64)[:, None, :] >> shifts) & 15).reshape(-1, words.shape[1]).astype(np.float64)
    return (nibbles - 8) * np.repeat(group_scales.astype(np.float64), 128, axis=0)


def check(stage, actual, reference, bound):
    assert actual.shape == reference.shape, (stage, actual.shape, reference.shape)
    ratio = np.abs(actual - reference) / (bound + TINY)
    assert ratio.max() <= 1, (stage, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max()


def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def f16(x):
    """The KV cache policy: rows are stored as f16."""
    return x.astype(np.float16).astype(np.float64)


class Layer:
    def __init__(self, weights, config):
        self.weights, self.TOPK, self.BASE = weights, config["top_k"], float(config["rope_base"])
        self.H, self.D = len(weights["input_norm"]), len(weights["q_norm"])
        self.HEADS, self.KV = weights["q_proj.s"].shape[1] // self.D, weights["k_proj.s"].shape[1] // self.D
        self.E, self.I = weights["router"].shape[0], weights["gate.s"].shape[2]
        self.W = {n: decode(weights[f"{n}.q"], weights[f"{n}.s"]) for n in ["q_proj", "k_proj", "v_proj", "o_proj"]}
        self.F = {n: weights[n].astype(np.float64) for n in ["input_norm", "post_norm", "q_norm", "k_norm", "router"]}
        self._experts = {}

    def expert(self, name, e):
        """Decode one expert on first use: decoding all 128 at full size would take about 4.8 GB."""
        if (name, e) not in self._experts:
            self._experts[name, e] = decode(self.weights[f"{name}.q"][e], self.weights[f"{name}.s"][e])
        return self._experts[name, e]

    def rope(self, x, positions):
        D, half = self.D, self.D // 2
        angles = np.array(positions, dtype=np.float64)[:, None] * self.BASE ** (-2.0 * np.arange(half) / D)
        cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        terms = np.concatenate([np.abs(x1 * cos) + np.abs(x2 * sin), np.abs(x2 * cos) + np.abs(x1 * sin)], axis=-1)
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1), terms

    def attention(self, q, k, v, positions):
        """Causal GQA in f64 with its error bound, as in tests/test_rope_attention.py."""
        out, bound = np.zeros(q.shape), np.zeros(q.shape)
        group, D = self.HEADS // self.KV, self.D
        for t, last in enumerate(positions):
            for h in range(self.HEADS):
                kk, vv = k[: last + 1, h // group], v[: last + 1, h // group]
                scores = kk @ q[t, h] / np.sqrt(D)
                p = np.exp(scores - scores.max())
                p /= p.sum()
                out[t, h] = p @ vv
                score_error = (D + 2) * U * (np.abs(kk) @ np.abs(q[t, h])) / np.sqrt(D) + 4 * U
                bound[t, h] = 2 * (p * score_error) @ np.abs(vv - out[t, h]) + (k.shape[0] + 3) * U * (p @ np.abs(vv))
        return out, bound

    def per_slot(self, name, inputs, slots):
        pick = (lambda t, j: inputs[t]) if inputs.ndim == 2 else (lambda t, j: inputs[t, j])
        value = np.array([[pick(t, j) @ self.expert(name, e) for j, e in enumerate(row)] for t, row in enumerate(slots)])
        terms = np.array([[np.abs(pick(t, j)) @ np.abs(self.expert(name, e)) for j, e in enumerate(row)]
                          for t, row in enumerate(slots)])
        return value, terms

    def check(self, x, positions, s, label=""):
        """Every stage of one layer call against f64, from Lana's own previous-stage outputs."""
        H, HEADS, KV, D, I, TOPK, W, F = self.H, self.HEADS, self.KV, self.D, self.I, self.TOPK, self.W, self.F
        T = x.shape[0]
        worst = {}
        ref = rms(x, F["input_norm"])
        worst["input norm"] = check("input norm", s["h"], ref, (H / 2 + 6) * U * np.abs(ref))
        for name, proj, width in [("q", "q_proj", HEADS), ("k", "k_proj", KV), ("v", "v_proj", KV)]:
            ref = (s["h"] @ W[proj]).reshape(T, width, D)
            terms = (np.abs(s["h"]) @ np.abs(W[proj])).reshape(T, width, D)
            worst[name] = check(name, s[name], ref, (H + 1) * U * terms)
        for name, norm in [("qn", "q_norm"), ("kn", "k_norm")]:
            ref = rms(s[name[0]], F[norm])
            worst[name] = check(name, s[name], ref, (D / 2 + 6) * U * np.abs(ref))
        for name in ["qr", "kr"]:
            ref, terms = self.rope(s[name[0] + "n"], positions)
            worst[name] = check(name, s[name], ref, 4 * U * terms)
        # The cache rows are the f16 rounding of this call's k and v, appended to the previous cache.
        assert np.array_equal(s["keys"][-T:], f16(s["kr"])), f"{label}: cached keys"
        assert np.array_equal(s["values"][-T:], f16(s["v"])), f"{label}: cached values"
        ref, bound = self.attention(s["qr"], s["keys"], s["values"], positions)
        worst["attention"] = check("attention", s["attention"], ref, bound)
        flat = s["attention"].reshape(T, HEADS * D)
        worst["o_proj"] = check("o_proj", s["o"], flat @ W["o_proj"],
                                (HEADS * D + 1) * U * (np.abs(flat) @ np.abs(W["o_proj"])))
        # f32 addition is exact to check: round the f64 sum of the two f32 values once.
        assert np.array_equal(s["residual"], (x.astype(np.float32) + s["o"].astype(np.float32)).astype(np.float64)), label
        ref = rms(s["residual"], F["post_norm"])
        worst["post norm"] = check("post norm", s["h2"], ref, (H / 2 + 6) * U * np.abs(ref))
        worst["router"] = check("router", s["logits"], s["h2"] @ F["router"].T,
                                (H + 1) * U * (np.abs(s["h2"]) @ np.abs(F["router"]).T))
        expected = [sorted(range(self.E), key=lambda e: (-row[e], e))[:TOPK] for row in s["logits"]]
        assert s["slots"].astype(int).tolist() == expected, f"{label}: selection"
        chosen = np.take_along_axis(s["logits"], s["slots"].astype(int), axis=1)
        p = np.exp(chosen - chosen.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        worst["weights"] = check("weights", s["weights"], p, (TOPK + 8) * U * p)
        idx = s["slots"].astype(int)
        for name in ["gate", "up"]:
            ref, terms = self.per_slot(name, s["h2"], idx)
            worst[name] = check(name, s[name], ref, (H + 1) * U * terms)
        act = s["gate"] / (1 + np.exp(-s["gate"])) * s["up"]
        worst["silu*up"] = check("silu*up", s["act"], act, 8 * U * np.abs(act))
        ref, terms = self.per_slot("down", s["act"], idx)
        worst["down"] = check("down", s["down"], ref, (I + 1) * U * terms)
        ref = np.einsum("tk,tkn->tn", s["weights"], s["down"])
        worst["combine"] = check("combine", s["combined"], ref,
                                 (TOPK + 2) * U * np.einsum("tk,tkn->tn", np.abs(s["weights"]), np.abs(s["down"])))
        assert np.array_equal(s["out"], (s["residual"].astype(np.float32) + s["combined"].astype(np.float32))
                              .astype(np.float64)), label
        return worst

    def forward(self, x, rows=None, proj=None, norm=None, router=None, expert_of=None, slots=None):
        """The layer in f64 over a whole sequence from an empty cache, with the f16 KV policy. Returns the
        outputs of `rows` (default all), each row's selected experts, and each row's routing margin (the
        k-th largest router logit minus the next). The weight sources default to this layer's GPTQ
        weights; the BF16 comparison passes its own. `slots` forces each row's experts."""
        proj, norm = proj or self.W.__getitem__, norm or self.F.__getitem__
        router = self.F["router"] if router is None else router
        expert_of = expert_of or self.expert
        T, rows = x.shape[0], list(range(x.shape[0])) if rows is None else rows
        h = rms(x, norm("input_norm"))
        q = (h @ proj("q_proj")).reshape(T, self.HEADS, self.D)
        k = (h @ proj("k_proj")).reshape(T, self.KV, self.D)
        v = f16((h @ proj("v_proj")).reshape(T, self.KV, self.D))
        qr = self.rope(rms(q, norm("q_norm")), range(T))[0]
        kr = f16(self.rope(rms(k, norm("k_norm")), range(T))[0])
        a = self.attention(qr[rows], kr, v, rows)[0].reshape(len(rows), self.HEADS * self.D)
        r = x[rows] + a @ proj("o_proj")
        h2 = rms(r, norm("post_norm"))
        out, tops, margins = [], [], []
        for i, (row, logits) in enumerate(zip(h2, h2 @ router.T)):
            order = sorted(range(self.E), key=lambda e: (-logits[e], e))
            margins.append(logits[order[self.TOPK - 1]] - logits[order[self.TOPK]])
            top = order[:self.TOPK] if slots is None else [int(e) for e in slots[i]]
            p = np.exp(logits[top] - logits[top].max())
            y = 0
            for pe, e in zip(p / p.sum(), top):
                g, u = row @ expert_of("gate", e), row @ expert_of("up", e)
                y = y + pe * ((g / (1 + np.exp(-g)) * u) @ expert_of("down", e))
            out.append(y)
            tops.append(top)
        return r + np.array(out), tops, margins
