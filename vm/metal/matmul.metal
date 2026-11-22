// docs/authority/SPEC.md tensor contract §5: explicit GPU matmul. A single deterministic float32 sgemm
// compute kernel, one thread per output element, fixed reduction order. The
// Rust VM embeds this source. Binary64 inputs are downcast to float32 before
// dispatch and upcast after — never silently.
#include <metal_stdlib>
using namespace metal;

kernel void sgemm(const device float* A [[buffer(0)]],
                  const device float* B [[buffer(1)]],
                  device float* C [[buffer(2)]],
                  constant uint& M [[buffer(3)]],
                  constant uint& K [[buffer(4)]],
                  constant uint& N [[buffer(5)]],
                  uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.x;
    uint col = gid.y;
    if (row >= M || col >= N) {
        return;
    }
    float acc = 0.0f;
    for (uint p = 0; p < K; ++p) {
        acc += A[row * K + p] * B[p * N + col];
    }
    C[row * N + col] = acc;
}

// Match Rust f64::max for NaN and signed zero.
// op uses the tensor_unary_math codes: 0 exp, 2 sqrt, 3 relu. Rejections mirror the host's f64 checks.
kernel void resident_unary(const device float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant uint& op [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) { return; }
    float v = x[i];
    bool reject;
    if (op == 0) {
        // The host tests exp in f64, so only NaN and inputs above the largest f32 with a finite f64 exp fail; f32 overflow publishes inf.
        reject = isnan(v) || v > as_type<float>(0x44317217u);
        y[i] = precise::exp(v);
    } else if (op == 2) {
        // Bitwise sign test: a negative subnormal fails on the host although FTZ would make it -0 here.
        reject = isnan(v) || isinf(v) || as_type<uint>(v) > 0x80000000u;
        y[i] = precise::sqrt(v);
    } else {
        y[i] = fmax(v, 0.0f);
        reject = !isfinite(y[i]);
    }
    if (reject) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
}

// Broadcast add/sub/mul/div; p = [op, ndim, a_offset, b_offset, shape.., a_strides.., b_strides..].
kernel void resident_binary(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], device atomic_uint* status [[buffer(4)]], constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) { return; }
    uint op = p[0], ndim = p[1], ai = p[2], bi = p[3], rem = i;
    for (uint d = ndim; d-- > 0;) {
        uint x = rem % p[4 + d];
        rem /= p[4 + d];
        ai += x * p[4 + ndim + d];
        bi += x * p[4 + 2 * ndim + d];
    }
    float x = a[ai], z = b[bi];
    // Bitwise: only true zeros are rejected, matching the host; subnormals are not zero.
    if (op == 3 && (as_type<uint>(z) & 0x7fffffffu) == 0u) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
    y[i] = op == 0 ? x + z : op == 1 ? x - z : op == 2 ? x * z : x / z;
}

// Combine one value per thread across the 256-thread group; every thread returns the group result.
static float group_reduce(threadgroup float* scratch, uint t, float v, uint how) {
    scratch[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) {
            float a = scratch[t], b = scratch[t + s];
            scratch[t] = how == 0 ? a + b : how == 2 ? fmax(a, b) : fmin(a, b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float result = scratch[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// D042 causal grouped-query attention. One 256-thread group per (query t, head h). Keys are taken in chunks of
// 256, one per thread, with an online softmax, so a query's result depends only on keys j <= positions[t] and never
// on how many queries share the call: incremental decoding equals the whole sequence bit for bit.
// p = [tokens, heads, kv_heads, d, keys] with d <= 256; positions were validated on the host.
template <typename KV>
static void attention_group(const device float* q, const device KV* k, const device KV* v, const device float* positions, device float* y, constant uint* p, uint group, uint t, threadgroup float* scratch, threadgroup float* weights) {
    uint heads = p[1], kv_heads = p[2], d = p[3];
    uint token = group / heads, kv = (group % heads) / (heads / kv_heads);
    uint last = uint(positions[token]);
    float scale = 1.0f / precise::sqrt(float(d));
    const device float* query = q + (ulong)group * d;
    float m = -INFINITY, z = 0.0f, acc = 0.0f;
    for (uint start = 0; start <= last; start += 256) {
        uint j = start + t;
        bool valid = j <= last;
        float s = -INFINITY;
        if (valid) {
            const device KV* key = k + ((ulong)j * kv_heads + kv) * d;
            float dot = 0.0f;
            for (uint e = 0; e < d; ++e) { dot += query[e] * float(key[e]); }
            s = dot * scale;
        }
        // Keys after the query's position are excluded: they add nothing to any sum.
        float next = fmax(m, group_reduce(scratch, t, s, 2));
        float w = valid ? precise::exp(s - next) : 0.0f;
        weights[t] = w;
        float rescale = precise::exp(m - next);
        z = z * rescale + group_reduce(scratch, t, w, 0);
        if (t < d) {
            float sum = 0.0f;
            uint count = min(256u, last + 1 - start);
            for (uint i = 0; i < count; ++i) { sum += weights[i] * float(v[((ulong)(start + i) * kv_heads + kv) * d + t]); }
            acc = acc * rescale + sum;
        }
        m = next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < d) { y[(ulong)group * d + t] = acc / z; }
}

kernel void resident_attention_f32(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]], const device float* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_group<float>(q, k, v, positions, y, p, group, t, scratch, weights);
}

kernel void resident_attention_f16(const device float* q [[buffer(0)]], const device half* k [[buffer(1)]], const device half* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_group<half>(q, k, v, positions, y, p, group, t, scratch, weights);
}

// One 256-thread group per row of a contiguous [rows, k] input. op is the tensor_reduce code (0 sum, 1 mean, 2 max, 3 min) or 4 softmax.
kernel void resident_reduce(const device float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint* p [[buffer(2)]], device atomic_uint* status [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    // D044: row (o, i) reduces the middle axis of [outer, k, inner]: element j is r[j * inner].
    uint op = p[0], k = p[1], inner = p[2];
    const device float* r = x + ((ulong)(row / inner) * k) * inner + row % inner;
    // Pass 1: the extreme for max/min/softmax, the largest magnitude for sum/mean. Non-finite inputs fail as on
    // the host, where softmax still accepts -inf entries.
    float acc = op == 2 || op == 4 ? -INFINITY : op == 3 ? INFINITY : 0.0f;
    for (uint j = t; j < k; j += 256) {
        float v = r[(ulong)j * inner];
        if (op == 4 ? isnan(v) || v == INFINITY : !isfinite(v)) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
        acc = op == 2 || op == 4 ? fmax(acc, v) : op == 3 ? fmin(acc, v) : fmax(acc, fabs(v));
    }
    acc = group_reduce(scratch, t, acc, op == 3 ? 3 : 2);
    if (op == 4) {
        // All -inf has no finite maximum; the host's exp(-inf - -inf) is NaN and fails. acc is uniform, so the group returns together.
        if (acc == -INFINITY) {
            atomic_store_explicit(status, 1u, memory_order_relaxed);
            return;
        }
        float total = 0.0f;
        for (uint j = t; j < k; j += 256) { total += precise::exp(r[j] - acc); }
        total = group_reduce(scratch, t, total, 0);
        for (uint j = t; j < k; j += 256) { y[(ulong)row * k + j] = precise::exp(r[j] - acc) / total; }
        return;
    }
    if (op >= 2) {
        if (t == 0) { y[row] = acc; }
        return;
    }
    // Pass 2: sum terms scaled below 2, so no partial sum overflows unless the true result does.
    int e = acc > 0.0f ? ilogb(acc) : 0;
    float sum = 0.0f;
    for (uint j = t; j < k; j += 256) { sum += ldexp(r[(ulong)j * inner], -e); }
    sum = group_reduce(scratch, t, sum, 0);
    if (t == 0) { y[row] = ldexp(op == 1 ? sum / float(k) : sum, e); }
}

// Copies 16-bit words, so F16 and F32 rows stay bit-exact. p is [table rows, words per row]; ids are f32.
kernel void resident_gather(const device ushort* table [[buffer(0)]], const device float* ids [[buffer(1)]], device ushort* y [[buffer(2)]], constant uint* p [[buffer(3)]], device atomic_uint* status [[buffer(4)]], constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) { return; }
    uint words = p[1], r = i / words, c = i % words;
    float id = ids[r];
    uint bits = as_type<uint>(id);
    // The host's checks: a non-integer id (a subnormal included, though FTZ would read it as 0) is
    // InvalidParameters; an id outside [-rows, rows) is Key.
    bool fraction = !isfinite(id) || floor(id) != id || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
    float rows = float(p[0]);
    if (id < 0.0f) { id += rows; }
    if (fraction || id < 0.0f || id >= rows) {
        // The host reports the first bad id; the maximum of (2^30 - r) keeps the lowest r. Low bit 1 means InvalidParameters, 0 Key.
        if (c == 0) { atomic_fetch_max_explicit(status, ((0x40000000u - r) << 1) | (fraction ? 1u : 0u), memory_order_relaxed); }
        return;
    }
    y[i] = table[uint(id) * words + c];
}

// Router and lm_head: f32 x [tokens, k] times the transpose of a row-major f16 weight [n, k].
// p = [tokens, k, n]; one thread per output, summed in index order.
kernel void resident_matmul_f16t(const device float* x [[buffer(0)]], const device half* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint k = p[1], n = p[2];
    if (i >= p[0] * n) { return; }
    const device float* row = x + (i / n) * k;
    const device half* column = w + (i % n) * k;
    float acc = 0.0f;
    for (uint j = 0; j < k; ++j) {
        acc += row[j] * float(column[j]);
    }
    y[i] = acc;
}

// D039 GPTQ 4-bit matmul, decoded while summing: one thread per output, summed in index order.
// p = [tokens, n, m, k, experts, per_slot]; y[t, o] = sum_i x[t, i] * scale[i / 128, o] * (q[i, o] - 8).
// k = 0 is the dense form. Otherwise output row t * k + j uses stacked expert slots[t * k + j],
// and with per_slot = 1 (D043) it reads input row t * k + j of x [tokens, k, n] instead of row t.
kernel void resident_gptq(const device float* x [[buffer(0)]], const device uint* qweight [[buffer(1)]], const device half* scales [[buffer(2)]], device float* y [[buffer(3)]], constant uint* p [[buffer(4)]], const device float* slots [[buffer(5)]], device atomic_uint* status [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint n = p[1], m = p[2], k = p[3];
    uint row_index = i / m, o = i % m;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    uint token = row_index, expert = 0;
    if (k != 0) {
        token = row_index / k;
        float slot = slots[row_index];
        uint bits = as_type<uint>(slot);
        // The host's checks, as in resident_gather: a non-integer slot (a subnormal included) is
        // InvalidParameters, a slot outside [0, experts) is Key, and the first bad slot decides.
        bool fraction = !isfinite(slot) || floor(slot) != slot || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
        if (fraction || slot < 0.0f || slot >= float(p[4])) {
            if (o == 0) { atomic_fetch_max_explicit(status, ((0x40000000u - row_index) << 1) | (fraction ? 1u : 0u), memory_order_relaxed); }
            return;
        }
        expert = uint(slot);
        qweight += expert * (n / 8) * m;
        scales += expert * (n / 128) * m;
    }
    const device float* row = x + (p[5] != 0u ? row_index : token) * n;
    float acc = 0.0f;
    for (uint r = 0; r < n / 8; ++r) {
        uint word = qweight[r * m + o];
        float scale = float(scales[(r / 16) * m + o]);
        for (uint j = 0; j < 8; ++j) {
            acc += row[8 * r + j] * (scale * float(int((word >> (4 * j)) & 15u) - 8));
        }
    }
    y[i] = acc;
}

// F32 to F16 with round-to-nearest-even; overflow becomes infinity, as on the host.
kernel void resident_cast_f32_f16(const device float* x [[buffer(0)]], device half* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { y[i] = half(x[i]); }
}

// D042 concat of two row-major tensors, copied as 16-bit words so one kernel serves every dtype.
// p = [outer, a_words, b_words]: the words of each operand per outer index.
kernel void resident_concat(const device ushort* a [[buffer(0)]], const device ushort* b [[buffer(1)]], device ushort* y [[buffer(2)]], constant uint* p [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) { return; }
    uint aw = p[1], bw = p[2], row = aw + bw;
    uint o = i / row, c = i % row;
    y[i] = c < aw ? a[o * aw + c] : b[o * bw + c - aw];
}

// D042 rope with half-split pairing. p = [tokens, heads, pairs]; table[t * pairs + j] = (cos, sin),
// computed on the host in f64 and rounded once to f32. One thread per pair; output has 2 * pairs per head.
kernel void resident_rope(const device float* x [[buffer(0)]], const device float2* table [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint heads = p[1], pairs = p[2];
    if (i >= p[0] * heads * pairs) { return; }
    uint j = i % pairs, row = i / pairs;
    float2 cs = table[(row / heads) * pairs + j];
    uint first = row * 2 * pairs + j, second = first + pairs;
    float a = x[first], b = x[second];
    y[first] = a * cs.x - b * cs.y;
    y[second] = b * cs.x + a * cs.y;
}

// D043 topk over the last axis of f32 [rows, width], one thread per row. Values compare as
// order-preserving integer keys of their bits, so subnormals are never flushed, and -0 keys as +0.
// p = [rows, width, k, write_indices]. A NaN anywhere in the row sets status 1.
static uint topk_key(uint bits) {
    if (bits == 0x80000000u) { bits = 0u; }
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

kernel void resident_topk(const device uint* x [[buffer(0)]], device uint* y [[buffer(1)]], constant uint* p [[buffer(2)]], device atomic_uint* status [[buffer(3)]], uint r [[thread_position_in_grid]]) {
    uint width = p[1], k = p[2];
    if (r >= p[0]) { return; }
    const device uint* row = x + r * width;
    for (uint i = 0; i < width; i++) {
        if ((row[i] & 0x7fffffffu) > 0x7f800000u) { atomic_store_explicit(status, 1u, memory_order_relaxed); return; }
    }
    // Rank j takes the first entry, scanning upward, with the largest key ordered after rank j - 1:
    // a smaller key, or an equal key at a higher position.
    uint last = 0u, last_key = 0u;
    for (uint j = 0; j < k; j++) {
        uint best = width, best_key = 0u;
        for (uint i = 0; i < width; i++) {
            uint key = topk_key(row[i]);
            bool after = j == 0u || key < last_key || (key == last_key && i > last);
            if (after && (best == width || key > best_key)) { best = i; best_key = key; }
        }
        y[r * k + j] = p[3] != 0u ? as_type<uint>(float(best)) : row[best];
        last = best;
        last_key = best_key;
    }
}

kernel void resident_cast_f16_f32(const device half* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { y[i] = float(x[i]); }
}
