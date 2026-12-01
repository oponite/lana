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
// op uses the tensor_unary_math codes: 0 exp, 2 sqrt, 3 relu, 4 step (relu's mask, D063). Rejections mirror the host's f64 checks.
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
    } else if (op == 4) {
        // Bitwise: a positive subnormal counts as positive, as on the host, despite FTZ.
        uint b = as_type<uint>(v);
        reject = isnan(v);
        y[i] = (b != 0u && b <= 0x7f800000u) ? 1.0f : 0.0f;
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

// D042 causal grouped-query attention. A (query t, head h) row takes its keys in fixed 256-key slices, one key per
// thread of a 256-thread group. Each slice gives its maximum score m, z = sum of exp(score - m) and a = the weighted
// sum of v; slices are then combined in key order. A row's result depends only on keys j <= positions[t], never on
// how many rows share the call or which kernel ran it: incremental decoding equals the whole sequence bit for bit.
// p = [tokens, heads, kv_heads, d, keys, blocks] with d <= 256; positions were validated on the host. Explicit fma
// keeps the split kernels and the one-group kernel rounding alike. With blocks = 1 (D049) keys and values are
// arrays of blocks, and table[slice] holds the addresses of the slice's first key and value row; only where the rows
// are read changes, so results equal the joined form's exactly.
struct AttentionSlice { const device uchar* k; const device uchar* v; };

// Rows start.. of the keys and values, from the joined tensors or through the table.
template <typename KV>
static void attention_rows(const device KV* k, const device KV* v, constant uint* p, constant AttentionSlice* table, uint start, thread const device KV*& ks, thread const device KV*& vs) {
    if (p[5] != 0u) {
        ks = (const device KV*)table[start / 256].k;
        vs = (const device KV*)table[start / 256].v;
    } else {
        ks = k + (ulong)start * p[2] * p[3];
        vs = v + (ulong)start * p[2] * p[3];
    }
}

// k and v point at the slice's first row.
template <typename KV>
static void attention_slice(const device float* query, const device KV* k, const device KV* v, uint kv_heads, uint kv, uint d, uint last, uint start, uint t, threadgroup float* scratch, threadgroup float* weights, thread float& m, thread float& z, thread float& a) {
    float scale = 1.0f / precise::sqrt(float(d));
    uint j = start + t;
    bool valid = j <= last;
    float s = -INFINITY;
    if (valid) {
        const device KV* key = k + ((ulong)t * kv_heads + kv) * d;
        float dot = 0.0f;
        for (uint e = 0; e < d; ++e) { dot = fma(query[e], float(key[e]), dot); }
        s = dot * scale;
    }
    // Keys after the query's position are excluded: they add nothing to any sum.
    m = group_reduce(scratch, t, s, 2);
    float w = valid ? precise::exp(s - m) : 0.0f;
    weights[t] = w;
    z = group_reduce(scratch, t, w, 0);
    a = 0.0f;
    if (t < d) {
        uint count = min(256u, last + 1 - start);
        for (uint i = 0; i < count; ++i) { a = fma(weights[i], float(v[((ulong)i * kv_heads + kv) * d + t]), a); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Folds one slice (m, z, a) into the running (M, Z, A) of the slices before it.
static void attention_fold(thread float& M, thread float& Z, thread float& A, float m, float z, float a) {
    float next = fmax(M, m);
    float r = precise::exp(M - next), q = precise::exp(m - next);
    Z = fma(Z, r, z * q);
    A = fma(A, r, a * q);
    M = next;
}

// One group per row walks every slice itself: used when the split partials would be large (prompts).
template <typename KV>
static void attention_group(const device float* q, const device KV* k, const device KV* v, const device float* positions, device float* y, constant uint* p, constant AttentionSlice* table, uint group, uint t, threadgroup float* scratch, threadgroup float* weights) {
    uint heads = p[1], kv_heads = p[2], d = p[3];
    uint token = group / heads, kv = (group % heads) / (heads / kv_heads);
    uint last = uint(positions[token]);
    const device float* query = q + (ulong)group * d;
    float M = -INFINITY, Z = 0.0f, A = 0.0f;
    for (uint start = 0; start <= last; start += 256) {
        float m, z, a;
        const device KV* ks;
        const device KV* vs;
        attention_rows<KV>(k, v, p, table, start, ks, vs);
        attention_slice<KV>(query, ks, vs, kv_heads, kv, d, last, start, t, scratch, weights, m, z, a);
        attention_fold(M, Z, A, m, z, a);
    }
    if (t < d) { y[(ulong)group * d + t] = A / Z; }
}

// group_reduce over g lanes of 256 values at once (scratch holds g * 256), each lane combined in the same order.
static void group_reduce_heads(threadgroup float* scratch, uint t, uint g, thread float* v, uint how) {
    for (uint h = 0; h < g; ++h) { scratch[h * 256 + t] = v[h]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (t < s) {
            for (uint h = 0; h < g; ++h) {
                float a = scratch[h * 256 + t], b = scratch[h * 256 + t + s];
                scratch[h * 256 + t] = how == 0 ? a + b : fmax(a, b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint h = 0; h < g; ++h) { v[h] = scratch[h * 256]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One group per (token, KV head) for all g = heads / kv_heads <= 8 query heads that share it: each key and value
// row is read once for the g heads. Every head's arithmetic is attention_slice's and attention_fold's, in the same
// order, so its row equals the other kernels' bit for bit.
template <typename KV>
static void attention_heads(const device float* q, const device KV* k, const device KV* v, const device float* positions, device float* y, constant uint* p, constant AttentionSlice* table, uint group, uint t, threadgroup float* queries, threadgroup float* scratch, threadgroup float* weights) {
    uint heads = p[1], kv_heads = p[2], d = p[3], g = heads / kv_heads;
    uint token = group / kv_heads, kv = group % kv_heads;
    uint last = uint(positions[token]);
    const device float* first = q + ((ulong)token * heads + kv * g) * d;
    for (uint i = t; i < g * d; i += 256) { queries[i] = first[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = 1.0f / precise::sqrt(float(d));
    float M[8], Z[8], A[8];
    for (uint h = 0; h < g; ++h) { M[h] = -INFINITY; Z[h] = 0.0f; A[h] = 0.0f; }
    for (uint start = 0; start <= last; start += 256) {
        const device KV* ks;
        const device KV* vs;
        attention_rows<KV>(k, v, p, table, start, ks, vs);
        uint j = start + t;
        bool valid = j <= last;
        float s[8];
        for (uint h = 0; h < g; ++h) { s[h] = -INFINITY; }
        if (valid) {
            const device KV* key = ks + ((ulong)t * kv_heads + kv) * d;
            float dot[8];
            for (uint h = 0; h < g; ++h) { dot[h] = 0.0f; }
            for (uint e = 0; e < d; ++e) {
                float x = float(key[e]);
                for (uint h = 0; h < g; ++h) { dot[h] = fma(queries[h * d + e], x, dot[h]); }
            }
            for (uint h = 0; h < g; ++h) { s[h] = dot[h] * scale; }
        }
        float m[8], z[8], a[8];
        for (uint h = 0; h < g; ++h) { m[h] = s[h]; }
        group_reduce_heads(scratch, t, g, m, 2);
        for (uint h = 0; h < g; ++h) {
            z[h] = valid ? precise::exp(s[h] - m[h]) : 0.0f;
            weights[h * 256 + t] = z[h];
        }
        group_reduce_heads(scratch, t, g, z, 0);
        for (uint h = 0; h < g; ++h) { a[h] = 0.0f; }
        if (t < d) {
            uint count = min(256u, last + 1 - start);
            for (uint i = 0; i < count; ++i) {
                float x = float(vs[((ulong)i * kv_heads + kv) * d + t]);
                for (uint h = 0; h < g; ++h) { a[h] = fma(weights[h * 256 + i], x, a[h]); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 0; h < g; ++h) { attention_fold(M[h], Z[h], A[h], m[h], z[h], a[h]); }
    }
    if (t < d) {
        for (uint h = 0; h < g; ++h) { y[((ulong)token * heads + kv * g + h) * d + t] = A[h] / Z[h]; }
    }
}

kernel void resident_attention_heads_f32(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]], const device float* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float queries[8 * 256];
    threadgroup float scratch[8 * 256];
    threadgroup float weights[8 * 256];
    attention_heads<float>(q, k, v, positions, y, p, table, group, t, queries, scratch, weights);
}

kernel void resident_attention_heads_f16(const device float* q [[buffer(0)]], const device half* k [[buffer(1)]], const device half* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float queries[8 * 256];
    threadgroup float scratch[8 * 256];
    threadgroup float weights[8 * 256];
    attention_heads<half>(q, k, v, positions, y, p, table, group, t, queries, scratch, weights);
}

// Split form, step 1: one group per (row, slice) writes the slice's [m, z, a[0..d]] to partial.
template <typename KV>
static void attention_split(const device float* q, const device KV* k, const device KV* v, const device float* positions, device float* partial, constant uint* p, constant AttentionSlice* table, uint group, uint t, threadgroup float* scratch, threadgroup float* weights) {
    uint heads = p[1], kv_heads = p[2], d = p[3], slices = (p[4] + 255) / 256;
    uint row = group / slices, slice = group % slices;
    uint token = row / heads, kv = (row % heads) / (heads / kv_heads);
    uint last = uint(positions[token]);
    uint start = slice * 256;
    if (start > last) { return; }
    float m, z, a;
    const device KV* ks;
    const device KV* vs;
    attention_rows<KV>(k, v, p, table, start, ks, vs);
    attention_slice<KV>(q + (ulong)row * d, ks, vs, kv_heads, kv, d, last, start, t, scratch, weights, m, z, a);
    device float* out = partial + (ulong)group * (d + 2);
    if (t == 0) { out[0] = m; out[1] = z; }
    if (t < d) { out[2 + t] = a; }
}

kernel void resident_attention_f32(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]], const device float* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_group<float>(q, k, v, positions, y, p, table, group, t, scratch, weights);
}

kernel void resident_attention_f16(const device float* q [[buffer(0)]], const device half* k [[buffer(1)]], const device half* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_group<half>(q, k, v, positions, y, p, table, group, t, scratch, weights);
}

kernel void resident_attention_split_f32(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]], const device float* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* partial [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_split<float>(q, k, v, positions, partial, p, table, group, t, scratch, weights);
}

kernel void resident_attention_split_f16(const device float* q [[buffer(0)]], const device half* k [[buffer(1)]], const device half* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* partial [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup float weights[256];
    attention_split<half>(q, k, v, positions, partial, p, table, group, t, scratch, weights);
}

// D051 matrix-unit attention for d in {64, 128, 256}: one 32-thread simdgroup per (token, KV head, tile of 8 query
// heads sharing that KV head). Rows past the group's heads are zero padding. A slice's scores and weighted values
// are 8x8 matrix products; its maximum and exponential sum follow in a fixed order, and slices fold with
// attention_fold in key order as above. Every row's arithmetic depends only on its own query, its position and
// the shape, so the split and unsplit forms, and any number of tokens per call, agree bit for bit.
template <typename KV, uint D>
static void attention_tile_slice(thread simdgroup_float8x8 (&Q)[D / 8], const device KV* ks, const device KV* vs, uint stride, uint n, uint l, threadgroup float* stage, threadgroup float* S, threadgroup float* ms) {
    uint full = n / 8, nt = (n + 7) / 8;
    // Scores S[r][j] = q_r . k_j, eight keys per tile. The last partial tile is copied with zeros past
    // the query's position, so later keys are never read.
    for (uint kt = 0; kt < full; ++kt) {
        simdgroup_float8x8 acc(0.0f);
        for (uint e = 0; e < D / 8; ++e) {
            simdgroup_matrix<KV, 8, 8> key;
            simdgroup_load(key, ks + (ulong)kt * 8 * stride + e * 8, stride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, Q[e], key, acc);
        }
        simdgroup_store(acc, S + kt * 8, 256);
    }
    if (full < nt) {
        for (uint i = l; i < 8 * D; i += 32) {
            uint j = full * 8 + i / D;
            stage[i] = j < n ? float(ks[(ulong)j * stride + i % D]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc(0.0f);
        for (uint e = 0; e < D / 8; ++e) {
            simdgroup_float8x8 key;
            simdgroup_load(key, stage + e * 8, D, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, Q[e], key, acc);
        }
        simdgroup_store(acc, S + full * 8, 256);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Four lanes per row, 64 keys each, combined in a fixed order; weights replace the scores.
    float scale = 1.0f / precise::sqrt(float(D));
    uint r = l / 4, part = l % 4;
    float m = -INFINITY;
    for (uint j = part * 64; j < part * 64 + 64; ++j) {
        if (j < n) { m = fmax(m, S[r * 256 + j] * scale); }
    }
    m = fmax(m, simd_shuffle_xor(m, 1));
    m = fmax(m, simd_shuffle_xor(m, 2));
    float z = 0.0f;
    for (uint j = part * 64; j < part * 64 + 64; ++j) {
        if (j < nt * 8) {
            float w = j < n ? precise::exp(S[r * 256 + j] * scale - m) : 0.0f;
            S[r * 256 + j] = w;
            z += w;
        }
    }
    z += simd_shuffle_xor(z, 1);
    z += simd_shuffle_xor(z, 2);
    if (part == 0) { ms[r] = m; ms[8 + r] = z; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // a = weights . values; stage receives a[8][D].
    simdgroup_float8x8 out[D / 8];
    for (uint e = 0; e < D / 8; ++e) { out[e] = simdgroup_float8x8(0.0f); }
    for (uint kt = 0; kt < full; ++kt) {
        simdgroup_float8x8 w;
        simdgroup_load(w, S + kt * 8, 256);
        for (uint e = 0; e < D / 8; ++e) {
            simdgroup_matrix<KV, 8, 8> value;
            simdgroup_load(value, vs + (ulong)kt * 8 * stride + e * 8, stride);
            simdgroup_multiply_accumulate(out[e], w, value, out[e]);
        }
    }
    if (full < nt) {
        for (uint i = l; i < 8 * D; i += 32) {
            uint j = full * 8 + i / D;
            stage[i] = j < n ? float(vs[(ulong)j * stride + i % D]) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 w;
        simdgroup_load(w, S + full * 8, 256);
        for (uint e = 0; e < D / 8; ++e) {
            simdgroup_float8x8 value;
            simdgroup_load(value, stage + e * 8, D);
            simdgroup_multiply_accumulate(out[e], w, value, out[e]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = 0; e < D / 8; ++e) { simdgroup_store(out[e], stage + e * 8, D); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// SPLIT: one group per (item, slice) writes the slice's [m, z, a[0..d]] per row to y, laid out as attention_split's
// partials for resident_attention_combine. Otherwise one group per item folds every slice and writes the rows.
template <typename KV, uint D, bool SPLIT>
kernel void resident_attention_tile(const device float* q [[buffer(0)]], const device KV* k [[buffer(1)]], const device KV* v [[buffer(2)]], const device float* positions [[buffer(3)]], device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], constant AttentionSlice* table [[buffer(6)]], uint group [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup float stage[8 * D];
    threadgroup float S[8 * 256];
    threadgroup float ms[16];
    uint heads = p[1], kv_heads = p[2], g = heads / kv_heads, tiles = (g + 7) / 8, slices = (p[4] + 255) / 256;
    uint item = SPLIT ? group / slices : group, slice = SPLIT ? group % slices : 0;
    uint token = item / (kv_heads * tiles), kv = item / tiles % kv_heads, ht = item % tiles;
    uint rows = min(8u, g - ht * 8), head = kv * g + ht * 8, stride = kv_heads * D;
    uint last = uint(positions[token]);
    if (SPLIT && slice * 256 > last) { return; }
    const device float* first = q + ((ulong)token * heads + head) * D;
    for (uint i = l; i < 8 * D; i += 32) { stage[i] = i / D < rows ? first[i] : 0.0f; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Q[D / 8];
    for (uint e = 0; e < D / 8; ++e) { simdgroup_load(Q[e], stage + e * 8, D); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float M[8], Z[8], A[D / 4];
    for (uint r = 0; r < 8; ++r) { M[r] = -INFINITY; Z[r] = 0.0f; }
    for (uint i = 0; i < D / 4; ++i) { A[i] = 0.0f; }
    for (uint start = slice * 256; start <= last; start += 256) {
        const device KV* ks;
        const device KV* vs;
        attention_rows<KV>(k, v, p, table, start, ks, vs);
        attention_tile_slice<KV, D>(Q, ks + kv * D, vs + kv * D, stride, min(256u, last + 1 - start), l, stage, S, ms);
        if (SPLIT) {
            // Lane l writes elements l, l + 32, ... of the [8][D] slice result.
            for (uint i = 0; i < D / 4; ++i) {
                uint r = 32 * i / D;
                if (r < rows) {
                    device float* out = y + (((ulong)token * heads + head + r) * slices + slice) * (D + 2);
                    out[2 + (l + 32 * i) % D] = stage[l + 32 * i];
                    if ((l + 32 * i) % D == 0) { out[0] = ms[r]; out[1] = ms[8 + r]; }
                }
            }
            return;
        }
        for (uint i = 0; i < D / 4; ++i) {
            uint r = 32 * i / D;
            float Mr = M[r], Zr = Z[r];
            attention_fold(Mr, Zr, A[i], ms[r], ms[8 + r], stage[l + 32 * i]);
        }
        for (uint r = 0; r < 8; ++r) {
            float unused = 0.0f;
            attention_fold(M[r], Z[r], unused, ms[r], ms[8 + r], 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < D / 4; ++i) {
        uint r = 32 * i / D;
        if (r < rows) { y[((ulong)token * heads + head + r) * D + (l + 32 * i) % D] = A[i] / Z[r]; }
    }
}

#define ATTENTION_TILE(KV, D, NAME) \
    template [[host_name("resident_attention_tile_" #NAME "_" #D)]] kernel void resident_attention_tile<KV, D, false>(const device float*, const device KV*, const device KV*, const device float*, device float*, constant uint*, constant AttentionSlice*, uint, uint); \
    template [[host_name("resident_attention_tile_split_" #NAME "_" #D)]] kernel void resident_attention_tile<KV, D, true>(const device float*, const device KV*, const device KV*, const device float*, device float*, constant uint*, constant AttentionSlice*, uint, uint);
ATTENTION_TILE(half, 64, f16)
ATTENTION_TILE(half, 128, f16)
ATTENTION_TILE(half, 256, f16)
ATTENTION_TILE(float, 64, f32)
ATTENTION_TILE(float, 128, f32)
ATTENTION_TILE(float, 256, f32)

// Split form, step 2: one thread per output element folds its row's slices in key order.
kernel void resident_attention_combine(const device float* partial [[buffer(0)]], const device float* positions [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint heads = p[1], d = p[3], slices = (p[4] + 255) / 256;
    if (i >= p[0] * heads * d) { return; }
    uint row = i / d, e = i % d;
    uint last = uint(positions[row / heads]);
    float M = -INFINITY, Z = 0.0f, A = 0.0f;
    for (uint slice = 0; slice * 256 <= last; ++slice) {
        const device float* in = partial + ((ulong)row * slices + slice) * (d + 2);
        attention_fold(M, Z, A, in[0], in[1], in[2 + e]);
    }
    y[i] = A / Z;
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

// resident_reduce for short rows (k <= 32, not softmax): one thread per output, the same two
// passes in index order. The path depends only on k, so a row's result never depends on the
// row count (D046).
kernel void resident_reduce_narrow(const device float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint* p [[buffer(2)]], device atomic_uint* status [[buffer(3)]], constant uint& rows [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row >= rows) { return; }
    uint op = p[0], k = p[1], inner = p[2];
    const device float* r = x + ((ulong)(row / inner) * k) * inner + row % inner;
    float acc = op == 2 ? -INFINITY : op == 3 ? INFINITY : 0.0f;
    for (uint j = 0; j < k; j++) {
        float v = r[(ulong)j * inner];
        if (!isfinite(v)) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
        acc = op == 2 ? fmax(acc, v) : op == 3 ? fmin(acc, v) : fmax(acc, fabs(v));
    }
    if (op >= 2) {
        y[row] = acc;
        return;
    }
    int e = acc > 0.0f ? ilogb(acc) : 0;
    float sum = 0.0f;
    for (uint j = 0; j < k; j++) { sum += ldexp(r[(ulong)j * inner], -e); }
    y[row] = ldexp(op == 1 ? sum / float(k) : sum, e);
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
// p = [tokens, k, n]. One SIMD group per output: lane l sums its share of the output's contiguous
// weight row (4-element blocks when k is a multiple of 4), then simd_sum adds the 32 lanes. Each output's summation order depends
// only on k, never on the row count (D046).
kernel void resident_matmul_f16t(const device float* x [[buffer(0)]], const device half* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]]) {
    uint k = p[1], n = p[2];
    uint i = group * 8u + part;
    if (i >= p[0] * n) { return; }
    const device float* row = x + (i / n) * k;
    const device half* column = w + (i % n) * k;
    float acc = 0.0f;
    if (k % 4u == 0u) {
        // Lane l sums 4-element blocks b = l, l + 32, ..., each in index order.
        const device float4* row4 = (const device float4*)row;
        const device half4* column4 = (const device half4*)column;
        for (uint b = lane; b < k / 4u; b += 32u) {
            float4 a = row4[b], c = float4(column4[b]);
            acc += a.x * c.x;
            acc += a.y * c.y;
            acc += a.z * c.z;
            acc += a.w * c.w;
        }
    } else {
        for (uint j = lane; j < k; j += 32u) {
            acc += row[j] * float(column[j]);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) { y[i] = acc; }
}

// D056: the same product with an f32 weight [n, k], for an exact f32 router (Accelana stores bf16).
kernel void resident_matmul_f32t(const device float* x [[buffer(0)]], const device float* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]]) {
    uint k = p[1], n = p[2];
    uint i = group * 8u + part;
    if (i >= p[0] * n) { return; }
    const device float* row = x + (i / n) * k;
    const device float* column = w + (i % n) * k;
    float acc = 0.0f;
    if (k % 4u == 0u) {
        const device float4* row4 = (const device float4*)row;
        const device float4* column4 = (const device float4*)column;
        for (uint b = lane; b < k / 4u; b += 32u) {
            float4 a = row4[b], c = column4[b];
            acc += a.x * c.x;
            acc += a.y * c.y;
            acc += a.z * c.z;
            acc += a.w * c.w;
        }
    } else {
        for (uint j = lane; j < k; j += 32u) {
            acc += row[j] * column[j];
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) { y[i] = acc; }
}

// D039 GPTQ 4-bit matmul, decoded while summing. One 256-thread group computes 32 adjacent outputs
// of one row: lane l of SIMD group g sums words r = g, g + 8, ... of output o = tile * 32 + l (so a
// SIMD group reads 32 adjacent words), then the 8 partial sums are added in order g = 0..7. Each
// output's summation order depends only on n, never on the row count (D046).
// p = [tokens, n, m, k, experts, per_slot]; y[t, o] = sum_i x[t, i] * scale[i / 128, o] * (q[i, o] - 8).
// k = 0 is the dense form. Otherwise output row t * k + j uses stacked expert slots[t * k + j],
// and with per_slot = 1 (D043) it reads input row t * k + j of x [tokens, k, n] instead of row t.
// With p[6] = 1 (D047) each expert is a separate pair of buffers, reached through table[expert];
// only where the weights are read changes, so results equal the stacked form's exactly.
struct GptqExpert { const device uint* qweight; const device half* scales; };
kernel void resident_gptq(const device float* x [[buffer(0)]], const device uint* qweight [[buffer(1)]], const device half* scales [[buffer(2)]], device float* y [[buffer(3)]], constant uint* p [[buffer(4)]], const device float* slots [[buffer(5)]], device atomic_uint* status [[buffer(6)]], constant GptqExpert* table [[buffer(7)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8][32];
    uint n = p[1], m = p[2], k = p[3];
    uint tiles = (m + 31u) / 32u;
    uint row_index = group / tiles, o = (group % tiles) * 32u + lane;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    uint token = row_index, expert = 0;
    if (k != 0) {
        token = row_index / k;
        float slot = slots[row_index];
        uint bits = as_type<uint>(slot);
        // The host's checks, as in resident_gather: a non-integer slot (a subnormal included) is
        // InvalidParameters, a slot outside [0, experts) is Key, and the first bad slot decides.
        // Every thread of the group sees the same slot, so the whole group returns together.
        bool fraction = !isfinite(slot) || floor(slot) != slot || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
        if (fraction || slot < 0.0f || slot >= float(p[4])) {
            if (o == 0 && part == 0) { atomic_fetch_max_explicit(status, ((0x40000000u - row_index) << 1) | (fraction ? 1u : 0u), memory_order_relaxed); }
            return;
        }
        expert = uint(slot);
        if (p[6] != 0u) {
            qweight = (const device uint*)table[expert].qweight;
            scales = (const device half*)table[expert].scales;
        } else {
            qweight += expert * (n / 8) * m;
            scales += expert * (n / 128) * m;
        }
    }
    const device float* row = x + (p[5] != 0u ? row_index : token) * n;
    float acc = 0.0f;
    if (o < m) {
        for (uint r = part; r < n / 8; r += 8u) {
            uint word = qweight[r * m + o];
            float scale = float(scales[(r / 16) * m + o]);
            for (uint j = 0; j < 8; ++j) {
                acc += row[8 * r + j] * (scale * float(int((word >> (4 * j)) & 15u) - 8));
            }
        }
    }
    partial[part][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && o < m) {
        float total = partial[0][lane];
        for (uint g = 1; g < 8; ++g) { total += partial[g][lane]; }
        y[row_index * m + o] = total;
    }
}

// resident_gptq for m a multiple of 4. A 256-thread group computes 16 adjacent outputs of one row:
// thread (part, lane) with part = t / 4 and lane = t % 4 computes outputs o..o+3 (o = tile * 16 +
// 4 lane) over word rows r = part, part + 64, ..., j in order, from one uint4 load per word row;
// then the 64 partial sums are added in order part = 0..63. Each output's summation order depends
// only on n, never on the row count (D046). Small groups keep narrow projections parallel.
kernel void resident_gptq4(const device float* x [[buffer(0)]], const device uint4* qweight [[buffer(1)]], const device half4* scales [[buffer(2)]], device float* y [[buffer(3)]], constant uint* p [[buffer(4)]], const device float* slots [[buffer(5)]], device atomic_uint* status [[buffer(6)]], constant GptqExpert* table [[buffer(7)]], uint group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float4 partial[64][4];
    uint part = t / 4u, lane = t % 4u;
    uint n = p[1], m = p[2], k = p[3];
    uint m4 = m / 4u;
    uint tiles = (m4 + 3u) / 4u;
    uint row_index = group / tiles, o4 = (group % tiles) * 4u + lane;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    uint token = row_index;
    if (k != 0) {
        token = row_index / k;
        float slot = slots[row_index];
        uint bits = as_type<uint>(slot);
        bool fraction = !isfinite(slot) || floor(slot) != slot || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
        if (fraction || slot < 0.0f || slot >= float(p[4])) {
            if (o4 == 0 && part == 0) { atomic_fetch_max_explicit(status, ((0x40000000u - row_index) << 1) | (fraction ? 1u : 0u), memory_order_relaxed); }
            return;
        }
        uint expert = uint(slot);
        if (p[6] != 0u) {
            qweight = (const device uint4*)table[expert].qweight;
            scales = (const device half4*)table[expert].scales;
        } else {
            qweight += expert * (n / 8) * m4;
            scales += expert * (n / 128) * m4;
        }
    }
    const device float* row = x + (p[5] != 0u ? row_index : token) * n;
    float4 acc = 0.0f;
    if (o4 < m4) {
        for (uint r = part; r < n / 8; r += 64u) {
            uint4 word = qweight[r * m4 + o4];
            float4 scale = float4(scales[(r / 16) * m4 + o4]);
            for (uint j = 0; j < 8; ++j) {
                // q - 8, exactly: the nibble in the low mantissa bits of 2^23, minus 2^23 + 8.
                float4 q = as_type<float4>(((word >> (4 * j)) & 15u) | 0x4B000000u) - 8388616.0f;
                acc += row[8 * r + j] * (scale * q);
            }
        }
    }
    partial[part][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && o4 < m4) {
        float4 total = partial[0][lane];
        for (uint g = 1; g < 64; ++g) { total += partial[g][lane]; }
        ((device float4*)(y + row_index * m))[o4] = total;
    }
}

// D052 affine 4-bit matmul in MLX's layout, decoded while summing. A 64-thread group computes 8
// adjacent outputs of one row; SIMD group g takes outputs o = tile * 8 + 4g .. + 3. Lane l reads each
// 32-input chunk c = l, l + 32, ... of x once and uses it for all four outputs: per output, the chunk
// (one uint4 of w[o], inside one 64-input group) adds scale * sum(x * q) + bias * sum(x); then
// simd_sum adds the lanes. Each output's summation order depends only on n, never on the row count
// (D046). p = [tokens, n, m, k, experts, per_slot]; w is u32 [m, n/8], scales and biases bf16
// [m, n/64]. Slots, per_slot, and the p[6] table follow resident_gptq; an entry adds the biases.
struct AffineExpert { const device uint* w; const device ushort* scales; const device ushort* biases; };
static inline float bf16_to_float(ushort h) { return as_type<float>(uint(h) << 16); }
kernel void resident_affine(const device float* x [[buffer(0)]], const device uint* w [[buffer(1)]], const device ushort* scales [[buffer(2)]], device float* y [[buffer(3)]], constant uint* p [[buffer(4)]], const device float* slots [[buffer(5)]], device atomic_uint* status [[buffer(6)]], constant AffineExpert* table [[buffer(7)]], const device ushort* biases [[buffer(8)]], uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]]) {
    uint n = p[1], m = p[2], k = p[3];
    uint tiles = (m + 7u) / 8u;
    uint row_index = group / tiles, tile = group % tiles, o0 = tile * 8u + part * 4u;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    uint token = row_index;
    if (k != 0) {
        token = row_index / k;
        float slot = slots[row_index];
        uint bits = as_type<uint>(slot);
        bool fraction = !isfinite(slot) || floor(slot) != slot || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
        if (fraction || slot < 0.0f || slot >= float(p[4])) {
            if (tile == 0 && part == 0 && lane == 0) { atomic_fetch_max_explicit(status, ((0x40000000u - row_index) << 1) | (fraction ? 1u : 0u), memory_order_relaxed); }
            return;
        }
        uint expert = uint(slot);
        if (p[6] != 0u) {
            w = table[expert].w;
            scales = table[expert].scales;
            biases = table[expert].biases;
        } else {
            w += expert * m * (n / 8);
            scales += expert * m * (n / 64);
            biases += expert * m * (n / 64);
        }
    }
    // The whole SIMD group shares o0, so it leaves together.
    if (o0 >= m) { return; }
    // Rows past m repeat the last row's reads; their sums are never written.
    uint last = m - 1u;
    const device uint4* wr[4];
    const device ushort* sr[4];
    const device ushort* br[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        uint o = min(o0 + r, last);
        wr[r] = (const device uint4*)(w + o * (n / 8));
        sr[r] = scales + o * (n / 64);
        br[r] = biases + o * (n / 64);
    }
    const device float4* row = (const device float4*)(x + (p[5] != 0u ? row_index : token) * n);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lane; c < n / 32u; c += 32u) {
        float4 xv[8];
        float xs = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            xv[i] = row[8u * c + i];
            xs += xv[i].x; xs += xv[i].y; xs += xv[i].z; xs += xv[i].w;
        }
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            uint4 word = wr[r][c];
            float xq = 0.0f;
            #pragma unroll
            for (uint v = 0; v < 4; ++v) {
                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    uint bits4 = word[v] >> (16u * h);
                    // The four nibbles, exactly: each in the low mantissa bits of 2^23, minus 2^23.
                    float4 q = as_type<float4>(uint4(bits4, bits4 >> 4, bits4 >> 8, bits4 >> 12) & 15u | 0x4B000000u) - 8388608.0f;
                    float4 a = xv[2u * v + h];
                    xq += a.x * q.x; xq += a.y * q.y; xq += a.z * q.z; xq += a.w * q.w;
                }
            }
            acc[r] += bf16_to_float(sr[r][c / 2u]) * xq + bf16_to_float(br[r][c / 2u]) * xs;
        }
    }
    uint rows = min(4u, m - o0);
    for (uint r = 0; r < rows; ++r) {
        float total = simd_sum(acc[r]);
        if (lane == 0) { y[row_index * m + o0 + r] = total; }
    }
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

// D053 strided copy: a view of any 2- or 4-byte dtype into a contiguous buffer, as 16-bit words.
// p = [words per element, ndim, offset, shape.., strides..] in elements. The host proved every
// element of the view lies inside the buffer.
kernel void resident_strided(const device ushort* a [[buffer(0)]], device ushort* y [[buffer(1)]], constant uint* p [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) { return; }
    uint words = p[0], ndim = p[1], src = p[2], rem = i / words;
    for (uint d = ndim; d-- > 0;) {
        uint x = rem % p[3 + d];
        rem /= p[3 + d];
        src += x * p[3 + ndim + d];
    }
    y[i] = a[src * words + i % words];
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

// D043 topk over the last axis of f32 [rows, width], one 256-thread group per row. Values compare
// as order-preserving integer keys of their bits, so subnormals are never flushed, and -0 keys as
// +0. p = [rows, width, k, write_indices]. A NaN anywhere in the row sets status 1.
static uint topk_key(uint bits) {
    if (bits == 0x80000000u) { bits = 0u; }
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

kernel void resident_topk(const device uint* x [[buffer(0)]], device uint* y [[buffer(1)]], constant uint* p [[buffer(2)]], device atomic_uint* status [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup uint keys[256];
    threadgroup uint index[256];
    threadgroup bool nan;
    uint width = p[1], k = p[2];
    const device uint* row = x + r * width;
    if (t == 0u) { nan = false; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < width; i += 256u) {
        if ((row[i] & 0x7fffffffu) > 0x7f800000u) { nan = true; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nan) {
        if (t == 0u) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
        return;
    }
    // Rank j takes the largest key ordered after rank j - 1 (a smaller key, or an equal key at a
    // higher position), and among equal keys the lowest position: each thread finds its best over
    // a strided share of the row, then the group reduces the candidates.
    uint last = 0u, last_key = 0u;
    for (uint j = 0; j < k; j++) {
        uint best = width, best_key = 0u;
        for (uint i = t; i < width; i += 256u) {
            uint key = topk_key(row[i]);
            bool after = j == 0u || key < last_key || (key == last_key && i > last);
            if (after && (best == width || key > best_key)) { best = i; best_key = key; }
        }
        keys[t] = best_key;
        index[t] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1) {
            if (t < stride) {
                uint other = index[t + stride], other_key = keys[t + stride];
                bool better = other != width && (index[t] == width || other_key > keys[t] || (other_key == keys[t] && other < index[t]));
                if (better) { keys[t] = other_key; index[t] = other; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        last = index[0];
        last_key = keys[0];
        if (t == 0u) { y[r * k + j] = p[3] != 0u ? as_type<uint>(float(last)) : row[last]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// resident_topk for rows up to 4,096 wide (the MoE router): one 32-lane SIMD group per row,
// reduced with shuffles instead of group barriers. (key, position) is a total order, so every lane
// ends with the same pick and the result equals the 256-thread kernel's.
kernel void resident_topk_simd(const device uint* x [[buffer(0)]], device uint* y [[buffer(1)]], constant uint* p [[buffer(2)]], device atomic_uint* status [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    uint width = p[1], k = p[2];
    const device uint* row = x + r * width;
    bool nan = false;
    for (uint i = t; i < width; i += 32u) { nan = nan || (row[i] & 0x7fffffffu) > 0x7f800000u; }
    if (simd_any(nan)) {
        if (t == 0u) { atomic_store_explicit(status, 1u, memory_order_relaxed); }
        return;
    }
    uint last = 0u, last_key = 0u;
    for (uint j = 0; j < k; j++) {
        uint best = width, best_key = 0u;
        for (uint i = t; i < width; i += 32u) {
            uint key = topk_key(row[i]);
            bool after = j == 0u || key < last_key || (key == last_key && i > last);
            if (after && (best == width || key > best_key)) { best = i; best_key = key; }
        }
        for (uint mask = 16u; mask > 0u; mask >>= 1) {
            uint other = simd_shuffle_xor(best, mask), other_key = simd_shuffle_xor(best_key, mask);
            bool better = other != width && (best == width || other_key > best_key || (other_key == best_key && other < best));
            if (better) { best = other; best_key = other_key; }
        }
        last = best;
        last_key = best_key;
        if (t == 0u) { y[r * k + j] = p[3] != 0u ? as_type<uint>(float(last)) : row[last]; }
    }
}

kernel void resident_cast_f16_f32(const device half* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { y[i] = float(x[i]); }
}

// D046 rms_norm along the last axis of f32 [rows, n], one 256-thread group per row. Thread t sums
// the squares of elements t, t + 256, ... in order, then the group adds the 256 partial sums in a
// fixed tree, so a row's result never depends on the row count. p = [n, eps bits, f16 weight].
kernel void resident_rms_norm(const device float* x [[buffer(0)]], const device uchar* w [[buffer(1)]], device float* y [[buffer(2)]], constant uint* p [[buffer(3)]], uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float partial[256];
    uint n = p[0];
    float eps = as_type<float>(p[1]);
    const device float* row = x + r * n;
    float s = 0.0f;
    for (uint i = t; i < n; i += 256u) { s += row[i] * row[i]; }
    partial[t] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (t < stride) { partial[t] += partial[t + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float d = sqrt(partial[0] / float(n) + eps);
    for (uint i = t; i < n; i += 256u) {
        float wi = p[2] != 0u ? float(((const device half*)w)[i]) : ((const device float*)w)[i];
        y[r * n + i] = row[i] / d * wi;
    }
}

// D046 silu_mul: g / (1 + exp(-g)) * u element by element.
kernel void resident_silu_mul(const device float* g [[buffer(0)]], const device float* u [[buffer(1)]], device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { y[i] = g[i] / (1.0f + exp(-g[i])) * u[i]; }
}
