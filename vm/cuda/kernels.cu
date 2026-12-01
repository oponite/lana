// D058: the CUDA kernels, ported from vm/metal/matmul.metal with the same arithmetic and the same
// status codes. build.rs compiles this file to PTX with nvcc (flush-to-zero, no fused multiply-add,
// IEEE division and square root), and the VM loads the PTX through the CUDA driver at run time.
// Each kernel's parameters follow its Metal buffer order; `p` arrays are passed by value.

#include <stdint.h>
#include <cuda_fp16.h>

// Metal's `constant uint* p`, passed by value (at most 100 words).
struct Params { unsigned p[100]; };

extern "C" {

// docs/authority/SPEC.md tensor contract section 5: one thread per output element, fixed reduction order.
__global__ void sgemm(const float* A, const float* B, float* C, unsigned M, unsigned K, unsigned N) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) { return; }
    float acc = 0.0f;
    for (unsigned p = 0; p < K; ++p) {
        acc += A[row * K + p] * B[p * N + col];
    }
    C[row * N + col] = acc;
}

// op uses the tensor_unary_math codes: 0 exp, 2 sqrt, 3 relu, 4 step (relu's mask, D063). Rejections mirror the host's f64 checks.
__global__ void resident_unary(const float* x, float* y, unsigned n, unsigned* status, unsigned op) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    float v = x[i];
    bool reject;
    if (op == 0) {
        reject = isnan(v) || v > __uint_as_float(0x44317217u);
        y[i] = expf(v);
    } else if (op == 2) {
        reject = isnan(v) || isinf(v) || __float_as_uint(v) > 0x80000000u;
        y[i] = sqrtf(v);
    } else if (op == 4) {
        unsigned b = __float_as_uint(v);
        reject = isnan(v);
        y[i] = (b != 0u && b <= 0x7f800000u) ? 1.0f : 0.0f;
    } else {
        y[i] = fmaxf(v, 0.0f);
        reject = !isfinite(y[i]);
    }
    if (reject) { atomicExch(status, 1u); }
}

// Broadcast add/sub/mul/div; p = [op, ndim, a_offset, b_offset, shape.., a_strides.., b_strides..].
__global__ void resident_binary(const float* a, const float* b, float* y, Params params, unsigned* status, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const unsigned* p = params.p;
    unsigned op = p[0], ndim = p[1], ai = p[2], bi = p[3], rem = i;
    for (unsigned d = ndim; d-- > 0;) {
        unsigned x = rem % p[4 + d];
        rem /= p[4 + d];
        ai += x * p[4 + ndim + d];
        bi += x * p[4 + 2 * ndim + d];
    }
    float x = a[ai], z = b[bi];
    // Bitwise: only true zeros are rejected, matching the host; subnormals are not zero.
    if (op == 3 && (__float_as_uint(z) & 0x7fffffffu) == 0u) { atomicExch(status, 1u); }
    y[i] = op == 0 ? __fadd_rn(x, z) : op == 1 ? __fsub_rn(x, z) : op == 2 ? __fmul_rn(x, z) : __fdiv_rn(x, z);
}

}  // extern "C"

#define LANA_INF __int_as_float(0x7f800000)

__device__ static inline float load(const float* p, size_t i) { return p[i]; }
__device__ static inline float load(const __half* p, size_t i) { return __half2float(p[i]); }
__device__ static inline float half_bits(unsigned short h) { return __half2float(__ushort_as_half(h)); }
__device__ static inline float bf16_to_float(unsigned short h) { return __uint_as_float((unsigned)h << 16); }

// simd_sum: a butterfly over the warp; every lane adds the same pairs, so every lane ends equal.
__device__ static inline float warp_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, mask); }
    return v;
}

// Combine one value per thread across the 256-thread group; every thread returns the group result.
__device__ static float group_reduce(float* scratch, unsigned t, float v, unsigned how) {
    scratch[t] = v;
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (t < s) {
            float a = scratch[t], b = scratch[t + s];
            scratch[t] = how == 0 ? a + b : how == 2 ? fmaxf(a, b) : fminf(a, b);
        }
        __syncthreads();
    }
    float result = scratch[0];
    __syncthreads();
    return result;
}

// D042/D049 attention, as in matmul.metal (the matrix-unit tile kernels are Apple-only).
struct AttentionSlice { const unsigned char* k; const unsigned char* v; };

template <typename KV>
__device__ static void attention_rows(const KV* k, const KV* v, const unsigned* p, const AttentionSlice* table, unsigned start, const KV*& ks, const KV*& vs) {
    if (p[5] != 0u) {
        ks = (const KV*)table[start / 256].k;
        vs = (const KV*)table[start / 256].v;
    } else {
        ks = k + (size_t)start * p[2] * p[3];
        vs = v + (size_t)start * p[2] * p[3];
    }
}

template <typename KV>
__device__ static void attention_slice(const float* query, const KV* k, const KV* v, unsigned kv_heads, unsigned kv, unsigned d, unsigned last, unsigned start, unsigned t, float* scratch, float* weights, float& m, float& z, float& a) {
    float scale = 1.0f / sqrtf((float)d);
    unsigned j = start + t;
    bool valid = j <= last;
    float s = -LANA_INF;
    if (valid) {
        const KV* key = k + ((size_t)t * kv_heads + kv) * d;
        float dot = 0.0f;
        for (unsigned e = 0; e < d; ++e) { dot = fmaf(query[e], load(key, e), dot); }
        s = dot * scale;
    }
    m = group_reduce(scratch, t, s, 2);
    float w = valid ? expf(s - m) : 0.0f;
    weights[t] = w;
    z = group_reduce(scratch, t, w, 0);
    a = 0.0f;
    if (t < d) {
        unsigned count = min(256u, last + 1 - start);
        for (unsigned i = 0; i < count; ++i) { a = fmaf(weights[i], load(v, ((size_t)i * kv_heads + kv) * d + t), a); }
    }
    __syncthreads();
}

__device__ static void attention_fold(float& M, float& Z, float& A, float m, float z, float a) {
    float next = fmaxf(M, m);
    float r = expf(M - next), q = expf(m - next);
    Z = fmaf(Z, r, z * q);
    A = fmaf(A, r, a * q);
    M = next;
}

template <typename KV>
__device__ static void attention_group(const float* q, const KV* k, const KV* v, const float* positions, float* y, const unsigned* p, const AttentionSlice* table) {
    __shared__ float scratch[256];
    __shared__ float weights[256];
    unsigned group = blockIdx.x, t = threadIdx.x;
    unsigned heads = p[1], kv_heads = p[2], d = p[3];
    unsigned token = group / heads, kv = (group % heads) / (heads / kv_heads);
    unsigned last = (unsigned)positions[token];
    const float* query = q + (size_t)group * d;
    float M = -LANA_INF, Z = 0.0f, A = 0.0f;
    for (unsigned start = 0; start <= last; start += 256) {
        float m, z, a;
        const KV* ks;
        const KV* vs;
        attention_rows<KV>(k, v, p, table, start, ks, vs);
        attention_slice<KV>(query, ks, vs, kv_heads, kv, d, last, start, t, scratch, weights, m, z, a);
        attention_fold(M, Z, A, m, z, a);
    }
    if (t < d) { y[(size_t)group * d + t] = A / Z; }
}

__device__ static void group_reduce_heads(float* scratch, unsigned t, unsigned g, float* v, unsigned how) {
    for (unsigned h = 0; h < g; ++h) { scratch[h * 256 + t] = v[h]; }
    __syncthreads();
    for (unsigned s = 128; s > 0; s >>= 1) {
        if (t < s) {
            for (unsigned h = 0; h < g; ++h) {
                float a = scratch[h * 256 + t], b = scratch[h * 256 + t + s];
                scratch[h * 256 + t] = how == 0 ? a + b : fmaxf(a, b);
            }
        }
        __syncthreads();
    }
    for (unsigned h = 0; h < g; ++h) { v[h] = scratch[h * 256]; }
    __syncthreads();
}

template <typename KV>
__device__ static void attention_heads(const float* q, const KV* k, const KV* v, const float* positions, float* y, const unsigned* p, const AttentionSlice* table) {
    __shared__ float queries[8 * 256];
    __shared__ float scratch[8 * 256];
    __shared__ float weights[8 * 256];
    unsigned group = blockIdx.x, t = threadIdx.x;
    unsigned heads = p[1], kv_heads = p[2], d = p[3], g = heads / kv_heads;
    unsigned token = group / kv_heads, kv = group % kv_heads;
    unsigned last = (unsigned)positions[token];
    const float* first = q + ((size_t)token * heads + kv * g) * d;
    for (unsigned i = t; i < g * d; i += 256) { queries[i] = first[i]; }
    __syncthreads();
    float scale = 1.0f / sqrtf((float)d);
    float M[8], Z[8], A[8];
    for (unsigned h = 0; h < g; ++h) { M[h] = -LANA_INF; Z[h] = 0.0f; A[h] = 0.0f; }
    for (unsigned start = 0; start <= last; start += 256) {
        const KV* ks;
        const KV* vs;
        attention_rows<KV>(k, v, p, table, start, ks, vs);
        unsigned j = start + t;
        bool valid = j <= last;
        float s[8];
        for (unsigned h = 0; h < g; ++h) { s[h] = -LANA_INF; }
        if (valid) {
            const KV* key = ks + ((size_t)t * kv_heads + kv) * d;
            float dot[8];
            for (unsigned h = 0; h < g; ++h) { dot[h] = 0.0f; }
            for (unsigned e = 0; e < d; ++e) {
                float x = load(key, e);
                for (unsigned h = 0; h < g; ++h) { dot[h] = fmaf(queries[h * d + e], x, dot[h]); }
            }
            for (unsigned h = 0; h < g; ++h) { s[h] = dot[h] * scale; }
        }
        float m[8], z[8], a[8];
        for (unsigned h = 0; h < g; ++h) { m[h] = s[h]; }
        group_reduce_heads(scratch, t, g, m, 2);
        for (unsigned h = 0; h < g; ++h) {
            z[h] = valid ? expf(s[h] - m[h]) : 0.0f;
            weights[h * 256 + t] = z[h];
        }
        group_reduce_heads(scratch, t, g, z, 0);
        for (unsigned h = 0; h < g; ++h) { a[h] = 0.0f; }
        if (t < d) {
            unsigned count = min(256u, last + 1 - start);
            for (unsigned i = 0; i < count; ++i) {
                float x = load(vs, ((size_t)i * kv_heads + kv) * d + t);
                for (unsigned h = 0; h < g; ++h) { a[h] = fmaf(weights[h * 256 + i], x, a[h]); }
            }
        }
        __syncthreads();
        for (unsigned h = 0; h < g; ++h) { attention_fold(M[h], Z[h], A[h], m[h], z[h], a[h]); }
    }
    if (t < d) {
        for (unsigned h = 0; h < g; ++h) { y[((size_t)token * heads + kv * g + h) * d + t] = A[h] / Z[h]; }
    }
}

template <typename KV>
__device__ static void attention_split(const float* q, const KV* k, const KV* v, const float* positions, float* partial, const unsigned* p, const AttentionSlice* table) {
    __shared__ float scratch[256];
    __shared__ float weights[256];
    unsigned group = blockIdx.x, t = threadIdx.x;
    unsigned heads = p[1], kv_heads = p[2], d = p[3], slices = (p[4] + 255) / 256;
    unsigned row = group / slices, slice = group % slices;
    unsigned token = row / heads, kv = (row % heads) / (heads / kv_heads);
    unsigned last = (unsigned)positions[token];
    unsigned start = slice * 256;
    if (start > last) { return; }
    float m, z, a;
    const KV* ks;
    const KV* vs;
    attention_rows<KV>(k, v, p, table, start, ks, vs);
    attention_slice<KV>(q + (size_t)row * d, ks, vs, kv_heads, kv, d, last, start, t, scratch, weights, m, z, a);
    float* out = partial + (size_t)group * (d + 2);
    if (t == 0) { out[0] = m; out[1] = z; }
    if (t < d) { out[2 + t] = a; }
}

// rows `token` uses of a stacked or listed (D047) expert; false when the slot is bad, after
// recording the host's error as resident_gather does. Uniform across the group.
__device__ static bool expert_slot(const float* slots, unsigned row_index, unsigned experts, bool reporter, unsigned* status, unsigned& expert) {
    float slot = slots[row_index];
    unsigned bits = __float_as_uint(slot);
    bool fraction = !isfinite(slot) || floorf(slot) != slot || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
    if (fraction || slot < 0.0f || slot >= (float)experts) {
        if (reporter) { atomicMax(status, ((0x40000000u - row_index) << 1) | (fraction ? 1u : 0u)); }
        return false;
    }
    expert = (unsigned)slot;
    return true;
}

struct GptqExpert { const unsigned* qweight; const unsigned short* scales; };
struct AffineExpert { const unsigned* w; const unsigned short* scales; const unsigned short* biases; };

__device__ static unsigned topk_key(unsigned bits) {
    if (bits == 0x80000000u) { bits = 0u; }
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

// f32 x [tokens, k] times the transpose of a row-major weight [n, k]; p = [tokens, k, n]. One warp
// per output, eight per 256-thread group; lane l sums 4-element blocks l, l + 32, ... in index order.
template <typename W>
__device__ static void matmul_t(const float* x, const W* w, float* y, const unsigned* p) {
    unsigned k = p[1], n = p[2];
    unsigned lane = threadIdx.x % 32u, part = threadIdx.x / 32u;
    unsigned i = blockIdx.x * 8u + part;
    if (i >= p[0] * n) { return; }
    const float* row = x + (size_t)(i / n) * k;
    const W* column = w + (size_t)(i % n) * k;
    float acc = 0.0f;
    if (k % 4u == 0u) {
        for (unsigned b = lane; b < k / 4u; b += 32u) {
            for (unsigned e = 0; e < 4; ++e) { acc += row[4 * b + e] * load(column, 4 * b + e); }
        }
    } else {
        for (unsigned j = lane; j < k; j += 32u) { acc += row[j] * load(column, j); }
    }
    acc = warp_sum(acc);
    if (lane == 0) { y[i] = acc; }
}
extern "C" {

__global__ void resident_attention_heads_f32(const float* q, const float* k, const float* v, const float* positions, float* y, Params p, const AttentionSlice* table) {
    attention_heads<float>(q, k, v, positions, y, p.p, table);
}
__global__ void resident_attention_heads_f16(const float* q, const __half* k, const __half* v, const float* positions, float* y, Params p, const AttentionSlice* table) {
    attention_heads<__half>(q, k, v, positions, y, p.p, table);
}
__global__ void resident_attention_f32(const float* q, const float* k, const float* v, const float* positions, float* y, Params p, const AttentionSlice* table) {
    attention_group<float>(q, k, v, positions, y, p.p, table);
}
__global__ void resident_attention_f16(const float* q, const __half* k, const __half* v, const float* positions, float* y, Params p, const AttentionSlice* table) {
    attention_group<__half>(q, k, v, positions, y, p.p, table);
}
__global__ void resident_attention_split_f32(const float* q, const float* k, const float* v, const float* positions, float* partial, Params p, const AttentionSlice* table) {
    attention_split<float>(q, k, v, positions, partial, p.p, table);
}
__global__ void resident_attention_split_f16(const float* q, const __half* k, const __half* v, const float* positions, float* partial, Params p, const AttentionSlice* table) {
    attention_split<__half>(q, k, v, positions, partial, p.p, table);
}

// Split form, step 2: one thread per output element folds its row's slices in key order.
__global__ void resident_attention_combine(const float* partial, const float* positions, float* y, Params params) {
    const unsigned* p = params.p;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned heads = p[1], d = p[3], slices = (p[4] + 255) / 256;
    if (i >= p[0] * heads * d) { return; }
    unsigned row = i / d, e = i % d;
    unsigned last = (unsigned)positions[row / heads];
    float M = -LANA_INF, Z = 0.0f, A = 0.0f;
    for (unsigned slice = 0; slice * 256 <= last; ++slice) {
        const float* in = partial + ((size_t)row * slices + slice) * (d + 2);
        attention_fold(M, Z, A, in[0], in[1], in[2 + e]);
    }
    y[i] = A / Z;
}

// One 256-thread group per row; op is the tensor_reduce code (0 sum, 1 mean, 2 max, 3 min) or 4 softmax.
__global__ void resident_reduce(const float* x, float* y, Params params, unsigned* status) {
    __shared__ float scratch[256];
    const unsigned* p = params.p;
    unsigned row = blockIdx.x, t = threadIdx.x;
    unsigned op = p[0], k = p[1], inner = p[2];
    const float* r = x + ((size_t)(row / inner) * k) * inner + row % inner;
    float acc = op == 2 || op == 4 ? -LANA_INF : op == 3 ? LANA_INF : 0.0f;
    for (unsigned j = t; j < k; j += 256) {
        float v = r[(size_t)j * inner];
        if (op == 4 ? isnan(v) || v == LANA_INF : !isfinite(v)) { atomicExch(status, 1u); }
        acc = op == 2 || op == 4 ? fmaxf(acc, v) : op == 3 ? fminf(acc, v) : fmaxf(acc, fabsf(v));
    }
    acc = group_reduce(scratch, t, acc, op == 3 ? 3 : 2);
    if (op == 4) {
        if (acc == -LANA_INF) {
            atomicExch(status, 1u);
            return;
        }
        float total = 0.0f;
        for (unsigned j = t; j < k; j += 256) { total += expf(r[j] - acc); }
        total = group_reduce(scratch, t, total, 0);
        for (unsigned j = t; j < k; j += 256) { y[(size_t)row * k + j] = expf(r[j] - acc) / total; }
        return;
    }
    if (op >= 2) {
        if (t == 0) { y[row] = acc; }
        return;
    }
    int e = acc > 0.0f ? ilogbf(acc) : 0;
    float sum = 0.0f;
    for (unsigned j = t; j < k; j += 256) { sum += ldexpf(r[(size_t)j * inner], -e); }
    sum = group_reduce(scratch, t, sum, 0);
    if (t == 0) { y[row] = ldexpf(op == 1 ? sum / (float)k : sum, e); }
}

// resident_reduce for short rows (k <= 32, not softmax): one thread per output.
__global__ void resident_reduce_narrow(const float* x, float* y, Params params, unsigned* status, unsigned rows) {
    const unsigned* p = params.p;
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    unsigned op = p[0], k = p[1], inner = p[2];
    const float* r = x + ((size_t)(row / inner) * k) * inner + row % inner;
    float acc = op == 2 ? -LANA_INF : op == 3 ? LANA_INF : 0.0f;
    for (unsigned j = 0; j < k; j++) {
        float v = r[(size_t)j * inner];
        if (!isfinite(v)) { atomicExch(status, 1u); }
        acc = op == 2 ? fmaxf(acc, v) : op == 3 ? fminf(acc, v) : fmaxf(acc, fabsf(v));
    }
    if (op >= 2) {
        y[row] = acc;
        return;
    }
    int e = acc > 0.0f ? ilogbf(acc) : 0;
    float sum = 0.0f;
    for (unsigned j = 0; j < k; j++) { sum += ldexpf(r[(size_t)j * inner], -e); }
    y[row] = ldexpf(op == 1 ? sum / (float)k : sum, e);
}

// Copies 16-bit words; p = [table rows, words per row]; ids are f32.
__global__ void resident_gather(const unsigned short* table, const float* ids, unsigned short* y, Params params, unsigned* status, unsigned n) {
    const unsigned* p = params.p;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    unsigned words = p[1], r = i / words, c = i % words;
    float id = ids[r];
    unsigned bits = __float_as_uint(id);
    bool fraction = !isfinite(id) || floorf(id) != id || ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u);
    float rows = (float)p[0];
    if (id < 0.0f) { id += rows; }
    if (fraction || id < 0.0f || id >= rows) {
        if (c == 0) { atomicMax(status, ((0x40000000u - r) << 1) | (fraction ? 1u : 0u)); }
        return;
    }
    y[i] = table[(unsigned)id * words + c];
}

__global__ void resident_matmul_f16t(const float* x, const __half* w, float* y, Params p) { matmul_t<__half>(x, w, y, p.p); }
__global__ void resident_matmul_f32t(const float* x, const float* w, float* y, Params p) { matmul_t<float>(x, w, y, p.p); }

// D039 GPTQ, one 256-thread group per 32 adjacent outputs of one row; p = [tokens, n, m, k, experts, per_slot, listed].
__global__ void resident_gptq(const float* x, const unsigned* qweight, const unsigned short* scales, float* y, Params params, const float* slots, unsigned* status, const GptqExpert* table) {
    __shared__ float partial[8][32];
    const unsigned* p = params.p;
    unsigned lane = threadIdx.x % 32u, part = threadIdx.x / 32u;
    unsigned n = p[1], m = p[2], k = p[3];
    unsigned tiles = (m + 31u) / 32u;
    unsigned row_index = blockIdx.x / tiles, o = (blockIdx.x % tiles) * 32u + lane;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    unsigned token = row_index;
    if (k != 0) {
        token = row_index / k;
        unsigned expert;
        if (!expert_slot(slots, row_index, p[4], o == 0 && part == 0, status, expert)) { return; }
        if (p[6] != 0u) {
            qweight = table[expert].qweight;
            scales = table[expert].scales;
        } else {
            qweight += (size_t)expert * (n / 8) * m;
            scales += (size_t)expert * (n / 128) * m;
        }
    }
    const float* row = x + (size_t)(p[5] != 0u ? row_index : token) * n;
    float acc = 0.0f;
    if (o < m) {
        for (unsigned r = part; r < n / 8; r += 8u) {
            unsigned word = qweight[r * m + o];
            float scale = half_bits(scales[(r / 16) * m + o]);
            for (unsigned j = 0; j < 8; ++j) {
                acc += row[8 * r + j] * (scale * (float)((int)((word >> (4 * j)) & 15u) - 8));
            }
        }
    }
    partial[part][lane] = acc;
    __syncthreads();
    if (part == 0 && o < m) {
        float total = partial[0][lane];
        for (unsigned g = 1; g < 8; ++g) { total += partial[g][lane]; }
        y[(size_t)row_index * m + o] = total;
    }
}

// resident_gptq for m a multiple of 4: one 256-thread group per 16 outputs, 4 per thread.
__global__ void resident_gptq4(const float* x, const uint4* qweight, const ushort4* scales, float* y, Params params, const float* slots, unsigned* status, const GptqExpert* table) {
    __shared__ float4 partial[64][4];
    const unsigned* p = params.p;
    unsigned t = threadIdx.x, part = t / 4u, lane = t % 4u;
    unsigned n = p[1], m = p[2], k = p[3];
    unsigned m4 = m / 4u;
    unsigned tiles = (m4 + 3u) / 4u;
    unsigned row_index = blockIdx.x / tiles, o4 = (blockIdx.x % tiles) * 4u + lane;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    unsigned token = row_index;
    if (k != 0) {
        token = row_index / k;
        unsigned expert;
        if (!expert_slot(slots, row_index, p[4], o4 == 0 && part == 0, status, expert)) { return; }
        if (p[6] != 0u) {
            qweight = (const uint4*)table[expert].qweight;
            scales = (const ushort4*)table[expert].scales;
        } else {
            qweight += (size_t)expert * (n / 8) * m4;
            scales += (size_t)expert * (n / 128) * m4;
        }
    }
    const float* row = x + (size_t)(p[5] != 0u ? row_index : token) * n;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (o4 < m4) {
        for (unsigned r = part; r < n / 8; r += 64u) {
            uint4 word = qweight[r * m4 + o4];
            ushort4 sh = scales[(r / 16) * m4 + o4];
            float4 scale = make_float4(half_bits(sh.x), half_bits(sh.y), half_bits(sh.z), half_bits(sh.w));
            for (unsigned j = 0; j < 8; ++j) {
                // q - 8, exactly: the nibble in the low mantissa bits of 2^23, minus 2^23 + 8.
                unsigned s = 4 * j;
                float xr = row[8 * r + j];
                acc.x += xr * (scale.x * (__uint_as_float(((word.x >> s) & 15u) | 0x4B000000u) - 8388616.0f));
                acc.y += xr * (scale.y * (__uint_as_float(((word.y >> s) & 15u) | 0x4B000000u) - 8388616.0f));
                acc.z += xr * (scale.z * (__uint_as_float(((word.z >> s) & 15u) | 0x4B000000u) - 8388616.0f));
                acc.w += xr * (scale.w * (__uint_as_float(((word.w >> s) & 15u) | 0x4B000000u) - 8388616.0f));
            }
        }
    }
    partial[part][lane] = acc;
    __syncthreads();
    if (part == 0 && o4 < m4) {
        float4 total = partial[0][lane];
        for (unsigned g = 1; g < 64; ++g) {
            total.x += partial[g][lane].x; total.y += partial[g][lane].y;
            total.z += partial[g][lane].z; total.w += partial[g][lane].w;
        }
        ((float4*)(y + (size_t)row_index * m))[o4] = total;
    }
}

// D052 affine 4-bit matmul in MLX's layout: a 64-thread group computes 8 adjacent outputs of one
// row; warp g takes outputs tile * 8 + 4g .. + 3.
__global__ void resident_affine(const float* x, const unsigned* w, const unsigned short* scales, float* y, Params params, const float* slots, unsigned* status, const AffineExpert* table, const unsigned short* biases) {
    const unsigned* p = params.p;
    unsigned lane = threadIdx.x % 32u, part = threadIdx.x / 32u;
    unsigned n = p[1], m = p[2], k = p[3];
    unsigned tiles = (m + 7u) / 8u;
    unsigned row_index = blockIdx.x / tiles, tile = blockIdx.x % tiles, o0 = tile * 8u + part * 4u;
    if (row_index >= p[0] * max(k, 1u)) { return; }
    unsigned token = row_index;
    if (k != 0) {
        token = row_index / k;
        unsigned expert;
        if (!expert_slot(slots, row_index, p[4], tile == 0 && part == 0 && lane == 0, status, expert)) { return; }
        if (p[6] != 0u) {
            w = table[expert].w;
            scales = table[expert].scales;
            biases = table[expert].biases;
        } else {
            w += (size_t)expert * m * (n / 8);
            scales += (size_t)expert * m * (n / 64);
            biases += (size_t)expert * m * (n / 64);
        }
    }
    if (o0 >= m) { return; }
    unsigned last = m - 1u;
    const uint4* wr[4];
    const unsigned short* sr[4];
    const unsigned short* br[4];
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        unsigned o = min(o0 + r, last);
        wr[r] = (const uint4*)(w + (size_t)o * (n / 8));
        sr[r] = scales + (size_t)o * (n / 64);
        br[r] = biases + (size_t)o * (n / 64);
    }
    const float4* row = (const float4*)(x + (size_t)(p[5] != 0u ? row_index : token) * n);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned c = lane; c < n / 32u; c += 32u) {
        float xv[32];
        float xs = 0.0f;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            float4 f = row[8u * c + i];
            xv[4 * i] = f.x; xv[4 * i + 1] = f.y; xv[4 * i + 2] = f.z; xv[4 * i + 3] = f.w;
            xs += f.x; xs += f.y; xs += f.z; xs += f.w;
        }
        #pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            uint4 word = wr[r][c];
            unsigned words[4] = {word.x, word.y, word.z, word.w};
            float xq = 0.0f;
            #pragma unroll
            for (unsigned v = 0; v < 4; ++v) {
                #pragma unroll
                for (unsigned h = 0; h < 2; ++h) {
                    unsigned bits4 = words[v] >> (16u * h);
                    #pragma unroll
                    for (unsigned e = 0; e < 4; ++e) {
                        // The nibble, exactly: in the low mantissa bits of 2^23, minus 2^23.
                        float q = __uint_as_float(((bits4 >> (4u * e)) & 15u) | 0x4B000000u) - 8388608.0f;
                        xq += xv[4 * (2u * v + h) + e] * q;
                    }
                }
            }
            acc[r] += bf16_to_float(sr[r][c / 2u]) * xq + bf16_to_float(br[r][c / 2u]) * xs;
        }
    }
    unsigned rows = min(4u, m - o0);
    for (unsigned r = 0; r < rows; ++r) {
        float total = warp_sum(acc[r]);
        if (lane == 0) { y[(size_t)row_index * m + o0 + r] = total; }
    }
}

// F32 to F16 with round-to-nearest-even; overflow becomes infinity, as on the host.
__global__ void resident_cast_f32_f16(const float* x, __half* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = __float2half_rn(x[i]); }
}

__global__ void resident_cast_f16_f32(const __half* x, float* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = __half2float(x[i]); }
}

// D042 concat as 16-bit words; p = [outer, a_words, b_words].
__global__ void resident_concat(const unsigned short* a, const unsigned short* b, unsigned short* y, Params params, unsigned n) {
    const unsigned* p = params.p;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    unsigned aw = p[1], bw = p[2], row = aw + bw;
    unsigned o = i / row, c = i % row;
    y[i] = c < aw ? a[(size_t)o * aw + c] : b[(size_t)o * bw + c - aw];
}

// D053 strided copy as 16-bit words; p = [words per element, ndim, offset, shape.., strides..].
__global__ void resident_strided(const unsigned short* a, unsigned short* y, Params params, unsigned n) {
    const unsigned* p = params.p;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    unsigned words = p[0], ndim = p[1], src = p[2], rem = i / words;
    for (unsigned d = ndim; d-- > 0;) {
        unsigned x = rem % p[3 + d];
        rem /= p[3 + d];
        src += x * p[3 + ndim + d];
    }
    y[i] = a[(size_t)src * words + i % words];
}

// D042 rope with half-split pairing; p = [tokens, heads, pairs]; table holds (cos, sin) per (token, pair).
__global__ void resident_rope(const float* x, const float2* table, float* y, Params params) {
    const unsigned* p = params.p;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned heads = p[1], pairs = p[2];
    if (i >= p[0] * heads * pairs) { return; }
    unsigned j = i % pairs, row = i / pairs;
    float2 cs = table[(row / heads) * pairs + j];
    size_t first = (size_t)row * 2 * pairs + j, second = first + pairs;
    float a = x[first], b = x[second];
    y[first] = a * cs.x - b * cs.y;
    y[second] = b * cs.x + a * cs.y;
}

// D043 topk over the last axis of f32 [rows, width], one 256-thread group per row; p = [rows, width, k, write_indices].
__global__ void resident_topk(const unsigned* x, unsigned* y, Params params, unsigned* status) {
    __shared__ unsigned keys[256];
    __shared__ unsigned index[256];
    __shared__ bool has_nan;
    const unsigned* p = params.p;
    unsigned r = blockIdx.x, t = threadIdx.x;
    unsigned width = p[1], k = p[2];
    const unsigned* row = x + (size_t)r * width;
    if (t == 0u) { has_nan = false; }
    __syncthreads();
    for (unsigned i = t; i < width; i += 256u) {
        if ((row[i] & 0x7fffffffu) > 0x7f800000u) { has_nan = true; }
    }
    __syncthreads();
    if (has_nan) {
        if (t == 0u) { atomicExch(status, 1u); }
        return;
    }
    unsigned last = 0u, last_key = 0u;
    for (unsigned j = 0; j < k; j++) {
        unsigned best = width, best_key = 0u;
        for (unsigned i = t; i < width; i += 256u) {
            unsigned key = topk_key(row[i]);
            bool after = j == 0u || key < last_key || (key == last_key && i > last);
            if (after && (best == width || key > best_key)) { best = i; best_key = key; }
        }
        keys[t] = best_key;
        index[t] = best;
        __syncthreads();
        for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
            if (t < stride) {
                unsigned other = index[t + stride], other_key = keys[t + stride];
                bool better = other != width && (index[t] == width || other_key > keys[t] || (other_key == keys[t] && other < index[t]));
                if (better) { keys[t] = other_key; index[t] = other; }
            }
            __syncthreads();
        }
        last = index[0];
        last_key = keys[0];
        if (t == 0u) { y[(size_t)r * k + j] = p[3] != 0u ? __float_as_uint((float)last) : row[last]; }
        __syncthreads();
    }
}

// resident_topk for rows up to 4,096 wide: one warp per row, reduced with shuffles.
__global__ void resident_topk_simd(const unsigned* x, unsigned* y, Params params, unsigned* status) {
    const unsigned* p = params.p;
    unsigned r = blockIdx.x, t = threadIdx.x;
    unsigned width = p[1], k = p[2];
    const unsigned* row = x + (size_t)r * width;
    bool has_nan = false;
    for (unsigned i = t; i < width; i += 32u) { has_nan = has_nan || (row[i] & 0x7fffffffu) > 0x7f800000u; }
    if (__any_sync(0xffffffffu, has_nan)) {
        if (t == 0u) { atomicExch(status, 1u); }
        return;
    }
    unsigned last = 0u, last_key = 0u;
    for (unsigned j = 0; j < k; j++) {
        unsigned best = width, best_key = 0u;
        for (unsigned i = t; i < width; i += 32u) {
            unsigned key = topk_key(row[i]);
            bool after = j == 0u || key < last_key || (key == last_key && i > last);
            if (after && (best == width || key > best_key)) { best = i; best_key = key; }
        }
        for (unsigned mask = 16u; mask > 0u; mask >>= 1) {
            unsigned other = __shfl_xor_sync(0xffffffffu, best, mask), other_key = __shfl_xor_sync(0xffffffffu, best_key, mask);
            bool better = other != width && (best == width || other_key > best_key || (other_key == best_key && other < best));
            if (better) { best = other; best_key = other_key; }
        }
        last = best;
        last_key = best_key;
        if (t == 0u) { y[(size_t)r * k + j] = p[3] != 0u ? __float_as_uint((float)last) : row[last]; }
    }
}

// D046 rms_norm along the last axis of f32 [rows, n]; p = [n, eps bits, f16 weight].
__global__ void resident_rms_norm(const float* x, const unsigned char* w, float* y, Params params) {
    __shared__ float partial[256];
    const unsigned* p = params.p;
    unsigned r = blockIdx.x, t = threadIdx.x;
    unsigned n = p[0];
    float eps = __uint_as_float(p[1]);
    const float* row = x + (size_t)r * n;
    float s = 0.0f;
    for (unsigned i = t; i < n; i += 256u) { s += row[i] * row[i]; }
    partial[t] = s;
    __syncthreads();
    for (unsigned stride = 128u; stride > 0u; stride >>= 1) {
        if (t < stride) { partial[t] += partial[t + stride]; }
        __syncthreads();
    }
    float d = sqrtf(partial[0] / (float)n + eps);
    for (unsigned i = t; i < n; i += 256u) {
        float wi = p[2] != 0u ? __half2float(((const __half*)w)[i]) : ((const float*)w)[i];
        y[(size_t)r * n + i] = row[i] / d * wi;
    }
}

// D046 silu_mul: g / (1 + exp(-g)) * u element by element.
__global__ void resident_silu_mul(const float* g, const float* u, float* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = g[i] / (1.0f + expf(-g[i])) * u[i]; }
}

}  // extern "C"
