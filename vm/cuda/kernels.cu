// D058: the CUDA kernels, ported from vm/metal/matmul.metal with the same arithmetic and the same
// status codes. build.rs compiles this file to PTX with nvcc (flush-to-zero, no fused multiply-add,
// IEEE division and square root), and the VM loads the PTX through the CUDA driver at run time.
// Each kernel's parameters follow its Metal buffer order; `p` arrays are passed by value.

#include <stdint.h>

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

// op uses the tensor_unary_math codes: 0 exp, 2 sqrt, 3 relu. Rejections mirror the host's f64 checks.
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
    } else {
        y[i] = fmaxf(v, 0.0f);
        reject = !isfinite(y[i]);
    }
    if (reject) { atomicExch(status, 1u); }
}

// Broadcast add/sub/mul/div; p = [op, ndim, a_offset, b_offset, shape.., a_strides.., b_strides..].
struct BinaryParams { unsigned p[100]; };

__global__ void resident_binary(const float* a, const float* b, float* y, BinaryParams params, unsigned* status, unsigned n) {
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

}
