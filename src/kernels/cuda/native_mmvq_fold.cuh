// src/kernels/cuda/native_mmvq_fold.cuh - the input rotation of Hadamard-folded weights (PrismML's prism.hadamard), for
// native_mmvq.cu. A folded matrix is W D H: its input is x -> H D x before it is quantized, D the sign vector of that
// input width and H the normalized Sylvester-Walsh-Hadamard matrix of 1024 on every block of 1024.
#pragma once


namespace basalt::kernels {

// host-checked helpers
// The source of element j of a regrouped input: grouped [hd, rep, nk] element j is tiled [hd, nk, rep] element
// fold_source(j). hd <= 0 leaves the input as it is.
__host__ __device__ __forceinline__ int fold_source(int j, int hd, int nk, int rep) {
    if (hd <= 0) return j;
    const int e = j % hd, r = j / hd % rep, k = j / hd / rep;
    return e + hd * (k + nk * r);
}
// Butterfly b (0..511) of stage st of the 1024-point Walsh-Hadamard transform in natural (Sylvester) order.
__host__ __device__ __forceinline__ void fwht_pair(float* v, int st, int b) {
    const int h = 1 << st;
    const int a = ((b >> st) << (st + 1)) | (b & (h - 1));
    const float p = v[a], q = v[a + h];
    v[a] = p + q;
    v[a + h] = p - q;
}
// end of helpers

namespace {

constexpr int FOLD_BLOCK = 1024, FOLD_THREADS = 256, FOLD_STAGES = 10;
constexpr float FOLD_NORM = 1.0f / 32;   // 1 / sqrt(FOLD_BLOCK)

__device__ __forceinline__ void fold_transform(float* v) {
    for (int st = 0; st < FOLD_STAGES; ++st) {
        for (int b = int(threadIdx.x); b < FOLD_BLOCK / 2; b += FOLD_THREADS) fwht_pair(v, st, b);
        __syncthreads();
    }
}

// blockIdx.x: the 1024-block of a column; blockIdx.y: the column. Each warp quantizes four Q8_1 blocks of the result.
__global__ void native_fold_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ signs,
                                        Q81Block* __restrict__ y, int n_in, int hd, int nk, int rep) {
    __shared__ float v[FOLD_BLOCK];
    const int base = int(blockIdx.x) * FOLD_BLOCK;
    const float* col = x + std::size_t(blockIdx.y) * n_in;
    for (int i = int(threadIdx.x); i < FOLD_BLOCK; i += FOLD_THREADS)
        v[i] = signs[base + i] * col[fold_source(base + i, hd, nk, rep)];
    __syncthreads();
    fold_transform(v);
    const int lane = int(threadIdx.x) % WARP, warp = int(threadIdx.x) / WARP;
    Q81Block* out = y + std::size_t(blockIdx.y) * (n_in / Q8K) + base / Q8K;
    for (int c = 4 * warp; c < 4 * warp + 4; ++c) {   // native_quantize_q8_1's arithmetic
        const float xi = v[c * Q8K + lane] * FOLD_NORM;
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        out[c].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) out[c].ds = q8_1_ds(d, sum);
    }
}

// Rows of a table stored rotated, restored in place: row -> D H row.
__global__ void native_unfold_rows_kernel(float* __restrict__ x, const float* __restrict__ signs, int n_in) {
    __shared__ float v[FOLD_BLOCK];
    const int base = int(blockIdx.x) * FOLD_BLOCK;
    float* row = x + std::size_t(blockIdx.y) * n_in + base;
    for (int i = int(threadIdx.x); i < FOLD_BLOCK; i += FOLD_THREADS) v[i] = row[i];
    __syncthreads();
    fold_transform(v);
    for (int i = int(threadIdx.x); i < FOLD_BLOCK; i += FOLD_THREADS) row[i] = v[i] * FOLD_NORM * signs[base + i];
}

}  // namespace
}  // namespace basalt::kernels
