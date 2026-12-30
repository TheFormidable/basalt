// tests/kernels/ptq1_0_fold_parity.cpp - the input rotation of Hadamard-folded weights (PrismML's prism.hadamard)
// against the transform written out on the host.
//
//     build/ptq1_0_fold_parity
//
// A folded matrix is W D H, so its input is x -> H D x before it is quantized: D the sign vector of that input width, H
// the Sylvester-Walsh-Hadamard matrix of 1024, H[r][c] = (-1)^popcount(r & c) / 32, on every block of 1024. A folded
// ssm_out also takes its value heads regrouped, [hd, nk, rep] to [hd, rep, nk]. The embedding table is stored rotated:
// a looked up row z is D H z. Synthetic, GPU, no model:
//
//   quantized   native_fold_q8_1's bytes against native_quantize_q8_1 of the host's H D x, byte for byte
//   rows        native_unfold_rows against the host's D H z, bit for bit
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kBlock = 1024;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// the butterflies in the kernel's order, so the floats agree bit for bit
void hadamard(float* v) {
    for (int h = 1; h < kBlock; h *= 2)
        for (int a = 0; a < kBlock; a += 2 * h)
            for (int i = a; i < a + h; ++i) {
                const float p = v[i], q = v[i + h];
                v[i] = p + q;
                v[i + h] = p - q;
            }
    for (int i = 0; i < kBlock; ++i) v[i] *= 1.0f / 32;
}

struct Device {
    void* p[4] = {};
    ~Device() { for (void* q : p) cudaFree(q); }
};

std::vector<float> random_signs(std::mt19937& rng, int n) {
    std::vector<float> s((std::size_t) n);
    for (auto& v : s) v = (rng() & 1) ? 1.f : -1.f;
    return s;
}

int check(int n_in, int T, int hd, int nk, int rep, cudaStream_t s) {
    std::mt19937 rng(143u + (unsigned) n_in * 7u + (unsigned) T);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((std::size_t) T * n_in), want(x.size()), rows(x.size()), signs = random_signs(rng, n_in);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < T; ++t) {
        const float* in = x.data() + (std::size_t) t * n_in;
        float* out = want.data() + (std::size_t) t * n_in;
        float* row = rows.data() + (std::size_t) t * n_in;
        for (int j = 0; j < n_in; ++j) {
            int i = j;
            if (rep > 1) {   // grouped [hd, rep, nk] element j is tiled [hd, nk, rep]
                const int e = j % hd, r = j / hd % rep, k = j / hd / rep;
                i = e + hd * (k + nk * r);
            }
            out[j] = signs[(std::size_t) j] * in[i];
        }
        std::memcpy(row, in, (std::size_t) n_in * 4);
        for (int b = 0; b < n_in; b += kBlock) {
            hadamard(out + b);
            hadamard(row + b);
        }
        for (int j = 0; j < n_in; ++j) row[j] *= signs[(std::size_t) j];
    }

    const std::size_t qbytes = basalt::kernels::native_q8_1_bytes(n_in, 1) * (std::size_t) T, fbytes = x.size() * 4;
    Device d;
    if (!ck(cudaMalloc(&d.p[0], fbytes), "malloc x") || !ck(cudaMalloc(&d.p[1], (std::size_t) n_in * 4), "malloc signs") ||
        !ck(cudaMalloc(&d.p[2], qbytes), "malloc q") || !ck(cudaMalloc(&d.p[3], qbytes), "malloc q ref"))
        return 1;
    float* dx = (float*) d.p[0];
    float* dsigns = (float*) d.p[1];
    std::vector<uint8_t> got(qbytes), ref(qbytes);
    std::vector<float> back(x.size());
    if (!ck(cudaMemcpy(dx, x.data(), fbytes, cudaMemcpyHostToDevice), "copy x") ||
        !ck(cudaMemcpy(dsigns, signs.data(), (std::size_t) n_in * 4, cudaMemcpyHostToDevice), "copy signs"))
        return 1;
    try {
        basalt::kernels::native_fold_q8_1(dx, d.p[2], n_in, T, dsigns, rep > 1 ? hd : 0, nk, rep, s);
        basalt::kernels::native_unfold_rows(dx, n_in, T, dsigns, s);
        if (!ck(cudaMemcpy(back.data(), dx, fbytes, cudaMemcpyDeviceToHost), "read rows") ||
            !ck(cudaMemcpy(dx, want.data(), fbytes, cudaMemcpyHostToDevice), "copy want"))
            return 1;
        basalt::kernels::native_quantize_q8_1(dx, d.p[3], n_in, T, s);
    } catch (const std::exception& e) {
        std::printf("n_in %d T %d: %s\n", n_in, T, e.what());
        return 1;
    }
    if (!ck(cudaStreamSynchronize(s), "fold") || !ck(cudaMemcpy(got.data(), d.p[2], qbytes, cudaMemcpyDeviceToHost), "read q") ||
        !ck(cudaMemcpy(ref.data(), d.p[3], qbytes, cudaMemcpyDeviceToHost), "read q ref"))
        return 1;
    long long bytes = 0, floats = 0;
    for (std::size_t i = 0; i < qbytes; ++i) bytes += got[i] != ref[i];
    for (std::size_t i = 0; i < back.size(); ++i) floats += std::memcmp(&back[i], &rows[i], 4) != 0;
    std::printf("n_in %5d T %3d regroup %d: %lld bytes differ, %lld row values differ\n", n_in, T, rep > 1, bytes, floats);
    return bytes || floats ? 1 : 0;
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;
    int bad = 0;
    for (int n_in : {1024, 5120, 6144, 17408})
        for (int T : {1, 8}) bad += check(n_in, T, 0, 0, 1, s);
    bad += check(6144, 1, 128, 16, 3, s);
    bad += check(6144, 5, 128, 16, 3, s);
    cudaStreamDestroy(s);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
