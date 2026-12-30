// tests/kernels/ptq1_0_mmvq_parity.cpp - native_mmvq's PTQ1_0 (type 143) against the format's plain reference.
//
//     build/ptq1_0_mmvq_parity [--bench]
//
// PTQ1_0 keeps 128 ternary weights and one fp16 scale d in 28 bytes (PrismML llama.cpp's dequantize_row_ptq1_0). A
// byte q holds base-3 digits: digit n is ((q * 3^n mod 256) * 3) >> 8 and the weight is (digit - 1) * d. Bytes 0..15
// hold elements 0..79, five digits each (digit n of byte m is element 16 * n + m); bytes 16..23 hold elements 80..119
// (element 80 + 8 * n + m); bytes 24..25 hold elements 120..127, four digits each (element 120 + 2 * n + m). d is at
// byte 26. Synthetic, GPU, no model:
//
//   element order  one-hot activations against rows of random trits: the output of position p is that weight times the
//                  activation's own Q8_1 value, so a wrong digit, byte or block order fails at its position
//   reference      random trits and scales at the dense 27B's projection shapes and at short and odd shapes: each
//                  output against the dequantized weights times the dequantized Q8_1 activations, summed in double
//   columns        T columns in one call against T single-column calls on the same Q8_1 bytes, bitwise
//
// --bench adds the one-column call timed over weights it has not just read: microseconds a call and weight GB/s.
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kType = 143;           // PrismML GGML_TYPE_PTQ1_0
constexpr int kBlockElems = 128;
constexpr int kBlockBytes = 28;      // 26 bytes of base-3 digits, then fp16 d
constexpr int kQ81Bytes = 36;        // fp16 d, fp16 sum, 32 int8
constexpr double kRelTol = 1e-5;     // of the sum of the chunk terms' magnitudes; one wrong sign is orders above it

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const int exp = (h >> 10) & 0x1f;
    const uint32_t man = h & 0x3ffu;
    float f;
    if (exp == 0) {
        f = std::ldexp((float) man, -24);
    } else if (exp == 31) {
        f = man ? NAN : INFINITY;
    } else {
        f = std::ldexp((float) (man | 0x400u), exp - 25);
    }
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    bits |= sign;
    std::memcpy(&f, &bits, 4);
    return f;
}

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

std::vector<uint8_t> random_weights(std::mt19937& rng, int n_in, int n_out) {
    const std::size_t n_blocks = (std::size_t) n_out * (std::size_t) (n_in / kBlockElems);
    std::vector<uint8_t> w(n_blocks * kBlockBytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (std::size_t k = 0; k < n_blocks; ++k) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[k * kBlockBytes + 26], &h, 2);
    }
    return w;
}

// element j of a block: -1, 0 or +1
int trit(const uint8_t* blk, int j) {
    int digit, byte;
    if (j < 80) {
        digit = j / 16, byte = j % 16;
    } else if (j < 120) {
        digit = (j - 80) / 8, byte = 16 + (j - 80) % 8;
    } else {
        digit = (j - 120) / 2, byte = 24 + (j - 120) % 2;
    }
    unsigned q = blk[byte];
    for (int n = 0; n < digit; ++n) q = q * 3 % 256;
    return (int) (q * 3 / 256) - 1;
}

// The plain reference: row `row` of the dequantized weights times the dequantized Q8_1 column, in double. `scale` gets
// the sum of the magnitudes of the 32-value chunk terms, the size a rounding error is measured against.
double reference_row(const uint8_t* w, const uint8_t* q81, int n_in, int row, double& scale) {
    const int blocks = n_in / kBlockElems;
    double sum = 0.0;
    scale = 0.0;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = w + ((std::size_t) row * blocks + b) * kBlockBytes;
        uint16_t hd;
        std::memcpy(&hd, blk + 26, 2);
        const double d = half_to_float(hd);
        for (int c = 0; c < 4; ++c) {
            const uint8_t* a = q81 + ((std::size_t) b * 4 + c) * kQ81Bytes;
            uint16_t ha;
            std::memcpy(&ha, a, 2);
            const double da = half_to_float(ha);
            double chunk = 0.0;
            for (int i = 0; i < 32; ++i) {
                const int j = c * 32 + i;
                const double wv = trit(blk, j) * d;
                chunk += wv * ((double) (int8_t) a[4 + i] * da);
            }
            sum += chunk;
            scale += std::fabs(chunk);
        }
    }
    return sum;
}

struct Device {
    void* w = nullptr;
    void* xq = nullptr;
    float* x = nullptr;
    float* y = nullptr;
    float* y1 = nullptr;
    ~Device() { cudaFree(w); cudaFree(xq); cudaFree(x); cudaFree(y); cudaFree(y1); }
};

// One-hot activations: column p is 1 at position p. Every output is compared with the reference.
int check_element_order(int n_in, int n_out, cudaStream_t s) {
    std::mt19937 rng(14300u + (unsigned) n_in);
    const std::vector<uint8_t> w = random_weights(rng, n_in, n_out);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(n_in, 1);
    std::vector<float> x((std::size_t) n_in * n_in, 0.f);
    for (int p = 0; p < n_in; ++p) x[(std::size_t) p * n_in + p] = 1.f;

    Device d;
    const std::size_t ybytes = (std::size_t) n_in * n_out * 4;
    if (!ck(cudaMalloc(&d.w, w.size()), "malloc w") || !ck(cudaMalloc(&d.xq, qcol * n_in), "malloc xq") ||
        !ck(cudaMalloc(&d.x, x.size() * 4), "malloc x") || !ck(cudaMalloc(&d.y, ybytes), "malloc y"))
        return 1;
    if (!ck(cudaMemcpy(d.w, w.data(), w.size(), cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return 1;
    try {
        // every 32-value block quantizes on its own, so the columns quantize as one long vector
        basalt::kernels::native_quantize_q8_1(d.x, d.xq, n_in * n_in, 1, s);
        for (int p = 0; p < n_in; ++p)
            basalt::kernels::native_mmvq(kType, d.w, (const uint8_t*) d.xq + (std::size_t) p * qcol,
                                         d.y + (std::size_t) p * n_out, n_in, n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("element order n_in %d: %s\n", n_in, e.what());
        return 1;
    }
    if (!ck(cudaStreamSynchronize(s), "element order")) return 1;
    std::vector<uint8_t> q(qcol * n_in);
    std::vector<float> y((std::size_t) n_in * n_out);
    if (!ck(cudaMemcpy(q.data(), d.xq, q.size(), cudaMemcpyDeviceToHost), "read xq") ||
        !ck(cudaMemcpy(y.data(), d.y, ybytes, cudaMemcpyDeviceToHost), "read y"))
        return 1;

    long long bad = 0;
    for (int p = 0; p < n_in; ++p)
        for (int r = 0; r < n_out; ++r) {
            double scale;
            const double ref = reference_row(w.data(), q.data() + (std::size_t) p * qcol, n_in, r, scale);
            const double got = y[(std::size_t) p * n_out + r];
            if (std::isfinite(got) && std::fabs(got - ref) <= kRelTol * scale) continue;
            if (bad++ < 8)
                std::printf("  position %d (block %d, element %d) row %d: got %.9g, reference %.9g\n", p, p / kBlockElems,
                            p % kBlockElems, r, got, ref);
        }
    std::printf("element order n_in %5d  n_out %2d: %lld of %lld outputs wrong\n", n_in, n_out, bad,
                (long long) n_in * n_out);
    return bad ? 1 : 0;
}

struct Shape {
    const char* name;
    int n_in, n_out;
};

// Each column of a T-column call against the reference, and against a single-column call on its bytes, bitwise.
int check_shape(const Shape& c, int T, cudaStream_t s, double& worst_abs, double& worst_rel) {
    std::mt19937 rng(1234u + (unsigned) c.n_in * 31u + (unsigned) c.n_out * 7u + (unsigned) T);
    const std::vector<uint8_t> w = random_weights(rng, c.n_in, c.n_out);
    if (w.size() != basalt::kernels::native_mmvq_weight_bytes(kType, c.n_in, c.n_out)) {
        std::printf("%-22s T=%d: native_mmvq_weight_bytes is not %d bytes per %d weights\n", c.name, T, kBlockBytes,
                    kBlockElems);
        return 1;
    }
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
    std::vector<float> x((std::size_t) T * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    Device d;
    const std::size_t ybytes = (std::size_t) T * c.n_out * 4;
    if (!ck(cudaMalloc(&d.w, w.size()), "malloc w") || !ck(cudaMalloc(&d.xq, qcol * T), "malloc xq") ||
        !ck(cudaMalloc(&d.x, x.size() * 4), "malloc x") || !ck(cudaMalloc(&d.y, ybytes), "malloc y") ||
        !ck(cudaMalloc(&d.y1, ybytes), "malloc y1"))
        return 1;
    if (!ck(cudaMemcpy(d.w, w.data(), w.size(), cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return 1;
    try {
        basalt::kernels::native_quantize_q8_1(d.x, d.xq, c.n_in, T, s);
        basalt::kernels::native_mmvq(kType, d.w, d.xq, d.y, c.n_in, c.n_out, T, s);
        for (int j = 0; j < T; ++j)
            basalt::kernels::native_mmvq(kType, d.w, (const uint8_t*) d.xq + (std::size_t) j * qcol,
                                         d.y1 + (std::size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("%-22s T=%d: %s\n", c.name, T, e.what());
        return 1;
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return 1;
    std::vector<uint8_t> q(qcol * T);
    std::vector<float> y((std::size_t) T * c.n_out), y1(y.size());
    if (!ck(cudaMemcpy(q.data(), d.xq, q.size(), cudaMemcpyDeviceToHost), "read xq") ||
        !ck(cudaMemcpy(y.data(), d.y, ybytes, cudaMemcpyDeviceToHost), "read y") ||
        !ck(cudaMemcpy(y1.data(), d.y1, ybytes, cudaMemcpyDeviceToHost), "read y1"))
        return 1;

    long long bits = 0, off = 0, nonfinite = 0;
    double abs_max = 0.0, rel_max = 0.0;
    for (int j = 0; j < T; ++j)
        for (int r = 0; r < c.n_out; ++r) {
            const std::size_t i = (std::size_t) j * c.n_out + r;
            if (std::memcmp(&y[i], &y1[i], 4) != 0) ++bits;
            if (!std::isfinite(y[i])) {
                ++nonfinite;
                continue;
            }
            if (j != 0 && j != T - 1) continue;   // the reference on the window's first and last columns
            double scale;
            const double ref = reference_row(w.data(), q.data() + (std::size_t) j * qcol, c.n_in, r, scale);
            const double err = std::fabs((double) y[i] - ref);
            abs_max = std::max(abs_max, err);
            if (scale > 0.0) rel_max = std::max(rel_max, err / scale);
            if (err > kRelTol * scale) ++off;
        }
    worst_abs = std::max(worst_abs, abs_max);
    worst_rel = std::max(worst_rel, rel_max);
    std::printf("%-22s %5d x %5d  T=%d: max abs %.3g  max rel %.3g  off reference %lld  column bits differ %lld  "
                "nonfinite %lld\n", c.name, c.n_out, c.n_in, T, abs_max, rel_max, off, bits, nonfinite);
    return off || bits || nonfinite ? 1 : 0;
}

// The one-column call over `copies` matrices in turn, so no call reads the weights the call before it left in cache.
int bench(const Shape& c, cudaStream_t s) {
    std::mt19937 rng(77u + (unsigned) c.n_in);
    const std::vector<uint8_t> w = random_weights(rng, c.n_in, c.n_out);
    const int copies = (int) std::max<std::size_t>(2, ((std::size_t) 512 << 20) / w.size());
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
    std::vector<float> x((std::size_t) c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    Device d;
    if (!ck(cudaMalloc(&d.w, w.size() * copies), "malloc w") || !ck(cudaMalloc(&d.xq, qcol), "malloc xq") ||
        !ck(cudaMalloc(&d.x, x.size() * 4), "malloc x") || !ck(cudaMalloc(&d.y, (std::size_t) c.n_out * 4), "malloc y"))
        return 1;
    for (int k = 0; k < copies; ++k)
        if (!ck(cudaMemcpy((uint8_t*) d.w + (std::size_t) k * w.size(), w.data(), w.size(), cudaMemcpyHostToDevice), "copy w"))
            return 1;
    if (!ck(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x")) return 1;
    basalt::kernels::native_quantize_q8_1(d.x, d.xq, c.n_in, 1, s);
    const auto pass = [&] {
        for (int k = 0; k < copies; ++k)
            basalt::kernels::native_mmvq(kType, (const uint8_t*) d.w + (std::size_t) k * w.size(), d.xq, d.y, c.n_in,
                                         c.n_out, 1, s);
    };
    pass();
    if (!ck(cudaStreamSynchronize(s), "bench warm-up")) return 1;
    constexpr int kPasses = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kPasses; ++i) pass();
    if (!ck(cudaStreamSynchronize(s), "bench")) return 1;
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double calls = (double) kPasses * copies;
    std::printf("bench %-22s %5d x %5d: %.1f us a call, %.2f GB/s of weights, %.2f G weights/s (%d matrices in turn)\n",
                c.name, c.n_out, c.n_in, 1e6 * sec / calls, (double) w.size() * calls / sec / 1e9,
                (double) c.n_in * c.n_out * calls / sec / 1e9, copies);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool want_bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!basalt::kernels::native_mmvq_supported(kType)) {
        std::printf("FAIL: native_mmvq does not take PTQ1_0 (type %d)\n", kType);
        return 1;
    }
    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;

    int bad = 0;
    // 256: two blocks, the short-row layout; 4224: 33 blocks, the one-row layout with a second trip of its loop
    bad += check_element_order(256, 3, s);
    bad += check_element_order(4224, 2, s);

    const Shape shapes[] = {
        {"gate / up", 5120, 17408},
        {"down", 17408, 5120},
        {"short rows, odd count", 2560, 1027},
        {"one block", 128, 5},
        {"32 blocks", 4096, 33},
        {"33 blocks", 4224, 7},
    };
    double worst_abs = 0.0, worst_rel = 0.0;
    for (const Shape& c : shapes)
        for (int T : {1, 2, 5, 8}) bad += check_shape(c, T, s, worst_abs, worst_rel);
    std::printf("against the reference: max abs %.3g, max rel %.3g (limit %.0e)\n", worst_abs, worst_rel, kRelTol);

    if (want_bench && !bad) {
        bad += bench(shapes[0], s);
        bad += bench(shapes[1], s);
    }
    cudaStreamDestroy(s);
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
