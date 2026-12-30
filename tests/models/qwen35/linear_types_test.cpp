// tests/models/qwen35/linear_types_test.cpp - which tensor types and shapes a 27B matrix may have, and the refusals
// for the rest: a pack from before NVFP4_PLANES (NVFP4 in ggml blocks) is told to re-convert. Host only.
#include "models/qwen35/meta.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    using namespace basalt::models::qwen35;
    const std::string w = "blk.0.ffn_gate";
    check(linear_type_error(w, kTypeQ8_0, 17408, 5120).empty(), "Q8_0 runs");
    check(linear_type_error(w, kTypeNvfp4Planes, 17408, 5120).empty(), "NVFP4_PLANES of 128-row blocks runs");
    check(linear_type_error(w, kTypeF8, 6144, 5120).empty(), "F8_E4M3 with 256-value rows runs");

    const std::string old = linear_type_error(w, kTypeNvfp4, 17408, 5120);
    check(has(old, "blk.0.ffn_gate.weight") && has(old, "older than NVFP4_PLANES") && has(old, "re-convert"),
          "an old pack's ggml-block NVFP4 matrix is told to re-convert, by name");

    const std::string f32 = linear_type_error(w, kTypeF32, 17408, 5120);
    check(has(f32, "blk.0.ffn_gate.weight is F32") && has(f32, "Q1_0, PTQ1_0, Q8_0, NVFP4_PLANES and F8_E4M3"),
          "another type is named, with the types the kernels read");
    check(has(linear_type_error(w, kTypeNvfp4Planes, 100, 5120), "rows in 128s"), "planes of 100 rows are refused");
    check(has(linear_type_error(w, kTypeNvfp4Planes, 128, 96), "64-value groups"), "planes of 96 values are refused");
    check(has(linear_type_error(w, kTypeF8, 6144, 5000), "multiples of 256"), "F8 rows of 5000 values are refused");

    check(linear_type_error(w, kTypeQ1_0, 17408, 5120).empty(), "Q1_0 with 128-value blocks runs");
    check(linear_type_error("blk.0.ssm_alpha", kTypeQ1_0, 48, 5120).empty(), "Q1_0 of 48 rows runs");
    check(has(linear_type_error(w, kTypeQ1_0, 17408, 5000), "blocks hold 128"), "Q1_0 rows of 5000 values are refused");

    // two Q1_0 blocks: d = 0.5 (f16 0x3800) with the low bit of each byte set, then d = 1 + 2^-8 + 2^-9 (0x3c06), all clear
    uint8_t blocks[36] = {0x00, 0x38};
    for (int i = 0; i < 16; ++i) blocks[2 + i] = 0x01;
    blocks[18] = 0x06;
    blocks[19] = 0x3c;
    uint16_t bf[256];
    q1_0_to_bf16(blocks, 256, bf);
    check(bf[0] == 0x3f00 && bf[1] == 0xbf00 && bf[8] == 0x3f00, "Q1_0 bits pick +d and -d, the low bit of a byte first");
    check(bf[128] == 0xbf81 && bf[255] == 0xbf81, "a scale past BF16's mantissa rounds to nearest even");


    check(linear_type_error(w, kTypePTQ1_0, 17408, 5120).empty(), "PTQ1_0 with 128-value blocks runs");
    check(has(linear_type_error(w, kTypePTQ1_0, 17408, 5000), "blocks hold 128"), "PTQ1_0 rows of 5000 values are refused");
    const float f[4] = {1.0f, -2.0f, 1.0f + 0x1p-8f, 1.0f + 0x1.8p-7f};
    f32_to_bf16(f, 4, bf);
    check(bf[0] == 0x3f80 && bf[1] == 0xc000 && bf[2] == 0x3f80 && bf[3] == 0x3f82, "F32 to BF16 rounds to nearest even");

    // PrismML's prism.hadamard
    using basalt::MetaType;
    using basalt::MetaValue;
    const auto u32 = [](uint64_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; };
    const auto i32 = [](int v) { MetaValue m; m.type = MetaType::I32; m.u = (uint64_t) (int64_t) v; return m; };
    const auto str = [](const char* v) { MetaValue m; m.type = MetaType::STRING; m.s = v; return m; };
    const auto arr = [](MetaType t, std::vector<MetaValue> items) {
        MetaValue m;
        m.type = MetaType::ARRAY;
        m.elem = t;
        m.count = items.size();
        m.items = std::move(items);
        return m;
    };
    std::vector<MetaValue> signs;
    for (int i = 0; i < 1024 + 2048; ++i) signs.push_back(i32(i % 3 ? 1 : -1));
    const std::map<std::string, MetaValue> good = {
        {"prism.hadamard.version", u32(1)},
        {"prism.hadamard.block_size", u32(1024)},
        {"prism.hadamard.transform", str("normalized-sylvester-walsh-hadamard")},
        {"prism.hadamard.axis", str("input-last-dimension")},
        {"prism.hadamard.sign_mode", str("explicit")},
        {"prism.hadamard.weight_names", arr(MetaType::STRING, {str("output.weight")})},
        {"prism.hadamard.inverse_weight_names", arr(MetaType::STRING, {str("token_embd.weight")})},
        {"prism.hadamard.sign_widths", arr(MetaType::I32, {i32(1024), i32(2048)})},
        {"prism.hadamard.sign_values", arr(MetaType::I32, signs)},
        {"prism.hadamard.gdn_v_grouped", u32(1)},
    };
    Fold fold;
    check(read_fold({}, fold).empty() && !fold.present(), "a pack without prism.hadamard folds nothing");
    check(read_fold(good, fold).empty() && fold.present() && fold.embd && fold.gdn_grouped &&
              fold.weights.count("output.weight") == 1, "the folded weights, the embedding and the head order are read");
    check(fold.offset(1024) == 0 && fold.offset(2048) == 1024 && fold.offset(4096) < 0 && fold.signs.size() == 3072 &&
              fold.signs[0] == -1.0f && fold.signs[1] == 1.0f, "each input width has its own signs");
    const auto refused = [&](const char* k, const MetaValue& v, const char* part) {
        std::map<std::string, MetaValue> kv = good;
        kv[std::string("prism.hadamard.") + k] = v;
        Fold other;
        check(has(read_fold(kv, other), part), part);
    };
    refused("version", u32(2), "version");
    refused("block_size", u32(512), "block_size");
    refused("transform", str("dct"), "transform");
    refused("axis", str("output"), "axis");
    refused("sign_mode", str("identity"), "sign_mode");
    refused("sign_widths", arr(MetaType::I32, {i32(1024), i32(1024)}), "sign_widths");
    refused("inverse_weight_names", arr(MetaType::STRING, {str("output.weight")}), "inverse_weight_names");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
