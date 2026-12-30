// src/models/qwen35/meta.hpp - what a qwen35 pack's metadata says about the model: free of the runtime, so a CPU test
// can check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/model/adapter.hpp"

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::qwen35 {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeQ1_0 = 41, kTypeF8 = 44, kTypeNvfp4Planes = 45;
constexpr int kTypePTQ1_0 = 143;   // PrismML's ternary blocks: 26 bytes of base-3 digits and an fp16 scale per 128

/// Q1_0 blocks {f16 d; 16 sign bytes, value i of a block bit i % 8 of byte i / 8, set: +d} of `elems` values (a multiple
/// of 128) as BF16 (d to nearest even): the GDN's a / b projections, which its kernels read in BF16.
inline void q1_0_to_bf16(const uint8_t* blocks, size_t elems, uint16_t* out) {
    for (size_t b = 0; b < elems / 128; ++b, blocks += 18) {
        uint16_t h;
        std::memcpy(&h, blocks, 2);
        const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 1023u;
        float d = exp ? std::ldexp((float) (man | 1024u), (int) exp - 25) : std::ldexp((float) man, -24);
        uint32_t u;
        std::memcpy(&u, &d, 4);
        const uint16_t mag = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16), neg = (uint16_t) (sign >> 16);
        for (size_t i = 0; i < 128; ++i)
            out[b * 128 + i] = (uint16_t) ((blocks[2 + i / 8] >> (i % 8)) & 1u ? mag : mag ^ 0x8000u) ^ neg;
    }
}

/// FP32 values as BF16 (to nearest even): a ternary pack keeps the GDN's a / b projections in FP32.
inline void f32_to_bf16(const float* in, size_t n, uint16_t* out) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, in + i, 4);
        out[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

/// PrismML's prism.hadamard: the listed weights are stored as W D H, so their inputs are rotated (D the sign vector of the
/// input width, H the normalized Walsh-Hadamard matrix on blocks of 1024), and the listed embedding stores D H's inverse.
struct Fold {
    std::vector<int> widths;        ///< the input widths that have a sign vector
    std::vector<float> signs;       ///< +-1: the widths' vectors one after another
    std::set<std::string> weights;  ///< the folded weights' names
    bool embd = false;              ///< token_embd.weight is stored rotated
    bool gdn_grouped = false;       ///< a folded ssm_out takes the value heads grouped by key head
    bool present() const { return !widths.empty(); }
    /// Where `width`'s signs start in `signs`; negative when that width has none.
    int64_t offset(int64_t width) const {
        int64_t at = 0;
        for (const int w : widths) {
            if (w == width) return at;
            at += w;
        }
        return -1;
    }
};

/// Fills `f` from the metadata; empty on success (also for a pack that folds nothing), else what the engine cannot run.
inline std::string read_fold(const std::map<std::string, MetaValue>& kv, Fold& f) {
    f = Fold{};
    const auto get = [&](const char* k) -> const MetaValue* {
        const auto it = kv.find(std::string("prism.hadamard.") + k);
        return it == kv.end() ? nullptr : &it->second;
    };
    const MetaValue* version = get("version");
    if (!version) return {};
    const auto bad = [](const std::string& what) { return "qwen35: prism.hadamard." + what; };
    const auto is = [&](const char* k, const char* want) {
        const MetaValue* v = get(k);
        return v && v->s == want;
    };
    if (version->num() != 1) return bad("version is not 1");
    if (!get("block_size") || get("block_size")->num() != 1024) return bad("block_size is not 1024");
    if (!is("transform", "normalized-sylvester-walsh-hadamard")) return bad("transform is not the Walsh-Hadamard one");
    if (!is("axis", "input-last-dimension")) return bad("axis is not input-last-dimension");
    if (!is("sign_mode", "explicit")) return bad("sign_mode is not explicit");
    const MetaValue *names = get("weight_names"), *widths = get("sign_widths"), *values = get("sign_values");
    if (!names || names->items.empty()) return bad("weight_names is missing");
    if (!widths || widths->items.empty() || !values) return bad("sign_widths or sign_values is missing");
    size_t total = 0;
    std::set<int> seen;
    for (const MetaValue& v : widths->items) {
        const int w = (int) v.num();
        if (w <= 0 || w % 1024 != 0 || !seen.insert(w).second) return bad("sign_widths has a width the engine does not take");
        total += (size_t) w;
    }
    if (values->items.size() != total) return bad("sign_values does not fill sign_widths");
    for (const MetaValue& v : values->items) {
        if (v.num() != 1 && v.num() != -1) return bad("sign_values holds a value that is not 1 or -1");
        f.signs.push_back((float) v.num());
    }
    if (const MetaValue* inv = get("inverse_weight_names")) {
        for (const MetaValue& v : inv->items) {
            if (v.s != "token_embd.weight") return bad("inverse_weight_names names " + v.s);
            f.embd = true;
        }
    }
    for (const MetaValue& v : names->items) f.weights.insert(v.s);
    f.gdn_grouped = get("gdn_v_grouped") && get("gdn_v_grouped")->num() != 0;
    for (const MetaValue& v : widths->items) f.widths.push_back((int) v.num());
    return {};
}

/// Why `<base>.weight`, of tensor type `type` and rows x cols, is not a matrix the dense kernels read; empty when it is.
inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "qwen35: " + base + ".weight is NVFP4 in ggml blocks, from a pack older than NVFP4_PLANES: re-convert the "
               "pack (tools/convert/convert.py --checkpoint, docs/model-file.md)";
    if (type != kTypeQ1_0 && type != kTypePTQ1_0 && type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8)
        return "qwen35: " + base + ".weight is " + ggml_type_name(type) + "; the dense kernels read Q1_0, PTQ1_0, Q8_0, NVFP4_PLANES and F8_E4M3";
    if ((type == kTypeQ1_0 || type == kTypePTQ1_0) && cols % 128 != 0)
        return "qwen35: " + base + ".weight: " + ggml_type_name(type) + " rows of " + std::to_string(cols) +
               " values (the blocks hold 128)";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "qwen35: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "qwen35: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (the kernels read multiples of 256)";
    return {};
}

/// The routed-expert variant (`qwen35moe`: the same layers with a routed-expert FFN) or the dense `qwen35`.
inline bool is_moe(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    return a != nullptr && a->s == "qwen35moe";
}
inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string(is_moe(g) ? "qwen35moe." : "qwen35.") + suffix);
}
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen35" && arch->s != "qwen35moe") return "architecture is '" + arch->s + "', this adapter requires 'qwen35' or 'qwen35moe'";
    static constexpr const char* kMoeKeys[] = {"expert_count", "expert_used_count", "expert_feed_forward_length",
                                               "expert_shared_feed_forward_length"};
    static constexpr const char* kDenseKeys[] = {"feed_forward_length"};
    const bool moe = is_moe(g);
    for (const char* k : kMoeKeys)
        if (moe && key_u(g, k) == 0) return std::string("missing or zero qwen35moe.") + k;
    for (const char* k : kDenseKeys)
        if (!moe && key_u(g, k) == 0) return std::string("missing or zero qwen35.") + k;
    for (const char* k : {"block_count", "embedding_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "rope.dimension_count", "ssm.state_size",
                          "ssm.group_count", "ssm.time_step_rank", "ssm.conv_kernel", "full_attention_interval"})
        if (key_u(g, k) == 0) return std::string("missing or zero qwen35.") + k;
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = is_moe(g) ? "qwen35moe" : "qwen35";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

/// The dense stack's geometry from the metadata; empty `err` when it is whole.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    if (is_moe(g)) {   // the FFN dense kernels run is the shared expert; the routed experts are the layer's own
        o.moe_experts = (int) key_u(g, "expert_count");
        o.moe_used = (int) key_u(g, "expert_used_count");
        o.moe_ff = (int) key_u(g, "expert_feed_forward_length");
        o.n_ff = (int) key_u(g, "expert_shared_feed_forward_length");
    } else {
        o.n_ff = (int) key_u(g, "feed_forward_length");
    }
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    // interleaved M-RoPE: pair i takes h when i % 3 == 1 and i < 3 sections[1], w when i % 3 == 2 and i < 3 sections[2]
    int sec[3] = {0, 0, 0};
    if (const MetaValue* s = key(g, "rope.dimension_sections"))
        for (size_t i = 0; i < 3 && i < s->items.size(); ++i) sec[i] = (int) s->items[i].u;
    if (sec[0] + sec[1] + sec[2] != o.rope.rot / 2) err = "rope.dimension_sections do not cover the rotary width";
    for (int i = 0; i < o.rope.rot / 2 && i < 64; ++i)
        o.rope.axis[i] = (int8_t) (i % 3 == 1 && i < 3 * sec[1] ? 1 : i % 3 == 2 && i < 3 * sec[2] ? 2 : 0);
    o.gdn_state = (int) key_u(g, "ssm.state_size");
    o.gdn_k_heads = (int) key_u(g, "ssm.group_count");
    o.gdn_v_heads = (int) key_u(g, "ssm.time_step_rank");
    o.gdn_conv = (int) key_u(g, "ssm.conv_kernel");
    o.gdn_gate = kernels::GdnGate::Silu;
    const int interval = (int) key_u(g, "full_attention_interval");
    const MetaValue* rec = key(g, "attention.recurrent_layers");
    if ((!rec || rec->items.size() != (size_t) o.n_layers) && interval <= 0) {
        if (err.empty()) err = "missing or zero full_attention_interval";
        return o;
    }
    for (int il = 0; il < o.n_layers; ++il) {
        const bool recurrent = rec && rec->items.size() == (size_t) o.n_layers ? rec->items[(size_t) il].u != 0
                                                                                : (il + 1) % interval != 0;
        o.kinds.push_back(recurrent ? dense::Mixer::Gdn : dense::Mixer::Attention);
    }
    if (err.empty()) err = o.check();
    return o;
}

}  // namespace basalt::models::qwen35
