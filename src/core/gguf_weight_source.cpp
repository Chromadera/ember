// ember — GgufWeightSource: thin WeightSource adapter over GgufFile (docs/FITQ_PLAN.md §1.2),
// plus the open_weight_source() factory that picks GGUF or FITQ by magic.
#include "ember/fitq.h"
#include "ember/weight_source.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace ember {

namespace {

class GgufWeightSource final : public WeightSource {
public:
    explicit GgufWeightSource(const std::string& path) : path_(path), f_(GgufFile::open(path)) {
        descs_.reserve(f_.tensors().size());
        for (const auto& t : f_.tensors()) {
            TensorDesc d;
            d.name = t.name;
            d.source_name = t.name;
            d.n_dims = t.n_dims;
            for (int k = 0; k < GGML_MAX_DIMS; ++k) d.ne[k] = t.ne[k];
            d.codec = t.ggml_type_id < 64 ? static_cast<WeightCodec>(uint8_t(t.ggml_type_id)) : WeightCodec::Unknown;
            d.nbytes = t.nbytes;
            d.file_index = t.file_index;
            index_.emplace(d.name, descs_.size());
            descs_.push_back(std::move(d));
        }
        // Identity over descriptors + sampled payload bytes (head/mid/tail of every tensor):
        // a same-architecture fine-tune swapped in place changes the samples even though
        // every shape/type/offset stays identical. Sampling touches ~192 B per tensor of
        // mmap pages — cheap next to a full-file hash.
        std::vector<std::vector<uint8_t>> owned;
        owned.reserve(f_.tensors().size());
        std::vector<TensorSample> samples;
        samples.reserve(f_.tensors().size());
        for (const auto& t : f_.tensors()) {
            std::vector<uint8_t> buf;
            if (t.nbytes > 0u) {
                try {
                    const TensorView tv = f_.tensor_view(t);
                    if (tv.data != nullptr && tv.nbytes > 0u) {
                        const uint64_t n = tv.nbytes;
                        const uint64_t starts[3] = {0u, (n / 2u) >= 32u ? (n / 2u) - 32u : 0u,
                                                    n > 64u ? n - 64u : 0u};
                        for (const uint64_t s0 : starts) {
                            const uint64_t len = std::min<uint64_t>(64u, n - s0);
                            buf.insert(buf.end(), tv.data + s0, tv.data + s0 + len);
                        }
                    }
                } catch (...) {
                    buf.clear(); // truncated shard: descriptors still fold (see below)
                }
            }
            owned.push_back(std::move(buf));
        }
        for (const auto& b : owned) samples.push_back(TensorSample{b.data(), uint64_t(b.size())});
        fingerprint_ = weight_cache_identity(descs_, samples);
    }

    ContainerKind kind() const override { return ContainerKind::Gguf; }
    const std::string& path() const override { return path_; }
    std::string model_dir() const override {
        return std::filesystem::absolute(std::filesystem::path(path_)).parent_path().string();
    }
    bool norm_needs_plus_one() const override { return false; }
    bool gdn_v_grouped() const override { return false; }
    bool ssm_a_is_alog() const override { return false; }

    ModelSpec build_model_spec() const override { return ember::build_model_spec(f_); }
    const std::vector<TensorDesc>& tensors() const override { return descs_; }
    const TensorDesc* find_tensor(const std::string& name) const override {
        const auto it = index_.find(name);
        return it == index_.end() ? nullptr : &descs_[it->second];
    }
    WeightView tensor_view(const std::string& name) const override {
        const GgufTensorInfo* info = f_.find_tensor(name);
        if (!info) throw std::runtime_error("gguf: " + path_ + ": tensor '" + name + "' is missing");
        const TensorView tv = f_.tensor_view(*info);
        WeightView v;
        v.codec = tv.ggml_type_id < 64 ? static_cast<WeightCodec>(uint8_t(tv.ggml_type_id)) : WeightCodec::Unknown;
        for (int k = 0; k < GGML_MAX_DIMS; ++k) v.ne[k] = tv.ne[k];
        v.data = tv.data;
        v.nbytes = tv.nbytes;
        v.file_path = tv.shard_path;
        v.file_offset = tv.file_offset;
        return v;
    }
    const uint32_t* find_signs(const std::string&, uint32_t*, uint16_t*) const override { return nullptr; }
    std::vector<WeightView> ngram_table_shards() const override {
        if (!f_.find_tensor("per_layer_token_embd.weight")) return {};
        return {tensor_view("per_layer_token_embd.weight")};
    }
    Tokenizer load_tokenizer() const override { return Tokenizer::from_gguf(f_); }
    ChatTemplate detect_chat_template() const override { return ember::detect_chat_template(f_); }
    uint64_t weights_fingerprint() const override { return fingerprint_; }
    const GgufFile* as_gguf() const override { return &f_; }

private:
    std::string path_;
    GgufFile f_;
    std::vector<TensorDesc> descs_;
    std::unordered_map<std::string, size_t> index_;
    uint64_t fingerprint_ = 0;
};

} // namespace

uint64_t weight_cache_identity(const std::vector<TensorDesc>& tensors,
                               const std::vector<TensorSample>& samples) {
    uint64_t h = 1469598103934665603ull; // FNV-1a offset basis
    auto mix = [&h](const uint8_t* b, size_t n) {
        for (size_t k = 0; k < n; ++k) {
            h ^= b[k];
            h *= 1099511628211ull;
        }
    };
    auto mix_u64 = [&](uint64_t v) { mix(reinterpret_cast<const uint8_t*>(&v), sizeof(v)); };
    mix_u64(uint64_t(tensors.size()));
    for (size_t i = 0; i < tensors.size(); ++i) {
        const TensorDesc& d = tensors[i];
        mix(reinterpret_cast<const uint8_t*>(d.name.data()), d.name.size());
        mix_u64(uint64_t(d.n_dims));
        mix(reinterpret_cast<const uint8_t*>(d.ne), sizeof(d.ne));
        mix_u64(uint64_t(uint8_t(d.codec)));
        mix_u64(d.nbytes);
        mix_u64(d.aux_bytes);
        mix_u64(uint64_t(d.file_index));
        if (i < samples.size() && samples[i].data != nullptr && samples[i].bytes > 0u) {
            mix_u64(samples[i].bytes);
            mix(samples[i].data, size_t(samples[i].bytes));
        } else {
            mix_u64(0u);
        }
    }
    return h;
}

std::unique_ptr<WeightSource> open_gguf_weight_source(const std::string& path) {
    return std::make_unique<GgufWeightSource>(path);
}

std::unique_ptr<WeightSource> open_weight_source(const std::string& path, bool verify_payload_sha256) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        fitq::OpenOptions o;
        o.verify_payload_sha256 = verify_payload_sha256;
        return fitq::open_fitq_weight_source(path, o);
    }
    char magic[4] = {0, 0, 0, 0};
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("weights: cannot open '" + path + "'");
        in.read(magic, 4);
    }
    if (std::memcmp(magic, "FITQ", 4) == 0) {
        fitq::OpenOptions o;
        o.verify_payload_sha256 = verify_payload_sha256;
        return fitq::open_fitq_weight_source(path, o);
    }
    if (std::memcmp(magic, "GGUF", 4) == 0) return open_gguf_weight_source(path);
    throw std::runtime_error("weights: '" + path + "' is neither a GGUF nor a FITQ file (bad magic)");
}

} // namespace ember
