// In-memory GGUF v3 writer for tests: builds small synthetic files (valid and
// deliberately corrupt) without any dependency on the reader under test.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace ember_test {

inline void put_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
inline void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
inline void put_f32(std::vector<uint8_t>& b, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    put_u32(b, bits);
}
inline void put_f64(std::vector<uint8_t>& b, double v) {
    uint64_t bits;
    std::memcpy(&bits, &v, 8);
    put_u64(b, bits);
}
inline void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// GGUF value type ids (v3)
constexpr uint32_t VT_UINT8 = 0, VT_INT8 = 1, VT_UINT16 = 2, VT_INT16 = 3,
                    VT_UINT32 = 4, VT_INT32 = 5, VT_FLOAT32 = 6, VT_BOOL = 7,
                    VT_STRING = 8, VT_ARRAY = 9, VT_UINT64 = 10, VT_INT64 = 11,
                    VT_FLOAT64 = 12;

class GgufBuilder {
public:
    GgufBuilder() {
        put_u32(buf_, 0x46554747); // "GGUF"
        put_u32(buf_, 3);          // version
        // GGUF v3 header order: magic, version, tensor_count, kv_count
        tensor_count_off_ = buf_.size();
        put_u64(buf_, 0);          // tensor count placeholder
        kv_count_off_ = buf_.size();
        put_u64(buf_, 0);          // kv count placeholder
    }

    // ---- KV helpers ----------------------------------------------------------
    void kv_string(const std::string& k, const std::string& v) {
        put_str(buf_, k);
        put_u32(buf_, VT_STRING);
        put_str(buf_, v);
        ++n_kv_;
    }
    void kv_u32(const std::string& k, uint32_t v) {
        put_str(buf_, k);
        put_u32(buf_, VT_UINT32);
        put_u32(buf_, v);
        ++n_kv_;
    }
    void kv_u64(const std::string& k, uint64_t v) {
        put_str(buf_, k);
        put_u32(buf_, VT_UINT64);
        put_u64(buf_, v);
        ++n_kv_;
    }
    void kv_f32(const std::string& k, float v) {
        put_str(buf_, k);
        put_u32(buf_, VT_FLOAT32);
        put_f32(buf_, v);
        ++n_kv_;
    }
    void kv_f64(const std::string& k, double v) {
        put_str(buf_, k);
        put_u32(buf_, VT_FLOAT64);
        put_f64(buf_, v);
        ++n_kv_;
    }
    void kv_bool(const std::string& k, bool v) {
        put_str(buf_, k);
        put_u32(buf_, VT_BOOL);
        put_u8(buf_, v ? 1 : 0);
        ++n_kv_;
    }
    void kv_array_u64(const std::string& k, const std::vector<uint64_t>& v) {
        put_str(buf_, k);
        put_u32(buf_, VT_ARRAY);
        put_u32(buf_, VT_UINT64);
        put_u64(buf_, v.size());
        for (uint64_t x : v) put_u64(buf_, x);
        ++n_kv_;
    }
    void kv_array_i64(const std::string& k, const std::vector<int64_t>& v) {
        put_str(buf_, k);
        put_u32(buf_, VT_ARRAY);
        put_u32(buf_, VT_INT64);
        put_u64(buf_, v.size());
        for (int64_t x : v) put_u64(buf_, uint64_t(x));
        ++n_kv_;
    }
    void kv_array_string(const std::string& k, const std::vector<std::string>& v) {
        put_str(buf_, k);
        put_u32(buf_, VT_ARRAY);
        put_u32(buf_, VT_STRING);
        put_u64(buf_, v.size());
        for (const auto& x : v) put_str(buf_, x);
        ++n_kv_;
    }
    void kv_array_f32(const std::string& k, const std::vector<float>& v) {
        put_str(buf_, k);
        put_u32(buf_, VT_ARRAY);
        put_u32(buf_, VT_FLOAT32);
        put_u64(buf_, v.size());
        for (float x : v) put_f32(buf_, x);
        ++n_kv_;
    }

    // Deliberately corrupt: STRING value whose declared length is huge but
    // whose bytes are absent. For the truncation tests.
    void kv_string_corrupt_len(const std::string& k, uint64_t declared_len) {
        put_str(buf_, k);
        put_u32(buf_, VT_STRING);
        put_u64(buf_, declared_len);
        // no bytes follow
        ++n_kv_;
    }

    // ---- tensor helpers --------------------------------------------------------
    // ne is GGML order (ne[0] innermost); nbytes is computed by the caller and
    // must match what the reader expects for (type, ne).
    void tensor_info(const std::string& name, uint32_t type_id, const uint64_t ne[4],
                     uint32_t n_dims, uint64_t offset) {
        put_str(buf_, name);
        put_u32(buf_, n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) put_u64(buf_, ne[d]);
        put_u32(buf_, type_id);
        put_u64(buf_, offset);
        ++n_tensors_;
    }

    void raw(const uint8_t* p, size_t n) { buf_.insert(buf_.end(), p, p + n); }
    void pad_to(uint64_t target, uint8_t fill = 0) {
        while (buf_.size() < target) buf_.push_back(fill);
    }

    // Patch the counts in the header (call before taking bytes()).
    void finalize() {
        patch_at(kv_count_off_, n_kv_);
        patch_at(tensor_count_off_, n_tensors_);
    }

    const std::vector<uint8_t>& bytes() const { return buf_; }

private:
    void patch_at(size_t off, uint64_t v) {
        for (int i = 0; i < 8; ++i) buf_[off + i] = uint8_t(v >> (8 * i));
    }
    std::vector<uint8_t> buf_;
    size_t kv_count_off_ = 0;
    size_t tensor_count_off_ = 0;
    uint64_t n_kv_ = 0;
    uint64_t n_tensors_ = 0;
};

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// A tiny valid single-file GGUF: 2 KVs, 2 F32 tensors, alignment `alignment`.
// Tensor bytes are a recognizable counter pattern. Returns the file bytes.
inline std::vector<uint8_t> make_simple_gguf(uint32_t alignment = 32) {
    GgufBuilder g;
    g.kv_string("general.architecture", "test");
    if (alignment != 32) g.kv_u32("general.alignment", alignment);

    struct T {
        const char* name;
        uint64_t ne[4];
        uint32_t n_dims;
    };
    const T ts[] = {
        {"t.a", {4, 3, 1, 1}, 2},
        {"t.b", {5, 1, 1, 1}, 1},
    };

    // pass 1: tensor infos with computed offsets
    uint64_t offsets[2] = {0, 0};
    uint64_t total_data = 0;
    for (int i = 0; i < 2; ++i) {
        offsets[i] = total_data;
        g.tensor_info(ts[i].name, /*F32*/ 0, ts[i].ne, ts[i].n_dims, offsets[i]);
        const uint64_t n_elem = ts[i].ne[0] * ts[i].ne[1];
        total_data = align_up(total_data + n_elem * 4, alignment);
    }
    // pad from the end of the infos to the aligned data section
    g.pad_to(align_up(g.bytes().size(), alignment), 0xAA);
    // pass 2: data section, counter pattern in tensor bytes, 0xEE padding
    {
        std::vector<uint8_t> data(size_t(total_data), 0xEE);
        uint8_t counter = 3;
        for (int i = 0; i < 2; ++i) {
            const uint64_t n_bytes = ts[i].ne[0] * ts[i].ne[1] * 4;
            for (uint64_t j = 0; j < n_bytes; ++j) {
                data[size_t(offsets[i]) + size_t(j)] = counter++;
            }
        }
        g.raw(data.data(), data.size());
    }
    g.finalize();
    return g.bytes();
}

inline void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

} // namespace ember_test
