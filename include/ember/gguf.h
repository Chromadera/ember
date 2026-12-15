// ember — mmap-based GGUF v3 reader (P0.2).
//
// Supports multi-file splits ("-0000K-of-0000N.gguf"), all KV value types
// including arrays, zero-copy TensorViews into the mmaps, and full bounds
// checking: a truncated or corrupt file throws std::runtime_error, never UB.
// Tensor dims are stored GGML-style: ne[0] is the innermost dimension.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember {

// GGUF metadata value types (gguf-py constants, v3).
enum class GgufValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

// One metadata value. Scalars keep their raw bits in `u` (unsigned view) and
// `f` (float view); STRING keeps bytes in `s`; ARRAY keeps elements in `arr`
// with `array_type` describing the element type.
struct GgufValue {
    GgufValueType type = GgufValueType::UINT8;
    GgufValueType array_type = GgufValueType::UINT8; // element type when type == ARRAY
    uint64_t u = 0;
    double   f = 0;
    std::string s;
    std::vector<GgufValue> arr;

    // typed accessors; throw with the key name when the type is wrong
    uint64_t    as_u64(const char* key) const;
    int64_t     as_i64(const char* key) const;
    double      as_f64(const char* key) const;
    bool        as_bool(const char* key) const;
    std::string as_string(const char* key) const;
    const std::vector<GgufValue>& as_array(const char* key) const;
};

struct GgufKV {
    std::string key;
    GgufValue   value;
};

// Tensor metadata from one shard. `offset` is relative to that shard's data
// section. `nbytes` is computed from the ggml type and dims (checked against
// the file size when a view is taken).
struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4] = {1, 1, 1, 1}; // GGML order, ne[0] innermost
    uint32_t    ggml_type_id = 0;
    uint64_t    offset = 0;           // bytes from the shard's data section
    uint64_t    nbytes = 0;           // packed bytes
    uint32_t    file_index = 0;       // shard that holds the data
};

// Zero-copy view of tensor data living in a shard mmap.
//
// `file_offset` and `shard_path` locate the same bytes in the *file* rather
// than in the mmap, so a caller that wants to bypass the page cache (e.g.
// `NgramRowGather`'s `io_uring` + `O_DIRECT` path) needs no extra bookkeeping:
// `file_offset` is the absolute byte offset (`shard.data_offset + info.offset`)
// and `shard_path` is the NUL-terminated shard path. Both have the same
// lifetime contract as `data`: they are owned by the GgufFile (they point into
// its shard bookkeeping, which is complete before open() returns and is never
// mutated afterwards), so they stay valid until that GgufFile is destroyed.
// A default-constructed / hand-filled view leaves them at their defaults (0 /
// nullptr), which readers must treat as "file location unknown".
struct TensorView {
    uint32_t    ggml_type_id = 0;
    uint64_t    ne[4] = {1, 1, 1, 1};
    const uint8_t* data = nullptr;   // points into the shard mmap
    uint64_t    nbytes = 0;
    uint32_t    file_index = 0;
    uint64_t    file_offset = 0;     // absolute byte offset of `data` in the shard file
    const char* shard_path = nullptr; // shard file path (owned by the GgufFile)
};

class GgufFile {
public:
    // Opens `path` (must be the FIRST shard of a split model when splits
    // exist) and every additional shard referenced by split.*. Throws
    // std::runtime_error on any malformed input.
    static GgufFile open(const std::string& path);

    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    GgufFile(GgufFile&& o) noexcept { move_from(o); }
    GgufFile& operator=(GgufFile&& o) noexcept { unmap_all(); move_from(o); return *this; }
    ~GgufFile() { unmap_all(); }

    // -- metadata ------------------------------------------------------------
    const std::vector<GgufKV>& kv() const { return kv_; }
    const GgufValue* find(const std::string& key) const;

    // Typed getters with the GGUF error-message conventions of this engine:
    // required keys throw naming the key; `found` (when non-null) is set
    // instead for optional keys.
    uint64_t get_u64(const std::string& key, bool* found = nullptr) const;
    int64_t  get_i64(const std::string& key, bool* found = nullptr) const;
    double   get_f64(const std::string& key, bool* found = nullptr) const;
    bool     get_bool(const std::string& key, bool* found = nullptr) const;
    std::string get_string(const std::string& key, bool* found = nullptr) const;
    const std::vector<GgufValue>* get_array(const std::string& key, bool* found = nullptr) const;

    // -- tensors -------------------------------------------------------------
    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const GgufTensorInfo* find_tensor(const std::string& name) const;

    // Zero-copy pointer to a tensor's bytes. Bounds-checked against the shard
    // file size: a truncated file throws instead of returning a bad pointer.
    TensorView tensor_view(const GgufTensorInfo& info) const;

    // -- file bookkeeping ----------------------------------------------------
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    uint32_t split_count() const { return split_count_; }
    uint64_t total_tensor_count() const { return declared_total_tensors_; } // split.tensors.count (0 when absent)
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }
    // Byte offset of shard `idx`'s tensor-data section in its file (the base
    // that GgufTensorInfo::offset is relative to). Throws when out of range.
    uint64_t shard_data_offset(uint32_t idx) const;
    // Sum of all tensor nbytes (no I/O).
    uint64_t tensor_bytes_total() const;

    // Raw read of the first `n` bytes of a tensor (for header-only tests).
    // Returns fewer bytes when the tensor is shorter than n.
    std::vector<uint8_t> read_tensor_prefix(const std::string& name, uint64_t n) const;

    // -- fused-tensor row splits (zero-copy) -----------------------------------
    // Replaces the 2-D tensor `fused` ([K, rows_a + rows_b], rows contiguous) by two
    // tensors `name_a` = rows [0, rows_a) and `name_b` = rows [rows_a, ne[1]) that view
    // the same mmap bytes (offset + row_bytes * rows_a; no dequant, any ggml type).
    // A scalar or per-row F32 side tensor `<fused stem>.scale` is split along with it.
    // Throws when `fused` is missing/not 2-D, rows_a is out of range, or a target name
    // already exists. The fused name disappears from tensors()/find_tensor().
    void split_rows(const std::string& fused, const std::string& name_a, uint64_t rows_a,
                    const std::string& name_b);

    // Names of the fused tensors that open() split automatically. Modern llama.cpp
    // qwen4exp/qwen35 converters (conversion/qwen.py _SHARED_INPUT_MERGES) concatenate
    // shared-input projections along the output rows:
    //   blk.N.hc_attn_down_inject = [hc_attn_down | hc_attn_inject]   (inject = hc rows)
    //   blk.N.hc_ffn_down_inject  = [hc_ffn_down  | hc_ffn_inject]
    //   blk.N.attn_qkv_gate       = [attn_qkv     | attn_gate]        (gate = value_dim rows)
    //   blk.N.ssm_beta_alpha      = [ssm_beta     | ssm_alpha]        (equal halves)
    // open() splits each one back into the unfused names whenever NEITHER unfused name
    // is present, so every consumer (catalog, Tier-G loader, MTP loader) is layout-agnostic.
    const std::vector<std::string>& fused_splits() const { return fused_splits_; }

private:
    struct Shard {
        std::string path;
        uint8_t* map = nullptr;
        uint64_t map_size = 0;
        uint64_t data_offset = 0; // start of tensor data section
        uint32_t split_no = 0;
    };

    void move_from(GgufFile& o) noexcept;
    void unmap_all() noexcept;

    void load_shard(const std::string& path, bool first, uint32_t expect_split_no);
    void split_known_fused();

    std::vector<Shard> shards_;
    std::vector<GgufKV> kv_;
    std::unordered_map<std::string, size_t> kv_index_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32; // general.alignment, default 32
    uint32_t split_count_ = 1;
    uint32_t declared_total_tensors_ = 0; // split.tensors.count, 0 when absent
    std::vector<std::string> shard_paths_;
    std::vector<std::string> fused_splits_;
    struct Cursor {
        const uint8_t* p;
        uint64_t left;
        const char* where; // context for error messages
        void need(uint64_t n) const {
            if (left < n) {
                throw std::runtime_error(std::string("corrupt GGUF (") + where +
                                         "): truncated file, need " + std::to_string(n) +
                                         " bytes, have " + std::to_string(left));
            }
        }
        uint64_t u64() { need(8); uint64_t v; std::memcpy(&v, p, 8); p += 8; left -= 8; return v; }
        uint32_t u32() { need(4); uint32_t v; std::memcpy(&v, p, 4); p += 4; left -= 4; return v; }
        uint16_t u16() { need(2); uint16_t v; std::memcpy(&v, p, 2); p += 2; left -= 2; return v; }
        uint8_t  u8()  { need(1); uint8_t v = *p; p += 1; left -= 1; return v; }
        int64_t  i64() { return int64_t(u64()); }
        int32_t  i32() { return int32_t(u32()); }
        int16_t  i16() { return int16_t(u16()); }
        int8_t   i8()  { return int8_t(u8()); }
        double   f64() { need(8); double v; std::memcpy(&v, p, 8); p += 8; left -= 8; return v; }
        float    f32() { need(4); float v; std::memcpy(&v, p, 4); p += 4; left -= 4; return v; }
        std::string str(uint64_t max_len) {
            const uint64_t len = u64();
            if (len > max_len) {
                throw std::runtime_error(std::string("corrupt GGUF (") + where +
                                         "): string length " + std::to_string(len) +
                                         " exceeds maximum " + std::to_string(max_len));
            }
            need(len);
            std::string s(reinterpret_cast<const char*>(p), size_t(len));
            p += len; left -= len;
            return s;
        }
    };

    GgufValue read_value(Cursor& c, GgufValueType t, int depth);

public:
    // sanity limits, mirroring gguf-py
    static constexpr uint64_t kMaxStringLen = 1ull << 30;
    static constexpr uint64_t kMaxArrayElems = 1ull << 30;
    static constexpr int kMaxValueDepth = 4;
};

} // namespace ember
