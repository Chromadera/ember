// ember — zero-dependency mmap Safetensors reader (DFlash2 Phase D1).
//
// Supports both single-file checkpoints (`model.safetensors` or an explicit
// `*.safetensors` path) and Hugging Face sharded checkpoints
// (`model.safetensors.index.json` + shard files in the same directory).
//
// Binary layout (safetensors spec):
//   [0..8)                  uint64_t little-endian header_len (N)
//   [8..8+N)                UTF-8 JSON header mapping tensor name ->
//                           {"dtype": "...", "shape": [...], "data_offsets": [begin, end]}
//                           plus optional "__metadata__" object (ignored).
//   [8+N..file_size)        raw tensor payload; offsets are relative to (8 + N).
//
// All JSON parsing goes through ember::mjson (duplicate keys rejected, strict RFC 8259).
// Every offset, size, shape product, and file boundary is bounds-checked on open().
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember {

enum class SafetensorsDtype : uint8_t {
    BF16 = 0,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    BOOL,
    F8_E4M3,
    F8_E5M2,
    Unknown = 255,
};

const char* safetensors_dtype_name(SafetensorsDtype dt);
SafetensorsDtype safetensors_dtype_from_string(const std::string& s);
uint32_t safetensors_dtype_item_size(SafetensorsDtype dt);

struct SafetensorsTensor {
    std::string           name;
    SafetensorsDtype      dtype = SafetensorsDtype::Unknown;
    std::vector<uint64_t> shape;
    uint32_t              shard_index = 0;
    uint64_t              data_offset = 0; // byte offset relative to shard payload start
    uint64_t              nbytes = 0;
    const uint8_t*        data = nullptr;  // direct mmap pointer (valid for SafetensorsSet lifetime)

    uint64_t numel() const;
};

// Read-only mmap view of one `.safetensors` file or a directory containing
// `model.safetensors` / `model.safetensors.index.json`.
class SafetensorsSet {
public:
    // `path` may be:
    //   - a single `.safetensors` file,
    //   - a `*.safetensors.index.json` file, or
    //   - a directory containing `model.safetensors.index.json`, `model.safetensors`,
    //     or a single `*.safetensors` file.
    // Throws std::runtime_error on any I/O, JSON, dtype, shape, or bounds error.
    static std::unique_ptr<SafetensorsSet> open(const std::string& path);

    ~SafetensorsSet();
    SafetensorsSet(const SafetensorsSet&) = delete;
    SafetensorsSet& operator=(const SafetensorsSet&) = delete;

    const std::string& root_dir() const { return root_dir_; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }
    const std::vector<SafetensorsTensor>& tensors() const { return tensors_; }

    const SafetensorsTensor* find(const std::string& name) const;
    // Throws std::runtime_error naming the missing tensor.
    const SafetensorsTensor& require(const std::string& name) const;

private:
    struct MappedShard {
        std::string path;
        int         fd = -1;
        uint8_t*    map = nullptr;
        uint64_t    size = 0;
        uint64_t    payload_offset = 0;
    };

    SafetensorsSet() = default;
    void load_shard(const std::string& shard_path, uint32_t shard_index,
                    const std::unordered_map<std::string, uint32_t>* expected_shard_map);

    std::string                               root_dir_;
    std::vector<std::string>                  shard_paths_;
    std::vector<MappedShard>                  shards_;
    std::vector<SafetensorsTensor>            tensors_;
    std::unordered_map<std::string, size_t>   index_;
};

} // namespace ember
