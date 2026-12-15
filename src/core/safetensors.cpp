// ember — zero-dependency mmap Safetensors reader (DFlash2 Phase D1).
// See include/ember/safetensors.h.
#include "ember/safetensors.h"

#include "ember/mini_json.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ember {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMaxSafetensorsHeaderBytes = 256ull * 1024ull * 1024ull; // 256 MiB guard

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("safetensors: cannot open '" + p.string() + "'");
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

uint64_t load_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

} // namespace

const char* safetensors_dtype_name(SafetensorsDtype dt) {
    switch (dt) {
        case SafetensorsDtype::BF16: return "BF16";
        case SafetensorsDtype::F16: return "F16";
        case SafetensorsDtype::F32: return "F32";
        case SafetensorsDtype::F64: return "F64";
        case SafetensorsDtype::I8: return "I8";
        case SafetensorsDtype::U8: return "U8";
        case SafetensorsDtype::I16: return "I16";
        case SafetensorsDtype::U16: return "U16";
        case SafetensorsDtype::I32: return "I32";
        case SafetensorsDtype::U32: return "U32";
        case SafetensorsDtype::I64: return "I64";
        case SafetensorsDtype::U64: return "U64";
        case SafetensorsDtype::BOOL: return "BOOL";
        case SafetensorsDtype::F8_E4M3: return "F8_E4M3";
        case SafetensorsDtype::F8_E5M2: return "F8_E5M2";
        case SafetensorsDtype::Unknown: return "Unknown";
    }
    return "Unknown";
}

SafetensorsDtype safetensors_dtype_from_string(const std::string& s) {
    if (s == "BF16") return SafetensorsDtype::BF16;
    if (s == "F16") return SafetensorsDtype::F16;
    if (s == "F32") return SafetensorsDtype::F32;
    if (s == "F64") return SafetensorsDtype::F64;
    if (s == "I8") return SafetensorsDtype::I8;
    if (s == "U8") return SafetensorsDtype::U8;
    if (s == "I16") return SafetensorsDtype::I16;
    if (s == "U16") return SafetensorsDtype::U16;
    if (s == "I32") return SafetensorsDtype::I32;
    if (s == "U32") return SafetensorsDtype::U32;
    if (s == "I64") return SafetensorsDtype::I64;
    if (s == "U64") return SafetensorsDtype::U64;
    if (s == "BOOL") return SafetensorsDtype::BOOL;
    if (s == "F8_E4M3") return SafetensorsDtype::F8_E4M3;
    if (s == "F8_E5M2") return SafetensorsDtype::F8_E5M2;
    return SafetensorsDtype::Unknown;
}

uint32_t safetensors_dtype_item_size(SafetensorsDtype dt) {
    switch (dt) {
        case SafetensorsDtype::BF16:
        case SafetensorsDtype::F16:
        case SafetensorsDtype::I16:
        case SafetensorsDtype::U16:
            return 2u;
        case SafetensorsDtype::F32:
        case SafetensorsDtype::I32:
        case SafetensorsDtype::U32:
            return 4u;
        case SafetensorsDtype::F64:
        case SafetensorsDtype::I64:
        case SafetensorsDtype::U64:
            return 8u;
        case SafetensorsDtype::I8:
        case SafetensorsDtype::U8:
        case SafetensorsDtype::BOOL:
        case SafetensorsDtype::F8_E4M3:
        case SafetensorsDtype::F8_E5M2:
            return 1u;
        case SafetensorsDtype::Unknown:
            return 0u;
    }
    return 0u;
}

uint64_t SafetensorsTensor::numel() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

SafetensorsSet::~SafetensorsSet() {
    for (auto& s : shards_) {
        if (s.map && s.size > 0) ::munmap(s.map, size_t(s.size));
        if (s.fd >= 0) ::close(s.fd);
    }
}

const SafetensorsTensor* SafetensorsSet::find(const std::string& name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

const SafetensorsTensor& SafetensorsSet::require(const std::string& name) const {
    const SafetensorsTensor* t = find(name);
    if (!t) {
        throw std::runtime_error("safetensors: missing required tensor '" + name + "'");
    }
    return *t;
}

void SafetensorsSet::load_shard(const std::string& shard_path, uint32_t shard_index,
                                const std::unordered_map<std::string, uint32_t>* expected_shard_map) {
    MappedShard ms;
    ms.path = shard_path;
    ms.fd = ::open(shard_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (ms.fd < 0) {
        throw std::runtime_error("safetensors: cannot open '" + shard_path + "': " +
                                 std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(ms.fd, &st) != 0) {
        const int err = errno;
        ::close(ms.fd);
        throw std::runtime_error("safetensors: fstat failed on '" + shard_path + "': " +
                                 std::strerror(err));
    }
    ms.size = uint64_t(st.st_size);
    if (ms.size < 8) {
        ::close(ms.fd);
        throw std::runtime_error("safetensors: '" + shard_path + "' is shorter than 8 bytes");
    }
    void* mapped = ::mmap(nullptr, size_t(ms.size), PROT_READ, MAP_PRIVATE, ms.fd, 0);
    if (mapped == MAP_FAILED) {
        const int err = errno;
        ::close(ms.fd);
        throw std::runtime_error("safetensors: mmap failed on '" + shard_path + "': " +
                                 std::strerror(err));
    }
    ms.map = static_cast<uint8_t*>(mapped);

    const uint64_t header_len = load_u64_le(ms.map);
    if (header_len == 0 || header_len > kMaxSafetensorsHeaderBytes || header_len > ms.size - 8) {
        ::munmap(ms.map, size_t(ms.size));
        ::close(ms.fd);
        throw std::runtime_error("safetensors: '" + shard_path + "' has invalid header length " +
                                 std::to_string(header_len) + " (file size " +
                                 std::to_string(ms.size) + ")");
    }
    ms.payload_offset = 8u + header_len;
    const uint64_t payload_bytes = ms.size - ms.payload_offset;

    // Keep shard owned immediately so any exception below cleanly unmaps it.
    shards_.push_back(ms);
    const uint8_t* payload_base = ms.map + ms.payload_offset;

    const std::string_view hdr_sv(reinterpret_cast<const char*>(ms.map + 8), size_t(header_len));
    mjson::Value root;
    try {
        root = mjson::parse(hdr_sv);
    } catch (const std::exception& e) {
        throw std::runtime_error("safetensors: '" + shard_path + "' bad JSON header: " + e.what());
    }
    if (!root.is_object()) {
        throw std::runtime_error("safetensors: '" + shard_path + "' header is not a JSON object");
    }

    for (const auto& mem : root.obj) {
        if (mem.key == "__metadata__") continue;
        const std::string& tname = mem.key;
        const mjson::Value& tv = mem.value;
        if (!tv.is_object()) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' entry is not an object");
        }
        const mjson::Value* v_dtype = tv.find("dtype");
        const mjson::Value* v_shape = tv.find("shape");
        const mjson::Value* v_offs = tv.find("data_offsets");
        if (!v_dtype || !v_dtype->is_string()) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' missing string 'dtype'");
        }
        if (!v_shape || !v_shape->is_array()) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' missing array 'shape'");
        }
        if (!v_offs || !v_offs->is_array() || v_offs->arr.size() != 2 ||
            !v_offs->arr[0].is_int() || !v_offs->arr[0].int_fits || v_offs->arr[0].i < 0 ||
            !v_offs->arr[1].is_int() || !v_offs->arr[1].int_fits || v_offs->arr[1].i < 0) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' invalid 'data_offsets'");
        }

        const SafetensorsDtype dt = safetensors_dtype_from_string(v_dtype->s);
        const uint32_t item_sz = safetensors_dtype_item_size(dt);
        if (dt == SafetensorsDtype::Unknown || item_sz == 0) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' unsupported dtype '" + v_dtype->s + "'");
        }

        std::vector<uint64_t> shape;
        shape.reserve(v_shape->arr.size());
        uint64_t numel = 1;
        for (const auto& dv : v_shape->arr) {
            if (!dv.is_int() || !dv.int_fits || dv.i < 0) {
                throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                         "' has negative or non-integer shape dim");
            }
            const uint64_t d = uint64_t(dv.i);
            shape.push_back(d);
            if (!checked_mul_u64(numel, d, numel)) {
                throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                         "' shape overflow");
            }
        }
        uint64_t expected_bytes = 0;
        if (!checked_mul_u64(numel, uint64_t(item_sz), expected_bytes)) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' byte size overflow");
        }

        const uint64_t off_begin = uint64_t(v_offs->arr[0].i);
        const uint64_t off_end = uint64_t(v_offs->arr[1].i);
        if (off_end < off_begin || off_end > payload_bytes) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' data_offsets [" + std::to_string(off_begin) + ", " +
                                     std::to_string(off_end) + "] out of payload bounds (" +
                                     std::to_string(payload_bytes) + ")");
        }
        const uint64_t span_bytes = off_end - off_begin;
        if (span_bytes != expected_bytes) {
            throw std::runtime_error("safetensors: '" + shard_path + "': tensor '" + tname +
                                     "' span bytes " + std::to_string(span_bytes) +
                                     " != shape*dtype bytes " + std::to_string(expected_bytes));
        }

        if (expected_shard_map) {
            const auto it = expected_shard_map->find(tname);
            if (it != expected_shard_map->end() && it->second != shard_index) {
                throw std::runtime_error("safetensors: tensor '" + tname + "' found in shard " +
                                         std::to_string(shard_index) + " but index expects shard " +
                                         std::to_string(it->second));
            }
        }

        if (index_.count(tname)) {
            throw std::runtime_error("safetensors: duplicate tensor '" + tname +
                                     "' across shards");
        }

        SafetensorsTensor t;
        t.name = tname;
        t.dtype = dt;
        t.shape = std::move(shape);
        t.shard_index = shard_index;
        t.data_offset = off_begin;
        t.nbytes = span_bytes;
        t.data = payload_base + off_begin;

        index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
    }
}

std::unique_ptr<SafetensorsSet> SafetensorsSet::open(const std::string& path_in) {
    std::unique_ptr<SafetensorsSet> set(new SafetensorsSet());
    std::error_code ec;
    const fs::path p = fs::absolute(fs::path(path_in), ec);
    if (ec || !fs::exists(p, ec)) {
        throw std::runtime_error("safetensors: path does not exist: '" + path_in + "'");
    }

    fs::path index_file;
    fs::path single_file;

    if (fs::is_directory(p, ec)) {
        set->root_dir_ = p.string();
        const fs::path idx = p / "model.safetensors.index.json";
        const fs::path single = p / "model.safetensors";
        if (fs::is_regular_file(idx, ec)) {
            index_file = idx;
        } else if (fs::is_regular_file(single, ec)) {
            single_file = single;
        } else {
            std::vector<fs::path> found;
            for (const auto& de : fs::directory_iterator(p, ec)) {
                if (de.is_regular_file(ec) && de.path().extension() == ".safetensors") {
                    found.push_back(de.path());
                }
            }
            if (found.size() == 1) {
                single_file = found[0];
            } else {
                throw std::runtime_error("safetensors: directory '" + path_in +
                                         "' has no model.safetensors(.index.json) and contains " +
                                         std::to_string(found.size()) + " *.safetensors files");
            }
        }
    } else {
        set->root_dir_ = p.parent_path().string();
        const std::string fname = p.filename().string();
        if (fname.size() >= 11 && fname.compare(fname.size() - 11, 11, ".index.json") == 0) {
            index_file = p;
        } else {
            single_file = p;
        }
    }

    if (!single_file.empty()) {
        set->shard_paths_.push_back(single_file.string());
        set->load_shard(single_file.string(), 0u, nullptr);
        return set;
    }

    // Sharded index.json
    const std::string idx_text = read_text_file(index_file);
    mjson::Value idx_root;
    try {
        idx_root = mjson::parse(idx_text);
    } catch (const std::exception& e) {
        throw std::runtime_error("safetensors: bad index JSON '" + index_file.string() +
                                 "': " + e.what());
    }
    const mjson::Value* wm = idx_root.is_object() ? idx_root.find("weight_map") : nullptr;
    if (!wm || !wm->is_object() || wm->obj.empty()) {
        throw std::runtime_error("safetensors: index '" + index_file.string() +
                                 "' missing non-empty 'weight_map' object");
    }

    std::unordered_map<std::string, uint32_t> file_to_idx;
    std::unordered_map<std::string, uint32_t> expected_shard;
    expected_shard.reserve(wm->obj.size());

    // Deterministic shard order: sorted unique filenames
    std::set<std::string> unique_files;
    for (const auto& mem : wm->obj) {
        if (!mem.value.is_string() || mem.value.s.empty()) {
            throw std::runtime_error("safetensors: index weight_map entry '" + mem.key +
                                     "' is not a non-empty filename string");
        }
        const std::string& rel = mem.value.s;
        if (rel.find('/') != std::string::npos || rel.find('\\') != std::string::npos ||
            rel == "." || rel == "..") {
            throw std::runtime_error("safetensors: index shard filename '" + rel +
                                     "' must be a plain filename in the checkpoint directory");
        }
        unique_files.insert(rel);
    }

    const fs::path base_dir(set->root_dir_);
    for (const auto& rel : unique_files) {
        const uint32_t sidx = uint32_t(set->shard_paths_.size());
        file_to_idx.emplace(rel, sidx);
        set->shard_paths_.push_back((base_dir / rel).string());
    }
    for (const auto& mem : wm->obj) {
        expected_shard.emplace(mem.key, file_to_idx.at(mem.value.s));
    }

    for (uint32_t i = 0; i < uint32_t(set->shard_paths_.size()); ++i) {
        set->load_shard(set->shard_paths_[i], i, &expected_shard);
    }

    // Verify every tensor listed in weight_map was actually present in its shard.
    for (const auto& mem : wm->obj) {
        if (!set->find(mem.key)) {
            throw std::runtime_error("safetensors: tensor '" + mem.key +
                                     "' listed in weight_map was not found in shard '" +
                                     mem.value.s + "'");
        }
    }

    return set;
}

} // namespace ember
