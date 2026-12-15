// mmap-based GGUF v3 reader implementation. See include/ember/gguf.h.
#include "ember/gguf.h"
#include "ember/quant.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ember {
namespace {

constexpr uint32_t GGUF_MAGIC = 0x46554747; // "GGUF" little-endian
constexpr uint32_t GGUF_SUPPORTED_VERSION = 3;

uint64_t align_up(uint64_t v, uint64_t a) { return ((v + a - 1) / a) * a; }

// "-0000K-of-0000N.gguf" split naming (5-digit, 1-based file index).
const std::regex& split_name_regex() {
    static const std::regex r(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
    return r;
}

struct MappedFile {
    uint8_t* data = nullptr;
    uint64_t size = 0;

    explicit MappedFile(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("cannot open GGUF '" + path + "': " + std::strerror(errno));
        }
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            const int e = errno;
            ::close(fd);
            throw std::runtime_error("cannot stat GGUF '" + path + "': " + std::strerror(e));
        }
        const uint64_t sz = uint64_t(st.st_size);
        if (sz < 12) {
            ::close(fd);
            throw std::runtime_error("GGUF '" + path + "' is too small to hold a GGUF header (" +
                                     std::to_string(sz) + " bytes)");
        }
        void* m = mmap(nullptr, size_t(sz), PROT_READ, MAP_PRIVATE, fd, 0);
        const int mmap_errno = errno;
        ::close(fd);
        if (m == MAP_FAILED) {
            throw std::runtime_error("cannot mmap GGUF '" + path + "': " + std::strerror(mmap_errno));
        }
        data = static_cast<uint8_t*>(m);
        size = sz;
    }
    ~MappedFile() { if (data) munmap(data, size_t(size)); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
};

} // namespace

// ---------------------------------------------------------------------------
// GgufValue typed accessors
// ---------------------------------------------------------------------------

uint64_t GgufValue::as_u64(const char* key) const {
    switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64:
    case GgufValueType::BOOL:
        return u;
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64:
        return u; // two's-complement reinterpret
    case GgufValueType::FLOAT32:
    case GgufValueType::FLOAT64:
        return uint64_t(f);
    default:
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not a scalar integer");
    }
}

int64_t GgufValue::as_i64(const char* key) const {
    switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64:
        return int64_t(u);
    case GgufValueType::BOOL:
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64: {
        int64_t x;
        std::memcpy(&x, &u, sizeof(x));
        return x;
    }
    case GgufValueType::FLOAT32:
    case GgufValueType::FLOAT64:
        return int64_t(f);
    default:
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not a scalar integer");
    }
}

double GgufValue::as_f64(const char* key) const {
    switch (type) {
    case GgufValueType::FLOAT32:
    case GgufValueType::FLOAT64:
        return f;
    case GgufValueType::UINT8:
    case GgufValueType::UINT16:
    case GgufValueType::UINT32:
    case GgufValueType::UINT64:
    case GgufValueType::BOOL:
        return double(u);
    case GgufValueType::INT8:
    case GgufValueType::INT16:
    case GgufValueType::INT32:
    case GgufValueType::INT64: {
        int64_t x;
        std::memcpy(&x, &u, sizeof(x));
        return double(x);
    }
    default:
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not a scalar number");
    }
}

bool GgufValue::as_bool(const char* key) const {
    if (type != GgufValueType::BOOL) {
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not a BOOL");
    }
    return u != 0;
}

std::string GgufValue::as_string(const char* key) const {
    if (type != GgufValueType::STRING) {
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not a STRING");
    }
    return s;
}

const std::vector<GgufValue>& GgufValue::as_array(const char* key) const {
    if (type != GgufValueType::ARRAY) {
        throw std::runtime_error(std::string("GGUF key '") + key + "' is not an ARRAY");
    }
    return arr;
}

// ---------------------------------------------------------------------------
// Ownership helpers
// ---------------------------------------------------------------------------

void GgufFile::move_from(GgufFile& o) noexcept {
    shards_ = std::move(o.shards_);
    kv_ = std::move(o.kv_);
    kv_index_ = std::move(o.kv_index_);
    tensors_ = std::move(o.tensors_);
    tensor_index_ = std::move(o.tensor_index_);
    version_ = o.version_;
    alignment_ = o.alignment_;
    split_count_ = o.split_count_;
    declared_total_tensors_ = o.declared_total_tensors_;
    shard_paths_ = std::move(o.shard_paths_);
    fused_splits_ = std::move(o.fused_splits_);
    o.fused_splits_.clear();
    o.shards_.clear();
    o.kv_.clear();
    o.kv_index_.clear();
    o.tensors_.clear();
    o.tensor_index_.clear();
    o.shard_paths_.clear();
    o.version_ = 0;
    o.alignment_ = 32;
    o.split_count_ = 1;
    o.declared_total_tensors_ = 0;
}

void GgufFile::unmap_all() noexcept {
    for (auto& s : shards_) {
        if (s.map) munmap(s.map, size_t(s.map_size));
        s.map = nullptr;
        s.map_size = 0;
    }
    shards_.clear();
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

GgufValue GgufFile::read_value(Cursor& c, GgufValueType t, int depth) {
    if (depth > kMaxValueDepth) {
        throw std::runtime_error(std::string("corrupt GGUF (") + c.where +
                                 "): value nesting deeper than " + std::to_string(kMaxValueDepth));
    }
    GgufValue v;
    v.type = t;
    switch (t) {
    case GgufValueType::UINT8:  v.u = c.u8();   v.f = double(v.u); break;
    case GgufValueType::INT8: { const int8_t x = c.i8();   std::memcpy(&v.u, &x, 1); v.f = double(x); break; }
    case GgufValueType::UINT16: v.u = c.u16();  v.f = double(v.u); break;
    case GgufValueType::INT16: { const int16_t x = c.i16(); std::memcpy(&v.u, &x, 2); v.f = double(x); break; }
    case GgufValueType::UINT32: v.u = c.u32();  v.f = double(v.u); break;
    case GgufValueType::INT32: { const int32_t x = c.i32(); std::memcpy(&v.u, &x, 4); v.f = double(x); break; }
    case GgufValueType::UINT64: v.u = c.u64();  v.f = double(v.u); break;
    case GgufValueType::INT64: { const int64_t x = c.i64(); std::memcpy(&v.u, &x, 8); v.f = double(x); break; }
    case GgufValueType::FLOAT32: v.f = c.f32(); break;
    case GgufValueType::FLOAT64: v.f = c.f64(); break;
    case GgufValueType::BOOL:    v.u = c.u8() ? 1 : 0; v.f = double(v.u); break;
    case GgufValueType::STRING:
        v.s = c.str(kMaxStringLen);
        break;
    case GgufValueType::ARRAY: {
        const uint32_t elem_id = c.u32();
        if (elem_id > uint32_t(GgufValueType::FLOAT64)) {
            throw std::runtime_error(std::string("corrupt GGUF (") + c.where +
                                     "): array element type id " + std::to_string(elem_id) + " is unknown");
        }
        const uint64_t n = c.u64();
        if (n > kMaxArrayElems) {
            throw std::runtime_error(std::string("corrupt GGUF (") + c.where +
                                     "): array length " + std::to_string(n) +
                                     " exceeds maximum " + std::to_string(kMaxArrayElems));
        }
        v.array_type = static_cast<GgufValueType>(elem_id);
        v.arr.resize(size_t(n));
        for (uint64_t i = 0; i < n; ++i) {
            v.arr[size_t(i)] = read_value(c, v.array_type, depth + 1);
        }
        break;
    }
    default:
        throw std::runtime_error(std::string("corrupt GGUF (") + c.where +
                                 "): unknown value type id " + std::to_string(uint32_t(t)));
    }
    return v;
}

void GgufFile::load_shard(const std::string& path, bool first, uint32_t expect_split_no) {
    MappedFile file(path);

    shards_.emplace_back();
    Shard& shard = shards_.back();
    shard.path = path;
    shard.split_no = expect_split_no;

    Cursor c{file.data, file.size, "header"};

    const uint32_t magic = c.u32();
    if (magic != GGUF_MAGIC) {
        char buf[5] = {0, 0, 0, 0, 0};
        std::memcpy(buf, &magic, 4);
        throw std::runtime_error("GGUF '" + path + "': bad magic '" + buf + "' (expected 'GGUF')");
    }
    const uint32_t ver = c.u32();
    if (ver != GGUF_SUPPORTED_VERSION) {
        throw std::runtime_error("GGUF '" + path + "': version " + std::to_string(ver) +
                                 " is not supported (ember reads GGUF v3 only)");
    }
    const uint64_t n_tensors = c.u64();
    const uint64_t n_kv = c.u64();
    if (n_tensors > kMaxArrayElems || n_kv > kMaxArrayElems) {
        throw std::runtime_error("GGUF '" + path + "': implausible counts (tensors " +
                                 std::to_string(n_tensors) + ", kv " + std::to_string(n_kv) + ")");
    }

    // --- metadata block ------------------------------------------------------
    // Parse this shard's KVs into a local set first: split.no / split.count
    // must be validated per shard BEFORE the first shard's values win the
    // global merge.
    std::vector<GgufKV> shard_kv;
    std::unordered_map<std::string, size_t> shard_kv_index;
    const auto shard_find = [&](const std::string& k) -> const GgufValue* {
        const auto it = shard_kv_index.find(k);
        return it == shard_kv_index.end() ? nullptr : &shard_kv[it->second].value;
    };
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str(kMaxStringLen);
        const uint32_t type_id = c.u32();
        if (type_id > uint32_t(GgufValueType::FLOAT64)) {
            throw std::runtime_error("GGUF '" + path + "': key '" + key +
                                     "' has unknown value type id " + std::to_string(type_id));
        }
        GgufValue value = read_value(c, static_cast<GgufValueType>(type_id), 0);
        if (shard_kv_index.count(key)) {
            throw std::runtime_error("GGUF '" + path + "': duplicate metadata key '" + key + "'");
        }
        shard_kv_index.emplace(key, shard_kv.size());
        shard_kv.push_back(GgufKV{key, std::move(value)});
    }

    if (first) {
        version_ = ver;
        const GgufValue* sc = shard_find("split.count");
        if (sc) {
            const uint64_t n = sc->as_u64("split.count");
            if (n == 0 || n > 65535) {
                throw std::runtime_error("GGUF '" + path + "': split.count " + std::to_string(n) +
                                          " is out of range");
            }
            split_count_ = uint32_t(n);
        }
        const GgufValue* no = shard_find("split.no");
        if (no && no->as_u64("split.no") != 0) {
            throw std::runtime_error("GGUF '" + path + "': split.no is " +
                                     std::to_string(no->as_u64("split.no")) +
                                     "; a split model must be loaded from its first shard (-00001-of-NNNNN.gguf)");
        }
        const GgufValue* total = shard_find("split.tensors.count");
        if (total) declared_total_tensors_ = uint32_t(total->as_u64("split.tensors.count"));

        const GgufValue* al = shard_find("general.alignment");
        if (al) {
            const uint64_t a = al->as_u64("general.alignment");
            if (a == 0 || (a & (a - 1)) != 0) {
                throw std::runtime_error("GGUF '" + path + "': general.alignment must be a power of two, got " +
                                         std::to_string(a));
            }
            alignment_ = uint32_t(a);
        }
    } else {
        const GgufValue* no = shard_find("split.no");
        if (!no || no->as_u64("split.no") != expect_split_no) {
            throw std::runtime_error("GGUF '" + path + "': split.no " +
                                     (no ? std::to_string(no->as_u64("split.no")) : std::string("missing")) +
                                     " does not match the shard's position " + std::to_string(expect_split_no));
        }
        const GgufValue* sc = shard_find("split.count");
        if (sc && sc->as_u64("split.count") != split_count_) {
            throw std::runtime_error("GGUF '" + path + "': split.count " +
                                     std::to_string(sc->as_u64("split.count")) +
                                     " disagrees with the first shard's " + std::to_string(split_count_));
        }
    }

    // merge: the first shard's metadata is canonical; later shards only add
    // keys the first shard lacks (split.* and nothing else in practice)
    for (auto& e : shard_kv) {
        if (kv_index_.count(e.key)) continue;
        kv_index_.emplace(e.key, kv_.size());
        kv_.push_back(std::move(e));
    }

    // --- tensor info block ---------------------------------------------------
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo info;
        info.name = c.str(kMaxStringLen);
        info.file_index = uint32_t(shards_.size() - 1);
        const uint32_t n_dims = c.u32();
        if (n_dims > GGML_MAX_DIMS) {
            throw std::runtime_error("GGUF '" + path + "': tensor '" + info.name + "' has " +
                                     std::to_string(n_dims) + " dimensions (max " + std::to_string(GGML_MAX_DIMS) + ")");
        }
        info.n_dims = n_dims;
        for (uint32_t d = 0; d < n_dims; ++d) {
            info.ne[d] = c.u64();
        }
        for (uint32_t d = n_dims; d < GGML_MAX_DIMS; ++d) info.ne[d] = 1;
        const uint32_t type_id = c.u32();
        info.ggml_type_id = type_id;
        const GgmlType t = ggml_type_from_id(type_id); // throws on holes/unknown ids
        info.offset = c.u64();

        if (tensor_index_.count(info.name)) {
            throw std::runtime_error("GGUF: duplicated tensor name '" + info.name +
                                    "' (shard '" + path + "')");
        }
        info.nbytes = ggml_nbytes(t, info.ne); // throws when not block-divisible
        tensor_index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }

    // --- data section location ------------------------------------------------
    shard.data_offset = align_up(uint64_t(c.p - file.data), alignment_);

    // validate every tensor extent against this file up front so a truncated
    // file never yields a wild pointer later
    const uint32_t my_index = uint32_t(shards_.size() - 1);
    for (const auto& t : tensors_) {
        if (t.file_index != my_index) continue;
        if (shard.data_offset + t.offset > file.size ||
            t.nbytes > file.size - shard.data_offset - t.offset) {
            throw std::runtime_error("GGUF '" + path + "': tensor '" + t.name + "' (offset " +
                                     std::to_string(t.offset) + ", " + std::to_string(t.nbytes) +
                                     " bytes) lies beyond the end of the file (" + std::to_string(file.size) +
                                     " bytes): truncated or corrupt file");
        }
    }

    // ownership moves to the Shard; the local MappedFile is neutralized
    shard.map = file.data;
    shard.map_size = file.size;
    file.data = nullptr;
    shard_paths_.push_back(path);
}

GgufFile GgufFile::open(const std::string& path) {
    GgufFile f;
    f.load_shard(path, true, 0);

    if (f.split_count_ > 1) {
        // derive shard names from the "-0000K-of-0000N.gguf" pattern
        std::smatch m;
        if (!std::regex_match(path, m, split_name_regex())) {
            throw std::runtime_error("GGUF '" + path + "': split.count is " +
                                     std::to_string(f.split_count_) +
                                     " but the file name does not follow the split naming scheme "
                                     "<name>-00001-of-0000N.gguf, so the other shards cannot be found");
        }
        const std::string prefix = m[1].str();
        const uint32_t n = f.split_count_;
        const uint64_t file_idx = uint64_t(std::stoull(m[2].str())); // 1-based
        const uint64_t n_from_name = uint64_t(std::stoull(m[3].str()));
        if (file_idx != 1) {
            throw std::runtime_error("GGUF '" + path + "': a split model must be loaded from its first shard");
        }
        if (n_from_name != n) {
            throw std::runtime_error("GGUF '" + path + "': file name declares " + std::to_string(n_from_name) +
                                     " shards but split.count is " + std::to_string(n));
        }
        for (uint32_t k = 1; k < n; ++k) {
            char idx[16];
            std::snprintf(idx, sizeof(idx), "%05u", k + 1);
            char cnt[16];
            std::snprintf(cnt, sizeof(cnt), "%05u", n);
            const std::string shard_path = prefix + "-" + idx + "-of-" + cnt + ".gguf";
            f.load_shard(shard_path, false, k);
        }
    }

    if (f.declared_total_tensors_ != 0 &&
        f.declared_total_tensors_ != uint32_t(f.tensors_.size())) {
        throw std::runtime_error("GGUF '" + path + "': split.tensors.count declares " +
                                 std::to_string(f.declared_total_tensors_) + " tensors but the shards hold " +
                                 std::to_string(f.tensors_.size()));
    }
    f.split_known_fused();
    return f;
}

// ---------------------------------------------------------------------------
// Fused-tensor row splits
// ---------------------------------------------------------------------------

void GgufFile::split_rows(const std::string& fused, const std::string& name_a, uint64_t rows_a,
                          const std::string& name_b) {
    const auto it = tensor_index_.find(fused);
    if (it == tensor_index_.end()) {
        throw std::runtime_error("GGUF split_rows: no tensor '" + fused + "'");
    }
    if (tensor_index_.count(name_a) || tensor_index_.count(name_b)) {
        throw std::runtime_error("GGUF split_rows: '" + fused + "' target '" +
                                 (tensor_index_.count(name_a) ? name_a : name_b) + "' already exists");
    }
    const GgufTensorInfo src = tensors_[it->second];
    if (src.n_dims != 2 || src.ne[2] != 1 || src.ne[3] != 1) {
        throw std::runtime_error("GGUF split_rows: '" + fused + "' is not a 2-D tensor");
    }
    if (rows_a == 0 || rows_a >= src.ne[1]) {
        throw std::runtime_error("GGUF split_rows: '" + fused + "' has " + std::to_string(src.ne[1]) +
                                 " rows, cannot split at row " + std::to_string(rows_a));
    }
    const auto& ti = ggml_type_info(ggml_type_from_id(src.ggml_type_id));
    // ne[0] is block-divisible (ggml_nbytes checked it at parse time), so every row is a
    // whole number of blocks and a row boundary is a byte boundary for every ggml type.
    const uint64_t row_bytes = src.ne[0] / ti.block_size * ti.type_size;

    // side scale first (validated before any mutation of the tensor list)
    const std::string suf = ".weight";
    const bool has_suf = fused.size() > suf.size() &&
                         fused.compare(fused.size() - suf.size(), suf.size(), suf) == 0;
    auto stem = [&](const std::string& n) {
        const bool w = n.size() > suf.size() && n.compare(n.size() - suf.size(), suf.size(), suf) == 0;
        return w ? n.substr(0, n.size() - suf.size()) : n;
    };
    const std::string fused_scale = (has_suf ? stem(fused) : fused) + ".scale";
    const GgufTensorInfo* sc = find_tensor(fused_scale);
    GgufTensorInfo sc_a, sc_b;
    if (sc != nullptr) {
        if (sc->ggml_type_id != uint32_t(GgmlType::F32) || sc->n_dims != 1) {
            throw std::runtime_error("GGUF split_rows: side tensor '" + fused_scale +
                                     "' is not a 1-D F32 scale");
        }
        sc_a = *sc;
        sc_b = *sc;
        sc_a.name = stem(name_a) + ".scale";
        sc_b.name = stem(name_b) + ".scale";
        if (tensor_index_.count(sc_a.name) || tensor_index_.count(sc_b.name)) {
            throw std::runtime_error("GGUF split_rows: side tensor for '" + name_a + "' or '" +
                                     name_b + "' already exists");
        }
        if (sc->ne[0] == 1) {
            // per-tensor scalar: both halves share it (two views of the same 4 bytes)
        } else if (sc->ne[0] == src.ne[1]) {
            sc_a.ne[0] = rows_a;
            sc_a.nbytes = rows_a * 4u;
            sc_b.ne[0] = src.ne[1] - rows_a;
            sc_b.nbytes = sc_b.ne[0] * 4u;
            sc_b.offset = sc->offset + rows_a * 4u;
        } else {
            throw std::runtime_error("GGUF split_rows: side tensor '" + fused_scale + "' has " +
                                     std::to_string(sc->ne[0]) + " entries; only a scalar or one per row (" +
                                     std::to_string(src.ne[1]) + ") can be split");
        }
    }

    GgufTensorInfo a = src;
    GgufTensorInfo b = src;
    a.name = name_a;
    a.ne[1] = rows_a;
    a.nbytes = row_bytes * rows_a;
    b.name = name_b;
    b.ne[1] = src.ne[1] - rows_a;
    b.offset = src.offset + row_bytes * rows_a;
    b.nbytes = row_bytes * b.ne[1];

    // positions are captured before any insert (inserting shifts later elements and
    // invalidates `sc`)
    const size_t pos = it->second;
    const bool has_sc = sc != nullptr;
    size_t spos = has_sc ? tensor_index_.at(fused_scale) : 0;
    tensors_[pos] = std::move(a);
    tensors_.insert(tensors_.begin() + std::ptrdiff_t(pos) + 1, std::move(b));
    if (has_sc) {
        if (spos > pos) ++spos;
        tensors_[spos] = std::move(sc_a);
        tensors_.insert(tensors_.begin() + std::ptrdiff_t(spos) + 1, std::move(sc_b));
    }
    tensor_index_.clear();
    for (size_t i = 0; i < tensors_.size(); ++i) tensor_index_.emplace(tensors_[i].name, i);
    fused_splits_.push_back(fused);
}

void GgufFile::split_known_fused() {
    struct Rule {
        const char* fused;
        const char* a;
        const char* b;
    };
    static const Rule rules[] = {
        {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight"},
        {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"},
        {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"},
        {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"},
    };

    bool arch_found = false;
    const std::string arch = get_string("general.architecture", &arch_found);
    bool hc_found = false;
    const uint64_t hc_meta = arch_found ? get_u64(arch + ".hyper_connection.count", &hc_found) : 0;

    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& t : tensors_) names.push_back(t.name);

    for (const std::string& name : names) {
        if (name.compare(0, 4, "blk.") != 0) continue;
        const size_t dot = name.find('.', 4);
        if (dot == std::string::npos || dot == 4) continue;
        const std::string blk = name.substr(0, dot + 1); // "blk.N."
        const std::string rest = name.substr(dot + 1);
        const Rule* rule = nullptr;
        for (const Rule& r : rules) {
            if (rest == r.fused) rule = &r;
        }
        if (rule == nullptr) continue;
        const std::string na = blk + rule->a;
        const std::string nb = blk + rule->b;
        if (find_tensor(na) != nullptr || find_tensor(nb) != nullptr) continue; // unfused wins
        const GgufTensorInfo* f = find_tensor(name);
        if (f == nullptr || f->n_dims != 2) {
            throw std::runtime_error("GGUF: fused tensor '" + name + "' is not 2-D");
        }
        const uint64_t rows = f->ne[1];
        uint64_t rows_a = 0;
        auto fail = [&](const std::string& why) {
            throw std::runtime_error("GGUF: cannot split fused tensor '" + name + "' [" +
                                     std::to_string(f->ne[0]) + ", " + std::to_string(rows) + "]: " + why);
        };
        if (rest == rules[0].fused || rest == rules[1].fused) {
            // [hc_*_down | hc_*_inject]: inject has hc rows (llama.cpp: n_lo = ne[1] - hc)
            const bool attn = rest == rules[0].fused;
            uint64_t lo = 0;
            if (hc_found && hc_meta > 0 && hc_meta < rows) {
                lo = rows - hc_meta;
            } else {
                const GgufTensorInfo* up = find_tensor(blk + (attn ? "hc_attn_up.weight" : "hc_ffn_up.weight"));
                if (up == nullptr) up = find_tensor("output_hc_up.weight");
                if (up != nullptr) lo = up->ne[0]; // hc_*_up is [hc_low_rank, hc_dim]
            }
            if (lo == 0 || lo >= rows) fail("no hyper_connection.count metadata or hc_*_up sibling");
            rows_a = lo;
        } else if (rest == rules[2].fused) {
            // [attn_qkv | attn_gate]: gate has value_dim rows = ssm_out ne[0]
            uint64_t vd = 0;
            if (const GgufTensorInfo* so = find_tensor(blk + "ssm_out.weight")) vd = so->ne[0];
            if (vd == 0 && arch_found) {
                bool found = false;
                const uint64_t inner = get_u64(arch + ".ssm.inner_size", &found);
                if (found) vd = inner;
            }
            if (vd == 0 || vd >= rows) fail("no ssm_out sibling or ssm.inner_size metadata");
            rows_a = rows - vd;
        } else {
            // [ssm_beta | ssm_alpha]: one row per value head each
            if (rows % 2 != 0) fail("odd row count");
            rows_a = rows / 2;
        }
        split_rows(name, na, rows_a, nb);
    }
}

// ---------------------------------------------------------------------------
// KV access
// ---------------------------------------------------------------------------

const GgufValue* GgufFile::find(const std::string& key) const {
    const auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kv_[it->second].value;
}

namespace {
[[noreturn]] void missing_key(const std::string& key) {
    throw std::runtime_error("GGUF is missing required key '" + key + "'");
}
} // namespace

uint64_t GgufFile::get_u64(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return 0; }
        missing_key(key);
    }
    if (found) *found = true;
    return v->as_u64(key.c_str());
}

int64_t GgufFile::get_i64(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return 0; }
        missing_key(key);
    }
    if (found) *found = true;
    return v->as_i64(key.c_str());
}

double GgufFile::get_f64(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return 0; }
        missing_key(key);
    }
    if (found) *found = true;
    return v->as_f64(key.c_str());
}

bool GgufFile::get_bool(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return false; }
        missing_key(key);
    }
    if (found) *found = true;
    return v->as_bool(key.c_str());
}

std::string GgufFile::get_string(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return {}; }
        missing_key(key);
    }
    if (found) *found = true;
    return v->as_string(key.c_str());
}

const std::vector<GgufValue>* GgufFile::get_array(const std::string& key, bool* found) const {
    const GgufValue* v = find(key);
    if (!v) {
        if (found) { *found = false; return nullptr; }
        missing_key(key);
    }
    if (found) *found = true;
    return &v->as_array(key.c_str());
}

// ---------------------------------------------------------------------------
// Tensor access
// ---------------------------------------------------------------------------

const GgufTensorInfo* GgufFile::find_tensor(const std::string& name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

TensorView GgufFile::tensor_view(const GgufTensorInfo& info) const {
    if (info.file_index >= shards_.size()) {
        throw std::runtime_error("tensor '" + info.name + "': shard index out of range");
    }
    const Shard& sh = shards_[info.file_index];
    if (sh.data_offset + info.offset > sh.map_size ||
        info.nbytes > sh.map_size - sh.data_offset - info.offset) {
        throw std::runtime_error("tensor '" + info.name + "' (offset " + std::to_string(info.offset) +
                                 ", " + std::to_string(info.nbytes) + " bytes) exceeds shard file '" +
                                 sh.path + "' (" + std::to_string(sh.map_size) +
                                 " bytes): truncated or corrupt file");
    }
    TensorView v;
    v.ggml_type_id = info.ggml_type_id;
    std::memcpy(v.ne, info.ne, sizeof(v.ne));
    v.data = sh.map + sh.data_offset + info.offset;
    v.nbytes = info.nbytes;
    v.file_index = info.file_index;
    v.file_offset = sh.data_offset + info.offset;
    // Points into shards_[info.file_index].path: stable for the GgufFile's
    // lifetime (load_shard is the only writer of shards_, and it only runs
    // from open(); a move steals the vector buffer, so element addresses and
    // the strings' heap buffers survive it).
    v.shard_path = sh.path.c_str();
    return v;
}

uint64_t GgufFile::shard_data_offset(uint32_t idx) const {
    if (idx >= shards_.size()) {
        throw std::runtime_error("shard index " + std::to_string(idx) +
                                 " out of range (" + std::to_string(shards_.size()) + " shards)");
    }
    return shards_[idx].data_offset;
}

uint64_t GgufFile::tensor_bytes_total() const {
    uint64_t total = 0;
    for (const auto& t : tensors_) total += t.nbytes;
    return total;
}

std::vector<uint8_t> GgufFile::read_tensor_prefix(const std::string& name, uint64_t n) const {
    const GgufTensorInfo* t = find_tensor(name);
    if (!t) throw std::runtime_error("no tensor named '" + name + "'");
    const TensorView v = tensor_view(*t);
    const uint64_t take = std::min<uint64_t>(n, v.nbytes);
    return std::vector<uint8_t>(v.data, v.data + take);
}

} // namespace ember
