// ember — FITQ v1.0 container reader, §11.1 refusals, ModelSpec bridge, name bridge.
// See include/ember/fitq.h.
#include "ember/fitq.h"

#include "sha256.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ember {

const char* weight_codec_name(WeightCodec c) {
    switch (c) {
        case WeightCodec::FitqT2: return "fitq.t2";
        case WeightCodec::FitqT2p5: return "fitq.t2p5";
        case WeightCodec::FitqT3: return "fitq.t3";
        case WeightCodec::FitqT3p5: return "fitq.t3p5";
        case WeightCodec::FitqT4: return "fitq.t4";
        case WeightCodec::FitqT5: return "fitq.t5";
        case WeightCodec::FitqT6: return "fitq.t6";
        case WeightCodec::FitqPlain8: return "fitq.plain8";
        case WeightCodec::FitqInt8Row: return "fitq.int8row";
        case WeightCodec::FitqPackedRow: return "fitq.packedrow";
        case WeightCodec::FitqSigns: return "fitq.signs";
        case WeightCodec::Unknown: return "unknown";
        default: break;
    }
    if (is_ggml_codec(c)) return ggml_type_name(static_cast<GgmlType>(uint8_t(c)));
    return "unknown";
}

} // namespace ember

namespace ember::fitq {

namespace {

namespace fs = std::filesystem;
using mjson::Type;
using mjson::Value;

bool is_pow2(uint64_t v) { return v && !(v & (v - 1)); }
uint64_t align64(uint64_t v) { return (v + 63u) & ~uint64_t(63); }

bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

struct DtypeInfo {
    const char* name;
    uint32_t    size;
};
constexpr DtypeInfo kDtypes[] = {
    {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"U16", 2}, {"I16", 2}, {"U32", 4}, {"I32", 4},
    {"U64", 8},  {"I64", 8}, {"F16", 2}, {"BF16", 2}, {"F32", 4}, {"F64", 8},
    {"F8_E4M3", 1}, {"F8_E5M2", 1},
};

float bf16_to_f32(uint16_t b) { return bits_to_f32(uint32_t(b) << 16); }

float e4m3_to_f32(uint8_t v) {
    const uint32_t s = v >> 7, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    float f;
    if (e == 0) f = std::ldexp(float(m), -9);
    else f = std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -f : f;
}
float e5m2_to_f32(uint8_t v) { return f16_to_f32(uint16_t(uint16_t(v) << 8)); }

template <class T>
T load_le(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

} // namespace

uint32_t exact_item_size(const std::string& dtype) {
    for (const auto& d : kDtypes) {
        if (dtype == d.name) return d.size;
    }
    return 0;
}

float exact_to_f32(const std::string& dtype, const uint8_t* data, uint64_t i) {
    if (dtype == "F32") return load_le<float>(data + 4 * i);
    if (dtype == "F16") return f16_to_f32(load_le<uint16_t>(data + 2 * i));
    if (dtype == "BF16") return bf16_to_f32(load_le<uint16_t>(data + 2 * i));
    if (dtype == "F64") return float(load_le<double>(data + 8 * i));
    if (dtype == "F8_E4M3") return e4m3_to_f32(data[i]);
    if (dtype == "F8_E5M2") return e5m2_to_f32(data[i]);
    if (dtype == "BOOL" || dtype == "U8") return float(data[i]);
    if (dtype == "I8") return float(int8_t(data[i]));
    if (dtype == "U16") return float(load_le<uint16_t>(data + 2 * i));
    if (dtype == "I16") return float(load_le<int16_t>(data + 2 * i));
    if (dtype == "U32") return float(load_le<uint32_t>(data + 4 * i));
    if (dtype == "I32") return float(load_le<int32_t>(data + 4 * i));
    if (dtype == "U64") return float(load_le<uint64_t>(data + 8 * i));
    if (dtype == "I64") return float(load_le<int64_t>(data + 8 * i));
    throw std::runtime_error("fitq: unknown exact dtype '" + dtype + "'");
}

std::vector<int64_t> exact_i64(const std::string& dtype, const uint8_t* data, uint64_t n) {
    std::vector<int64_t> out(n);
    for (uint64_t i = 0; i < n; ++i) {
        if (dtype == "I64") out[i] = load_le<int64_t>(data + 8 * i);
        else if (dtype == "U64") out[i] = int64_t(load_le<uint64_t>(data + 8 * i));
        else if (dtype == "I32") out[i] = load_le<int32_t>(data + 4 * i);
        else if (dtype == "U32") out[i] = load_le<uint32_t>(data + 4 * i);
        else throw std::runtime_error("fitq: table constant has dtype '" + dtype + "', expected I64");
    }
    return out;
}

std::vector<float> rotated_basis(const MatrixView& m) {
    std::vector<float> w(uint64_t(m.N) * m.K);
    if (m.code == kPlain8) {
        const uint8_t* u = static_cast<const uint8_t*>(m.data);
        for (uint32_t r = 0; r < m.N; ++r) {
            const float s = f16_to_f32(m.s_row[r]);
            for (uint32_t c = 0; c < m.K; ++c) {
                w[uint64_t(r) * m.K + c] = s * float(int32_t(u[uint64_t(r) * m.K + c]) - 128);
            }
        }
        return w;
    }
    const uint32_t nt = m.K / 16, W = kCodes[m.code].W;
    const uint32_t* st = static_cast<const uint32_t*>(m.data);
    uint8_t q[256];
    for (uint32_t ti = 0; ti < m.N / 16; ++ti) {
        for (uint32_t tj = 0; tj < nt; ++tj) {
            decode_ring(m.code, st + (uint64_t(ti) * nt + tj) * W, 256, q);
            for (uint32_t p = 0; p < 256; ++p) {
                const uint32_t r = 16 * ti + p / 16, c = 16 * tj + p % 16;
                w[uint64_t(r) * m.K + c] = packed_weight(m.code, q[p], m.unit, m.s_row[r]);
            }
        }
    }
    return w;
}

std::vector<float> original_basis(const MatrixView& m) {
    return original_basis_from_rotated(rotated_basis(m), m.N, m.K, m.in_signs, m.rot_in, m.out_signs, m.rot_out);
}

std::vector<float> original_basis_from_rotated(const std::vector<float>& wt, uint32_t N, uint32_t K,
                                               const uint32_t* in_signs, uint32_t rot_in,
                                               const uint32_t* out_signs, uint32_t rot_out) {
    MatrixView m;
    m.N = N;
    m.K = K;
    m.in_signs = in_signs;
    m.rot_in = rot_in;
    m.out_signs = out_signs;
    m.rot_out = rot_out;
    std::vector<double> w(wt.begin(), wt.end());
    auto had64 = [](double* v, uint32_t n, uint32_t stride, uint32_t b) {
        // fp64 Walsh-Hadamard (any summation order is exact enough for the 2^-22 rule)
        for (uint32_t s = 1; s < b; s <<= 1) {
            for (uint32_t base = 0; base < n; base += 2 * s) {
                for (uint32_t i = base; i < base + s; ++i) {
                    const double a = v[uint64_t(i) * stride], c = v[uint64_t(i + s) * stride];
                    v[uint64_t(i) * stride] = a + c;
                    v[uint64_t(i + s) * stride] = a - c;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(double(b));
        for (uint32_t i = 0; i < n; ++i) v[uint64_t(i) * stride] *= inv;
    };
    // columns: had_out over rows, then sigma_out
    if (m.rot_out > 1) {
        for (uint32_t c = 0; c < m.K; ++c) {
            had64(w.data() + c, m.N, m.K, m.rot_out);
            for (uint32_t r = 0; r < m.N; ++r) {
                if (sign_bit(m.out_signs, r)) w[uint64_t(r) * m.K + c] = -w[uint64_t(r) * m.K + c];
            }
        }
    }
    // rows: W~ had_in diag(sigma_in)  (had is symmetric)
    if (m.rot_in > 1) {
        for (uint32_t r = 0; r < m.N; ++r) {
            double* row = w.data() + uint64_t(r) * m.K;
            had64(row, m.K, 1, m.rot_in);
            for (uint32_t c = 0; c < m.K; ++c) {
                if (sign_bit(m.in_signs, c)) row[c] = -row[c];
            }
        }
    }
    return std::vector<float>(w.begin(), w.end());
}

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Packed: return "packed";
        case Kind::Plain8: return "plain8";
        case Kind::Int8Row: return "int8row";
        case Kind::PackedRow: return "packedrow";
        case Kind::Exact: return "exact";
        case Kind::Signs: return "signs";
        case Kind::Unknown: return "unknown";
    }
    return "?";
}

const Part* Record::part(const std::string& pname) const {
    for (const auto& p : parts) {
        if (p.name == pname) return &p;
    }
    return nullptr;
}

// ===========================================================================
// FitqFile
// ===========================================================================

FitqFile::~FitqFile() {
    if (map_) ::munmap(map_, size_);
    if (fd_ >= 0) ::close(fd_);
}

void FitqFile::refuse(const std::string& field, const std::string& why) const {
    throw std::runtime_error("fitq: " + path_ + ": " + field + ": " + why);
}

std::unique_ptr<FitqFile> FitqFile::open(const std::string& path_in, const OpenOptions& opt_in) {
    OpenOptions opt = opt_in;
    if (const char* env = std::getenv("EMBER_FITQ_VERIFY")) {
        if (env[0] != '\0' && std::strcmp(env, "0") != 0) {
            opt.verify_gaps = true;
            opt.verify_values = true;
            opt.verify_payload_sha256 = true;
        }
    }
    std::unique_ptr<FitqFile> f(new FitqFile());
    std::error_code ec;
    fs::path p(path_in);
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> found;
        for (const auto& de : fs::directory_iterator(p, ec)) {
            if (de.path().extension() == ".fitq") found.push_back(de.path());
        }
        if (found.size() != 1) {
            throw std::runtime_error("fitq: " + path_in + ": folder holds " + std::to_string(found.size()) +
                                     " *.fitq files; exactly one is required (FITQ §2)");
        }
        p = found[0];
    }
    f->path_ = fs::absolute(p, ec).string();
    f->dir_ = fs::absolute(p, ec).parent_path().string();

    f->fd_ = ::open(f->path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (f->fd_ < 0) f->refuse("file", std::string("cannot open: ") + std::strerror(errno));
    struct stat st {};
    if (::fstat(f->fd_, &st) != 0) f->refuse("file", "fstat failed");
    f->size_ = uint64_t(st.st_size);
    if (f->size_ < 16) f->refuse("container", "file shorter than the 16-byte prefix");
    void* m = ::mmap(nullptr, f->size_, PROT_READ, MAP_PRIVATE, f->fd_, 0);
    if (m == MAP_FAILED) f->refuse("file", std::string("mmap failed: ") + std::strerror(errno));
    f->map_ = static_cast<uint8_t*>(m);
    f->parse_and_check(opt);
    return f;
}

const Record* FitqFile::find(const std::string& name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &records_[it->second];
}

const Record& FitqFile::require(const std::string& name) const {
    const Record* r = find(name);
    if (!r) refuse("tensors." + name, "record is missing");
    if (r->kind == Kind::Unknown) refuse("tensors." + name, "unknown record needed: " + r->unknown_reason);
    return *r;
}

std::vector<std::pair<std::string, std::string>> FitqFile::skipped() const {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& r : records_) {
        if (r.kind == Kind::Unknown) out.emplace_back(r.name, r.unknown_reason);
    }
    return out;
}

const uint8_t* FitqFile::part_data(const Record& r, const std::string& part, uint64_t* nbytes) const {
    const Part* p = r.part(part);
    if (!p) return nullptr;
    if (nbytes) *nbytes = p->nbytes;
    return map_ + payload_offset() + p->offset;
}

uint64_t FitqFile::part_file_offset(const Record& r, const std::string& part) const {
    const Part* p = r.part(part);
    return p ? payload_offset() + p->offset : 0;
}

MatrixView FitqFile::matrix(const std::string& name) const {
    const Record& r = require(name);
    if (r.kind != Kind::Packed && r.kind != Kind::Plain8) {
        refuse("tensors." + name, std::string("is ") + kind_name(r.kind) + ", not a packed/plain8 matrix");
    }
    MatrixView m;
    m.code = r.kind == Kind::Plain8 ? int(kPlain8) : r.code;
    m.data = part_data(r, r.kind == Kind::Plain8 ? "u8" : "streams");
    m.s_row = reinterpret_cast<const uint16_t*>(part_data(r, "s_row"));
    m.out_signs = reinterpret_cast<const uint32_t*>(part_data(r, "out_signs"));
    m.unit = r.kind == Kind::Plain8 ? 1.0f : r.unit;
    m.N = uint32_t(r.shape[0]);
    m.K = uint32_t(r.shape[1]);
    m.rot_in = r.rot_in;
    m.rot_out = r.rot_out;
    if (!r.sign_in.empty()) {
        const Record& s = require(r.sign_in);
        m.in_signs = reinterpret_cast<const uint32_t*>(part_data(s, "bits"));
    }
    return m;
}

namespace {

struct KindSpec {
    Kind kind;
    const char* name;
    std::vector<std::string> keys;     // kind keys (beyond the common ones)
    std::vector<std::string> parts;    // allowed part names
};

const std::vector<KindSpec>& kind_specs() {
    static const std::vector<KindSpec> k = {
        {Kind::Packed, "packed",
         {"code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"},
         {"out_signs", "s_row", "streams"}},
        {Kind::Plain8, "plain8", {"rot_in", "rot_out", "sign_in"}, {"out_signs", "s_row", "u8"}},
        {Kind::Int8Row, "int8row", {}, {"scale", "u8"}},
        {Kind::PackedRow, "packedrow", {"code", "effort", "unit", "centre", "L", "kS", "V"},
         {"scale", "streams"}},
        {Kind::Exact, "exact", {"dtype"}, {"data"}},
        {Kind::Signs, "signs", {"n", "block"}, {"bits"}},
    };
    return k;
}

const char* const kCommonKeys[] = {"kind", "layer", "parts", "role", "shape"};

} // namespace

void FitqFile::parse_and_check(const OpenOptions& opt) {
    // ---- §3.1 prefix --------------------------------------------------------------------
    if (std::memcmp(map_, "FITQ", 4) != 0) refuse("magic", "not \"FITQ\"");
    const uint32_t version = load_le<uint32_t>(map_ + 4);
    if (version != 1) refuse("container version", std::to_string(version) + " (only 1 is defined)");
    const uint64_t H = load_le<uint64_t>(map_ + 8);
    if (H < 2) refuse("header length", "H = " + std::to_string(H) + " < 2");
    if (H > size_ - 16) refuse("header length", "H = " + std::to_string(H) + " runs past the end of the file");
    if ((16 + H) % 64 != 0) refuse("header length", "16 + H is not a multiple of 64");
    header_len_ = H;

    // ---- §3.2 minimal padding ---------------------------------------------------------------
    const char* hp = reinterpret_cast<const char*>(map_ + 16);
    uint64_t len = H;
    while (len > 0 && hp[len - 1] == ' ') --len;
    if (len == 0 || hp[len - 1] != '}') refuse("header", "JSON text does not end with '}'");
    if (align64(16 + len) - 16 != H) {
        refuse("header", "padding is not minimal (" + std::to_string(H - len) + " trailing spaces)");
    }
    text_.assign(hp, size_t(len));

    // ---- JSON (duplicate keys refused by the parser) ------------------------------------------
    try {
        root_ = std::make_unique<Value>(mjson::parse(text_));
    } catch (const std::exception& e) {
        refuse("header", e.what());
    }
    const Value& root = *root_;
    if (!root.is_object()) refuse("header", "not a JSON object");
    {
        std::set<std::string> want = {"format", "meta", "tensors", "version"};
        for (const auto& m : root.obj) {
            if (!want.count(m.key)) refuse("header", "top-level key \"" + m.key + "\" is not allowed");
        }
        for (const auto& k : want) {
            if (!root.find(k)) refuse(k, "missing top-level key");
        }
    }
    const Value* fmt = root.find("format");
    if (!fmt->is_string() || fmt->s != "FITQ") refuse("format", "must be the string \"FITQ\"");
    const Value* ver = root.find("version");
    if (!ver->is_int() || !ver->int_fits || ver->i != 1) refuse("version", "must be the integer 1");
    const Value* tensors = root.find("tensors");
    if (!tensors->is_object()) refuse("tensors", "not an object");
    if (tensors->obj.empty()) refuse("tensors", "empty");
    meta_ = root.find("meta");
    if (!meta_->is_object()) refuse("meta", "not an object");
    const Value& meta = *meta_;

    // ---- §4.2.1 integrity keys ----------------------------------------------------------------
    if (meta.find("sizes")) refuse("meta.sizes", "not allowed in a 1.0 header");
    if (meta.find("stats")) refuse("meta.stats", "not allowed in a 1.0 header");
    const Value* tsha = meta.find("tensor_sha256");
    const Value* wsha = meta.find("weights_sha256");
    const Value* sig = meta.find("signature");
    if (!tsha) refuse("meta.tensor_sha256", "missing integrity key");
    if (!wsha) refuse("meta.weights_sha256", "missing integrity key");
    if (!sig) refuse("meta.signature", "missing integrity key");
    if (!tsha->is_object()) refuse("meta.tensor_sha256", "not an object");
    if (!wsha->is_string() || !is_hex64(wsha->s)) refuse("meta.weights_sha256", "not 64 lowercase hex digits");
    if (!sig->is_string() || !is_hex64(sig->s)) refuse("meta.signature", "not 64 lowercase hex digits");
    weights_sha256_ = wsha->s;
    signature_ = sig->s;

    // ---- §4.2.3 names -------------------------------------------------------------------------
    {
        const Value* names = meta.find("names");
        if (!names) refuse("meta.names", "missing (required in FITQ)");
        if (!names->is_object() || names->obj.size() != 4) {
            refuse("meta.names", "must be an object of exactly the keys embedding, experts, head, layers");
        }
        const char* keys[4] = {"layers", "experts", "embedding", "head"};
        for (int k = 0; k < 4; ++k) {
            const Value* v = names->find(keys[k]);
            if (!v || !v->is_string() || v->s.empty()) {
                refuse(std::string("meta.names.") + keys[k], "missing or not a non-empty string");
            }
            names_[k] = v->s;
        }
    }

    // ---- signature: the 13 bytes "signature":" occur exactly once ------------------------------
    {
        static const std::string kTag = "\"signature\":\"";
        size_t pos = text_.find(kTag), count = 0, at = std::string::npos;
        while (pos != std::string::npos) {
            ++count;
            at = pos;
            pos = text_.find(kTag, pos + 1);
        }
        if (count != 1) refuse("meta.signature", "the key occurs " + std::to_string(count) + " times in the header text");
        const size_t vpos = at + kTag.size();
        if (vpos + 65 > text_.size() || text_[vpos + 64] != '"' || text_.compare(vpos, 64, signature_) != 0) {
            refuse("meta.signature", "byte search does not find the meta.signature value");
        }
        std::string zeroed = text_;
        std::fill(zeroed.begin() + long(vpos), zeroed.begin() + long(vpos + 64), '0');
        if (Sha256::hex(zeroed) != signature_) refuse("meta.signature", "does not match the header");
    }

    // ---- weights_sha256 over the stored bytes -----------------------------------------------------
    {
        Sha256 h;
        h.update(std::string("{\"tensor_sha256\":"));
        h.update(text_.data() + tsha->begin, tsha->end - tsha->begin);
        h.update(std::string(",\"tensors\":"));
        h.update(text_.data() + tensors->begin, tensors->end - tensors->begin);
        h.update(std::string("}"));
        if (h.final_hex() != weights_sha256_) refuse("meta.weights_sha256", "does not match tensor_sha256 + tensors");
    }

    // ---- tensor_sha256: exactly the names of tensors ----------------------------------------------
    if (tsha->obj.size() != tensors->obj.size()) {
        refuse("meta.tensor_sha256", "has " + std::to_string(tsha->obj.size()) + " names, tensors has " +
                                         std::to_string(tensors->obj.size()));
    }
    for (const auto& m : tsha->obj) {
        if (!m.value.is_string() || !is_hex64(m.value.s)) refuse("meta.tensor_sha256." + m.key, "not 64 lowercase hex digits");
        if (!tensors->find(m.key)) refuse("meta.tensor_sha256." + m.key, "names no tensor record");
    }

    // ---- partial ------------------------------------------------------------------------------------
    if (const Value* partial = meta.find("partial")) {
        if (!partial->is_null() && !opt.allow_partial) {
            refuse("meta.partial", "a partial (test) file is not a model; open with allow_partial");
        }
    }

    // ---- source_files ---------------------------------------------------------------------------------
    if (const Value* sf = meta.find("source_files")) {
        if (!sf->is_object()) refuse("meta.source_files", "not an object");
        for (const auto& m : sf->obj) {
            const std::string& fname = m.key;
            bool ok = !fname.empty() && fname != "." && fname != "..";
            for (char c : fname) {
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '_' || c == '.' || c == '-')) {
                    ok = false;
                }
            }
            if (fname.size() >= 5 && fname.compare(fname.size() - 5, 5, ".fitq") == 0) ok = false;
            if (!ok) refuse("meta.source_files." + fname, "not a plain non-.fitq file name");
            if (!m.value.is_object() || m.value.obj.size() != 2) {
                refuse("meta.source_files." + fname, "must be an object of exactly bytes and sha256");
            }
            const Value* b = m.value.find("bytes");
            const Value* s = m.value.find("sha256");
            if (!b || !b->is_int() || !b->int_fits || b->i < 0) refuse("meta.source_files." + fname + ".bytes", "not a non-negative integer");
            if (!s || !s->is_string() || !is_hex64(s->s)) refuse("meta.source_files." + fname + ".sha256", "not 64 lowercase hex digits");
            if (!opt.verify_source_files) continue;
            if (std::find(opt.used_source_files.begin(), opt.used_source_files.end(), fname) ==
                opt.used_source_files.end()) {
                continue;
            }
            const fs::path fp = fs::path(dir_) / fname;
            std::ifstream in(fp, std::ios::binary);
            if (!in) refuse("meta.source_files." + fname, "listed file is missing beside the weights file");
            Sha256 h;
            uint64_t total = 0;
            std::vector<char> buf(1 << 16);
            while (in) {
                in.read(buf.data(), std::streamsize(buf.size()));
                const std::streamsize got = in.gcount();
                if (got <= 0) break;
                h.update(buf.data(), size_t(got));
                total += uint64_t(got);
            }
            if (total != uint64_t(b->i)) refuse("meta.source_files." + fname, "size differs from the listed bytes");
            if (h.final_hex() != s->s) refuse("meta.source_files." + fname, "sha256 differs");
        }
    }

    // ---- records ------------------------------------------------------------------------------------------
    records_.reserve(tensors->obj.size());
    struct PartRef {
        const std::string* tname;
        const std::string* pname;
        uint64_t off, n;
    };
    for (const auto& mem : tensors->obj) {
        const std::string& name = mem.key;
        const Value& rv = mem.value;
        const std::string F = "tensors." + name;
        if (!rv.is_object()) refuse(F, "record is not an object");
        Record r;
        r.name = name;
        // common keys
        const Value* kind = rv.find("kind");
        const Value* layer = rv.find("layer");
        const Value* role = rv.find("role");
        const Value* shape = rv.find("shape");
        const Value* parts = rv.find("parts");
        if (!kind || !kind->is_string()) refuse(F + ".kind", "missing or not a string");
        if (!layer || !layer->is_int() || !layer->int_fits) refuse(F + ".layer", "missing or not an integer");
        if (!role || !role->is_string()) refuse(F + ".role", "missing or not a string");
        if (!shape || !shape->is_array()) refuse(F + ".shape", "missing or not an array");
        if (!parts || !parts->is_object()) refuse(F + ".parts", "missing or not an object");
        r.kind_str = kind->s;
        r.layer = layer->i;
        r.role = role->s;
        for (const auto& d : shape->arr) {
            if (!d.is_int() || !d.int_fits || d.i < 0) refuse(F + ".shape", "entries must be integers >= 0");
            r.shape.push_back(uint64_t(d.i));
        }
        for (const auto& pm : parts->obj) {
            const Value& pv = pm.value;
            if (!pv.is_array() || pv.arr.size() != 2 || !pv.arr[0].is_int() || !pv.arr[1].is_int() ||
                !pv.arr[0].int_fits || !pv.arr[1].int_fits || pv.arr[0].i < 0 || pv.arr[1].i < 0) {
                refuse(F + ".parts." + pm.key, "must be [integer offset, integer nbytes]");
            }
            r.parts.push_back({pm.key, uint64_t(pv.arr[0].i), uint64_t(pv.arr[1].i)});
        }
        std::sort(r.parts.begin(), r.parts.end(), [](const Part& a, const Part& b) { return a.name < b.name; });

        // kind
        const KindSpec* ks = nullptr;
        for (const auto& k : kind_specs()) {
            if (r.kind_str == k.name) ks = &k;
        }
        auto mark_unknown = [&](const std::string& why) {
            if (r.unknown_reason.empty()) r.unknown_reason = why;
        };
        if (!ks) {
            mark_unknown("unknown kind \"" + r.kind_str + "\"");
        } else {
            for (const auto& m : rv.obj) {
                const bool common = std::find(std::begin(kCommonKeys), std::end(kCommonKeys), m.key) != std::end(kCommonKeys);
                const bool kk = std::find(ks->keys.begin(), ks->keys.end(), m.key) != ks->keys.end();
                if (!common && !kk) mark_unknown("key \"" + m.key + "\" is not defined for kind " + ks->name);
            }
            for (const auto& p : r.parts) {
                if (std::find(ks->parts.begin(), ks->parts.end(), p.name) == ks->parts.end()) {
                    mark_unknown("part \"" + p.name + "\" is not defined for kind " + ks->name);
                }
            }
        }
        if (ks && r.unknown_reason.empty()) {
            for (const auto& k : ks->keys) {
                if (!rv.find(k)) refuse(F + "." + k, "missing key for kind " + std::string(ks->name));
            }
            auto get_uint = [&](const char* k) -> uint64_t {
                const Value* v = rv.find(k);
                if (!v->is_int() || !v->int_fits || v->i < 0) refuse(F + "." + k, "must be an integer >= 0");
                return uint64_t(v->i);
            };
            auto get_str = [&](const char* k) -> const std::string& {
                const Value* v = rv.find(k);
                if (!v->is_string()) refuse(F + "." + k, "must be a string");
                return v->s;
            };
            if (ks->kind == Kind::Packed || ks->kind == Kind::PackedRow) {
                const std::string& code = get_str("code");
                r.effort = get_str("effort");
                const Value* unit = rv.find("unit");
                const Value* centre = rv.find("centre");
                if (!unit->is_real()) refuse(F + ".unit", "must be a real");
                if (!centre->is_real()) refuse(F + ".centre", "must be a real");
                const uint64_t L = get_uint("L"), kS = get_uint("kS"), V = get_uint("V");
                r.code = code_by_name(code.c_str());
                if (r.code < 0) {
                    mark_unknown("unknown code type \"" + code + "\"");
                } else {
                    const CodeInfo& ci = kCodes[r.code];
                    if (centre->d != double(ci.c256) / 256.0) refuse(F + ".centre", "differs from the code type's centre");
                    if (L != ci.L) refuse(F + ".L", "differs from the code type's L");
                    if (kS != ci.kS) refuse(F + ".kS", "differs from the code type's kS");
                    if (V != 4) refuse(F + ".V", "differs from the code type's V (4)");
                    const double u = unit->d;
                    if (!std::isfinite(u) || u <= 0.0 || double(float(u)) != u) {
                        refuse(F + ".unit", "must be finite, positive and exactly an fp32 value");
                    }
                    r.unit = float(u);
                }
            }
            if (ks->kind == Kind::Packed || ks->kind == Kind::Plain8) {
                const uint64_t ri = get_uint("rot_in"), ro = get_uint("rot_out");
                const Value* si = rv.find("sign_in");
                if (!si->is_null() && !si->is_string()) refuse(F + ".sign_in", "must be a string or null");
                r.sign_in = si->is_string() ? si->s : std::string();
                if (r.unknown_reason.empty()) {
                    if (r.shape.size() != 2 || r.shape[0] == 0 || r.shape[1] == 0 || r.shape[0] % 16 ||
                        r.shape[1] % 16) {
                        refuse(F + ".shape", "must be [N, K] with N, K positive multiples of 16");
                    }
                    const uint64_t N = r.shape[0], K = r.shape[1];
                    if (!is_pow2(ri) || K % ri) refuse(F + ".rot_in", "not a power of two dividing K");
                    if (!is_pow2(ro) || N % ro) refuse(F + ".rot_out", "not a power of two dividing N");
                    if (ri == 1 && si->is_string()) refuse(F + ".sign_in", "non-null with rot_in = 1");
                    if (ri > 1 && !si->is_string()) refuse(F + ".sign_in", "null with rot_in > 1");
                    if (ri > 1 && r.sign_in.empty()) refuse(F + ".sign_in", "empty name");
                    r.rot_in = uint32_t(ri);
                    r.rot_out = uint32_t(ro);
                    const uint64_t main = ks->kind == Kind::Packed
                                              ? (N / 16) * (K / 16) * kCodes[r.code].W * 4
                                              : N * K;
                    const char* mname = ks->kind == Kind::Packed ? "streams" : "u8";
                    const Part* mp = r.part(mname);
                    const Part* sp = r.part("s_row");
                    const Part* op = r.part("out_signs");
                    if (!mp || mp->nbytes != main) refuse(F + ".parts." + mname, "missing or of the wrong size");
                    if (!sp || sp->nbytes != 2 * N) refuse(F + ".parts.s_row", "missing or of the wrong size");
                    if (ro > 1 && (!op || op->nbytes != 4 * ((N + 31) / 32))) {
                        refuse(F + ".parts.out_signs", "missing or of the wrong size");
                    }
                    if (ro == 1 && op) refuse(F + ".parts.out_signs", "present with rot_out = 1");
                    r.kind = ks->kind;
                }
            } else if (ks->kind == Kind::PackedRow) {
                if (r.unknown_reason.empty()) {
                    if (r.shape.size() != 2 || r.shape[0] == 0 || r.shape[1] == 0 || r.shape[1] % 32) {
                        refuse(F + ".shape", "packedrow must be [R, d] with d a positive multiple of 32");
                    }
                    const uint64_t R = r.shape[0], d = r.shape[1];
                    const uint64_t S = packedrow_stride_words(r.code, uint32_t(d));
                    const Part* sp = r.part("scale");
                    const Part* mp = r.part("streams");
                    if (!sp || sp->nbytes != 2 * R) refuse(F + ".parts.scale", "missing or of the wrong size");
                    if (!mp || mp->nbytes != 4 * R * S) refuse(F + ".parts.streams", "missing or of the wrong size");
                    r.kind = Kind::PackedRow;
                }
            } else if (ks->kind == Kind::Int8Row) {
                if (r.shape.size() != 2 || r.shape[0] == 0 || r.shape[1] == 0) refuse(F + ".shape", "int8row must be [R, d]");
                const uint64_t R = r.shape[0], d = r.shape[1];
                const Part* sp = r.part("scale");
                const Part* up = r.part("u8");
                if (!sp || sp->nbytes != 2 * R) refuse(F + ".parts.scale", "missing or of the wrong size");
                if (!up || up->nbytes != R * d) refuse(F + ".parts.u8", "missing or of the wrong size");
                r.kind = Kind::Int8Row;
            } else if (ks->kind == Kind::Exact) {
                r.dtype = get_str("dtype");
                const uint32_t isz = exact_item_size(r.dtype);
                if (!isz) {
                    mark_unknown("unknown dtype \"" + r.dtype + "\"");
                } else {
                    uint64_t n = 1;
                    for (uint64_t d : r.shape) n *= d;
                    const Part* dp = r.part("data");
                    if (!dp || dp->nbytes != n * isz) refuse(F + ".parts.data", "missing or of the wrong size");
                    r.kind = Kind::Exact;
                }
            } else if (ks->kind == Kind::Signs) {
                r.n = get_uint("n");
                const uint64_t blk = get_uint("block");
                if (r.shape.size() != 1 || r.n < 1 || r.n != r.shape[0]) refuse(F + ".n", "must equal shape[0] >= 1");
                if (!is_pow2(blk) || r.n % blk) refuse(F + ".block", "not a power of two dividing n");
                r.block = uint32_t(blk);
                const Part* bp = r.part("bits");
                if (!bp || bp->nbytes != 4 * ((r.n + 31) / 32)) refuse(F + ".parts.bits", "missing or of the wrong size");
                r.kind = Kind::Signs;
            }
        }
        if (!r.unknown_reason.empty()) r.kind = Kind::Unknown;
        index_.emplace(name, records_.size());
        records_.push_back(std::move(r));
    }

    // ---- §3.3 part layout: code-point order of (tensor, part), 64-aligned, zero gaps, exact end --
    {
        std::vector<PartRef> all;
        for (const auto& r : records_) {
            for (const auto& p : r.parts) all.push_back({&r.name, &p.name, p.offset, p.nbytes});
        }
        std::sort(all.begin(), all.end(), [](const PartRef& a, const PartRef& b) {
            const int c = a.tname->compare(*b.tname);
            return c != 0 ? c < 0 : *a.pname < *b.pname;
        });
        const uint64_t payload = size_ - (16 + H);
        uint64_t end = 0;
        for (size_t k = 0; k < all.size(); ++k) {
            const PartRef& p = all[k];
            const std::string F = "tensors." + *p.tname + ".parts." + *p.pname;
            if (p.n == 0) refuse(F, "part of 0 bytes");
            if (p.off % 64) refuse(F, "misaligned (offset " + std::to_string(p.off) + " is not a multiple of 64)");
            if (p.off < end) refuse(F, "overlapping or out of order");
            if (p.off != align64(end)) refuse(F, "out of order (does not start at the first multiple of 64 after the previous part)");
            if (p.off > payload || p.n > payload - p.off) refuse(F, "out of the file");
            if (opt.verify_gaps || opt.verify_payload_sha256) {
                const uint8_t* base = map_ + 16 + H;
                for (uint64_t g = end; g < p.off; ++g) {
                    if (base[g] != 0) refuse(F, "preceded by non-zero gap bytes");
                }
            }
            end = p.off + p.n;
        }
        if (end != payload) refuse("payload", std::to_string(payload - end) + " trailing bytes after the last part");
    }

    // ---- sign_in cross references ------------------------------------------------------------------
    for (const auto& r : records_) {
        if ((r.kind == Kind::Packed || r.kind == Kind::Plain8) && r.rot_in > 1) {
            const Record* s = find(r.sign_in);
            if (!s || s->kind != Kind::Signs) refuse("tensors." + r.name + ".sign_in", "names no signs record (\"" + r.sign_in + "\")");
            if (s->n != r.shape[1]) refuse("tensors." + r.name + ".sign_in", "signs n != K");
            if (s->block != r.rot_in) refuse("tensors." + r.name + ".sign_in", "signs block != rot_in");
        }
    }

    if (opt.verify_values) {
        for (const auto& r : records_) check_values(r);
    }
    if (opt.verify_payload_sha256) verify_payload(opt.threads);
}

void FitqFile::check_values(const Record& r) const {
    const std::string F = "tensors." + r.name;
    auto check_scales = [&](const char* pname) {
        uint64_t nb = 0;
        const uint8_t* p = part_data(r, pname, &nb);
        if (!p) return;
        for (uint64_t i = 0; i < nb / 2; ++i) {
            const uint16_t h = load_le<uint16_t>(p + 2 * i);
            if ((h & 0x7FFFu) == 0 || ((h >> 10) & 31u) == 31u) {
                refuse(F + "." + pname + "[" + std::to_string(i) + "]", "row scale is zero or not finite");
            }
        }
    };
    auto check_bits = [&](const char* pname, uint64_t n) {
        uint64_t nb = 0;
        const uint8_t* p = part_data(r, pname, &nb);
        if (!p || n % 32 == 0) return;
        const uint32_t last = load_le<uint32_t>(p + nb - 4);
        if (last >> (n % 32)) refuse(F + "." + pname, "non-zero unused sign bits");
    };
    switch (r.kind) {
        case Kind::Packed:
        case Kind::Plain8:
            check_scales("s_row");
            if (r.rot_out > 1) check_bits("out_signs", r.shape[0]);
            break;
        case Kind::Int8Row:
        case Kind::PackedRow: check_scales("scale"); break;
        case Kind::Signs: check_bits("bits", r.n); break;
        case Kind::Exact:
            if (r.dtype == "BOOL") {
                uint64_t nb = 0;
                const uint8_t* p = part_data(r, "data", &nb);
                for (uint64_t i = 0; i < nb; ++i) {
                    if (p[i] > 1) refuse(F + ".data", "BOOL byte other than 0 or 1");
                }
            }
            break;
        case Kind::Unknown: break;
    }
}

void FitqFile::verify_payload(unsigned threads) const {
    const Value* tsha = meta_->find("tensor_sha256");
    threads = std::max(1u, std::min(threads, 8u));
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::string first_bad;
    auto worker = [&]() {
        for (;;) {
            const size_t k = next.fetch_add(1);
            if (k >= records_.size()) return;
            const Record& r = records_[k];
            Sha256 h;
            for (const auto& p : r.parts) h.update(map_ + payload_offset() + p.offset, p.nbytes);
            const Value* want = tsha->find(r.name);
            if (!want || h.final_hex() != want->s) {
                std::lock_guard<std::mutex> lk(mu);
                if (first_bad.empty() || r.name < first_bad) first_bad = r.name;
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& t : pool) t.join();
    if (!first_bad.empty()) refuse("meta.tensor_sha256." + first_bad, "does not match the record's parts");
    // packedrow tail pad bits are payload values too (§11.1 values)
    for (const auto& r : records_) {
        if (r.kind != Kind::PackedRow) continue;
        const uint32_t d = uint32_t(r.shape[1]);
        if (d % 256 == 0) continue;
        const uint32_t S = packedrow_stride_words(r.code, d);
        const uint32_t* st = reinterpret_cast<const uint32_t*>(part_data(r, "streams"));
        const uint32_t tail_off = (d / 256) * kCodes[r.code].W;
        for (uint64_t row = 0; row < r.shape[0]; ++row) {
            if (check_pad_bits(r.code, st + row * S + tail_off, d % 256) != 0) {
                refuse("tensors." + r.name + ".streams", "non-zero pad bit in the tail piece of row " + std::to_string(row));
            }
        }
    }
}

// ===========================================================================
// Name bridge
// ===========================================================================

std::string canonical_name(const std::string& n, const std::string& layers, const std::string& experts,
                           const std::string& embedding, const std::string& head) {
    if (n == embedding) return "token_embd.weight";
    if (n == head) return "output.weight";
    auto ends = [](const std::string& s, const char* suf) {
        const size_t k = std::strlen(suf);
        return s.size() >= k && s.compare(s.size() - k, k, suf) == 0;
    };
    // global (outside the layers): the final read gate and final norm
    {
        static const std::pair<const char*, const char*> kGlobal[] = {
            {"hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight"},
            {"hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_down.weight"},
            {"hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_up.weight"},
        };
        if (n.compare(0, layers.size(), layers) != 0) {
            // <prefix> is the layer prefix minus "layers." (e.g. "model.language_model.").
            // Match exact <prefix><name> so sidecar modules such as mtp.hyper_connection_mixer.*
            // do not collide with the main language model's output_hc_* canonical names.
            const size_t lp = layers.rfind("layers.");
            const std::string prefix = (lp != std::string::npos) ? layers.substr(0, lp) : std::string();
            for (const auto& g : kGlobal) {
                if (lp != std::string::npos ? (n == prefix + g.first) : ends(n, g.first)) return g.second;
            }
            if (lp != std::string::npos && n == prefix + "norm.weight") return "output_norm.weight";
            return n;
        }
    }
    // <layers><l>.<rest>
    size_t i = layers.size();
    size_t j = i;
    while (j < n.size() && n[j] >= '0' && n[j] <= '9') ++j;
    if (j == i || j >= n.size() || n[j] != '.') return n;
    const std::string l = n.substr(i, j - i);
    const std::string rest = n.substr(j + 1);
    const std::string blk = "blk." + l + ".";
    // routed experts: <experts>.<e>.gate_up | .down
    if (rest.compare(0, experts.size() + 1, experts + ".") == 0) {
        const std::string tail = rest.substr(experts.size() + 1);
        size_t k = 0;
        while (k < tail.size() && tail[k] >= '0' && tail[k] <= '9') ++k;
        if (k > 0 && k < tail.size() && tail[k] == '.') {
            const std::string e = tail.substr(0, k), what = tail.substr(k + 1);
            if (what == "gate_up" || what == "down") return blk + "exp." + e + "." + what;
        }
        return n;
    }
    static const std::pair<const char*, const char*> kLayer[] = {
        {"attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight"},
        {"attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight"},
        {"attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight"},
        {"attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight"},
        {"mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight"},
        {"mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight"},
        {"mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight"},
        {"mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight"},
        {"linear_attn.in_proj_qkv.weight", "attn_qkv.weight"},
        {"linear_attn.in_proj_z.weight", "attn_gate.weight"},
        {"linear_attn.in_proj_a.weight", "ssm_alpha.weight"},
        {"linear_attn.in_proj_b.weight", "ssm_beta.weight"},
        {"linear_attn.out_proj.weight", "ssm_out.weight"},
        {"linear_attn.conv1d.weight", "ssm_conv1d.weight"},
        {"linear_attn.norm.weight", "ssm_norm.weight"},
        {"linear_attn.A_log", "ssm_a"},
        {"linear_attn.dt_bias", "ssm_dt.bias"},
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"self_attn.indexer.index_qk_proj.weight", "indexer.qk_proj.weight"},
        {"self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"},
        {"self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"},
        {"mlp.gate.weight", "ffn_gate_inp.weight"},
        {"mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"},
        {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"},
        {"mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"},
        {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"},
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "post_attention_norm.weight"},
        {"ple.key_proj.weight", "ple_key.weight"},
        {"ple.value_proj.weight", "ple_value.weight"},
        {"ple.norm_key.weight", "ple_norm_key.weight"},
        {"ple.norm_query.weight", "ple_norm_query.weight"},
        {"ple.norm_conv.weight", "ple_norm_conv.weight"},
        {"ple.conv1d.weight", "ple_conv1d.weight"},
        {"ple.ple_embedding.layer_multipliers", "ple_hash.layer_multipliers"},
        {"ple.ple_embedding.ngram_heads_offsets", "ple_hash.head_offsets"},
        {"ple.ple_embedding.ngram_heads_vocab_sizes", "ple_hash.head_vocab_sizes"},
    };
    for (const auto& m : kLayer) {
        if (rest == m.first) return blk + m.second;
    }
    static const std::string kShard = "ple.ple_embedding.ngram_embedding.shard_";
    if (rest.compare(0, kShard.size(), kShard) == 0 && ends(rest, ".weight")) {
        const std::string idx = rest.substr(kShard.size(), rest.size() - kShard.size() - 7);
        if (!idx.empty() && std::all_of(idx.begin(), idx.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return "per_layer_token_embd.shard_" + idx + ".weight";
        }
    }
    return n;
}

// ===========================================================================
// ModelSpec from the HF config
// ===========================================================================

namespace {

GgufKV kv_u(const std::string& k, uint64_t v) {
    GgufKV e;
    e.key = k;
    e.value.type = GgufValueType::UINT64;
    e.value.u = v;
    return e;
}
GgufKV kv_f(const std::string& k, double v) {
    GgufKV e;
    e.key = k;
    e.value.type = GgufValueType::FLOAT64;
    e.value.f = v;
    return e;
}
GgufKV kv_s(const std::string& k, const std::string& v) {
    GgufKV e;
    e.key = k;
    e.value.type = GgufValueType::STRING;
    e.value.s = v;
    return e;
}
GgufKV kv_arr(const std::string& k, const std::vector<uint64_t>& v, GgufValueType et = GgufValueType::UINT64) {
    GgufKV e;
    e.key = k;
    e.value.type = GgufValueType::ARRAY;
    e.value.array_type = et;
    for (uint64_t x : v) {
        GgufValue g;
        g.type = et;
        g.u = x;
        e.value.arr.push_back(g);
    }
    return e;
}

const Value* cfg_find(const Value& c, const char* k) {
    const Value* v = c.find(k);
    return (v && !v->is_null()) ? v : nullptr;
}
uint64_t cfg_u(const Value& c, const char* k) {
    const Value* v = cfg_find(c, k);
    if (!v || !v->is_int() || !v->int_fits || v->i < 0) {
        throw std::runtime_error(std::string("fitq: meta.model.config: '") + k + "' missing or not a non-negative integer");
    }
    return uint64_t(v->i);
}
uint64_t cfg_u_or(const Value& c, const char* k, uint64_t def) {
    const Value* v = cfg_find(c, k);
    return v ? cfg_u(c, k) : def;
}
double cfg_num(const Value& c, const char* k, double def, bool required) {
    const Value* v = cfg_find(c, k);
    if (!v) {
        if (required) throw std::runtime_error(std::string("fitq: meta.model.config: '") + k + "' missing");
        return def;
    }
    if (v->is_real()) return v->d;
    if (v->is_int() && v->int_fits) return double(v->i);
    throw std::runtime_error(std::string("fitq: meta.model.config: '") + k + "' is not a number");
}
int64_t last_int(const Value* v) {
    if (!v) return 0;
    if (v->is_int()) return v->i;
    if (v->is_array() && !v->arr.empty() && v->arr.back().is_int()) return v->arr.back().i;
    return 0;
}

} // namespace

ModelSpec model_spec_from_hf_config(const Value& config_in, uint32_t vocab_rows,
                                    const std::vector<int64_t>& layer_multipliers,
                                    const std::vector<int64_t>& head_offsets,
                                    const std::vector<int64_t>& head_vocab_sizes,
                                    uint32_t n_mtp_layers) {
    const Value* tc = cfg_find(config_in, "text_config");
    const Value& c = (tc && tc->is_object()) ? *tc : config_in;
    const std::string A = "qwen4exp";
    std::vector<GgufKV> kv;
    kv.push_back(kv_s("general.architecture", A));
    const uint64_t n_layers = cfg_u(c, "num_hidden_layers");
    kv.push_back(kv_u(A + ".block_count", n_layers + n_mtp_layers));
    kv.push_back(kv_u(A + ".nextn_predict_layers", n_mtp_layers));
    const uint64_t hidden = cfg_u(c, "hidden_size");
    kv.push_back(kv_u(A + ".embedding_length", hidden));
    kv.push_back(kv_u(A + ".context_length", cfg_u_or(c, "max_position_embeddings", 0)));
    kv.push_back(kv_f(A + ".attention.layer_norm_rms_epsilon", cfg_num(c, "rms_norm_eps", 1e-6, false)));
    const uint64_t head_dim = cfg_u(c, "head_dim");
    kv.push_back(kv_u(A + ".attention.head_count", cfg_u(c, "num_attention_heads")));
    kv.push_back(kv_u(A + ".attention.head_count_kv", cfg_u(c, "num_key_value_heads")));
    kv.push_back(kv_u(A + ".attention.key_length", head_dim));
    kv.push_back(kv_u(A + ".attention.value_length", head_dim));
    kv.push_back(kv_u(A + ".attention.indexer.head_count", cfg_u_or(c, "indexer_n_heads", 0)));
    kv.push_back(kv_u(A + ".attention.indexer.key_length", cfg_u_or(c, "indexer_head_dim", 0)));
    kv.push_back(kv_u(A + ".attention.indexer.top_k", cfg_u_or(c, "indexer_budget", 0)));

    // rope: rope_parameters (HF 5.x) or the flat keys
    const Value* rp = cfg_find(c, "rope_parameters");
    const Value& rs = (rp && rp->is_object()) ? *rp : c;
    double prf = cfg_num(rs, "partial_rotary_factor", -1.0, false);
    if (prf < 0) prf = cfg_num(c, "partial_rotary_factor", 1.0, false);
    double theta = cfg_num(rs, "rope_theta", -1.0, false);
    if (theta < 0) theta = cfg_num(c, "rope_theta", 10000.0, false);
    kv.push_back(kv_u(A + ".rope.dimension_count", uint64_t(std::llround(double(head_dim) * prf))));
    kv.push_back(kv_f(A + ".rope.freq_base", theta));
    {
        std::vector<uint64_t> secs;
        if (const Value* ms = cfg_find(rs, "mrope_section")) {
            for (const auto& e : ms->arr) secs.push_back(e.is_int() ? uint64_t(e.i) : 0u);
        }
        kv.push_back(kv_arr(A + ".rope.dimension_sections", secs, GgufValueType::INT32));
    }

    kv.push_back(kv_u(A + ".ssm.state_size", cfg_u(c, "linear_key_head_dim")));
    kv.push_back(kv_u(A + ".ssm.group_count", cfg_u(c, "linear_num_key_heads")));
    kv.push_back(kv_u(A + ".ssm.time_step_rank", cfg_u(c, "linear_num_value_heads")));
    kv.push_back(kv_u(A + ".ssm.conv_kernel", cfg_u(c, "linear_conv_kernel_dim")));
    kv.push_back(kv_u(A + ".expert_count", cfg_u(c, "num_experts")));
    kv.push_back(kv_u(A + ".expert_used_count", cfg_u(c, "num_experts_per_tok")));
    kv.push_back(kv_u(A + ".expert_feed_forward_length", cfg_u(c, "moe_intermediate_size")));
    kv.push_back(kv_u(A + ".expert_shared_feed_forward_length", cfg_u(c, "shared_expert_intermediate_size")));
    kv.push_back(kv_u(A + ".hyper_connection.count", cfg_u_or(c, "hc_count", 0)));
    kv.push_back(kv_u(A + ".hyper_connection.low_rank", cfg_u_or(c, "hc_lowrank", 0)));

    // layer layout
    const uint64_t ratio = cfg_u_or(c, "indexer_compress_ratio", 4);
    std::vector<uint64_t> recurrent, ratios;
    if (const Value* lt = cfg_find(c, "layer_types")) {
        if (!lt->is_array() || lt->arr.size() != n_layers) {
            throw std::runtime_error("fitq: meta.model.config: layer_types does not list num_hidden_layers entries");
        }
        for (const auto& e : lt->arr) {
            const bool lin = e.is_string() && e.s == "linear_attention";
            if (!lin && !(e.is_string() && e.s == "full_attention")) {
                throw std::runtime_error("fitq: meta.model.config: unknown layer type in layer_types");
            }
            recurrent.push_back(lin ? 1u : 0u);
            ratios.push_back(lin ? 0u : ratio);
        }
    } else {
        const uint64_t iv = cfg_u(c, "full_attention_interval");
        for (uint64_t l = 0; l < n_layers; ++l) {
            const bool full = iv && (l + 1) % iv == 0;
            recurrent.push_back(full ? 0u : 1u);
            ratios.push_back(full ? ratio : 0u);
        }
    }
    kv.push_back(kv_arr(A + ".attention.recurrent_layers", recurrent, GgufValueType::BOOL));
    kv.push_back(kv_arr(A + ".attention.compress_ratios", ratios, GgufValueType::UINT32));

    // PLE (HF ple_layer_ids are 1-based "before layer" ids: GGUF layer = id - 1)
    if (const Value* pl = cfg_find(c, "ple_layer_ids"); pl && pl->is_array() && !pl->arr.empty()) {
        std::vector<uint64_t> layers;
        for (const auto& e : pl->arr) {
            if (!e.is_int() || e.i < 1) throw std::runtime_error("fitq: meta.model.config: bad ple_layer_ids entry");
            layers.push_back(uint64_t(e.i - 1));
        }
        const uint64_t ngram = cfg_u(c, "ngram_size"), hpn = cfg_u(c, "heads_per_ngram");
        const uint64_t nh = (ngram - 1) * hpn;
        const uint64_t ple_dim = cfg_u_or(c, "ple_embed_dim", hidden);
        kv.push_back(kv_arr(A + ".ple.layers", layers, GgufValueType::UINT32));
        kv.push_back(kv_u(A + ".ple.ngram_size", ngram));
        kv.push_back(kv_u(A + ".ple.heads_per_ngram", hpn));
        kv.push_back(kv_u(A + ".ple.conv_kernel", cfg_u_or(c, "ple_conv_kernel_size", 4)));
        kv.push_back(kv_u(A + ".ple.eos_token_id", uint64_t(last_int(cfg_find(c, "eos_token_id")))));
        if (const Value* im = cfg_find(config_in, "image_token_id"); im && im->is_int()) {
            kv.push_back(kv_u(A + ".ple.image_token_id", uint64_t(im->i)));
        }
        kv.push_back(kv_u(A + ".embedding_length_per_layer_input", nh ? ple_dim / nh : 0));
        auto u64v = [](const std::vector<int64_t>& v) {
            std::vector<uint64_t> o;
            for (int64_t x : v) o.push_back(uint64_t(x));
            return o;
        };
        kv.push_back(kv_arr(A + ".ple.layer_multipliers", u64v(layer_multipliers)));
        kv.push_back(kv_arr(A + ".ple.head_offsets", u64v(head_offsets)));
        kv.push_back(kv_arr(A + ".ple.head_vocab_sizes", u64v(head_vocab_sizes)));
    }

    // tokenizer: the vocab comes from the embedding rows (no tokenizer array needed)
    kv.push_back(kv_arr("tokenizer.ggml.tokens", {}, GgufValueType::STRING));
    if (const Value* e = cfg_find(c, "eos_token_id")) {
        kv.push_back(kv_u("tokenizer.ggml.eos_token_id", uint64_t(last_int(e))));
    }
    if (const Value* b = cfg_find(c, "bos_token_id"); b && b->is_int()) {
        kv.push_back(kv_u("tokenizer.ggml.bos_token_id", uint64_t(b->i)));
    }

    ModelSpec s = build_model_spec(kv, nullptr);
    s.vocab = vocab_rows;
    return s;
}

// ===========================================================================
// FitqWeightSource
// ===========================================================================

FitqWeightSource::FitqWeightSource(std::unique_ptr<FitqFile> f) : file_(std::move(f)) {
    const FitqFile& F = *file_;
    for (const auto& r : F.records()) {
        if (r.kind == Kind::Unknown) {
            if (r.role == "vision" || r.role == "drafter") {
                std::fprintf(stderr, "fitq: skipping unknown record %s (%s)\n", r.name.c_str(),
                             r.unknown_reason.c_str());
                continue;
            }
            throw std::runtime_error("fitq: " + F.path() + ": tensors." + r.name +
                                     ": unknown record needed by the text model: " + r.unknown_reason);
        }
        if (r.kind == Kind::Signs) continue;
        TensorDesc d;
        d.source_name = r.name;
        d.name = canonical_name(r.name, F.name_layers(), F.name_experts(), F.name_embedding(), F.name_head());
        d.role = r.role;
        d.layer = int32_t(r.layer);
        d.n_dims = uint32_t(r.shape.size());
        for (size_t k = 0; k < r.shape.size() && k < size_t(GGML_MAX_DIMS); ++k) {
            d.ne[k] = r.shape[r.shape.size() - 1 - k];
        }
        auto pbytes = [&](const char* p) -> uint64_t {
            const Part* pp = r.part(p);
            return pp ? pp->nbytes : 0;
        };
        switch (r.kind) {
            case Kind::Packed:
                d.codec = static_cast<WeightCodec>(64 + r.code);
                d.nbytes = pbytes("streams");
                d.aux_bytes = pbytes("s_row") + pbytes("out_signs");
                break;
            case Kind::Plain8:
                d.codec = WeightCodec::FitqPlain8;
                d.nbytes = pbytes("u8");
                d.aux_bytes = pbytes("s_row") + pbytes("out_signs");
                break;
            case Kind::Int8Row:
                d.codec = WeightCodec::FitqInt8Row;
                d.nbytes = pbytes("u8");
                d.aux_bytes = pbytes("scale");
                break;
            case Kind::PackedRow:
                d.codec = WeightCodec::FitqPackedRow;
                d.nbytes = pbytes("streams");
                d.aux_bytes = pbytes("scale");
                break;
            case Kind::Exact: {
                static const std::pair<const char*, WeightCodec> kMap[] = {
                    {"F32", WeightCodec::F32}, {"F16", WeightCodec::F16}, {"BF16", WeightCodec::BF16},
                    {"F64", WeightCodec::F64}, {"I8", WeightCodec::I8},   {"I16", WeightCodec::I16},
                    {"I32", WeightCodec::I32}, {"I64", WeightCodec::I64}, {"F8_E4M3", WeightCodec::F8_E4M3},
                };
                d.codec = WeightCodec::Unknown;
                for (const auto& m : kMap) {
                    if (r.dtype == m.first) d.codec = m.second;
                }
                d.nbytes = pbytes("data");
                break;
            }
            default: break;
        }
        if (by_canonical_.count(d.name)) {
            throw std::runtime_error("fitq: " + F.path() + ": tensors." + r.name + ": canonical name '" + d.name +
                                     "' is produced twice");
        }
        by_canonical_.emplace(d.name, descs_.size());
        descs_.push_back(std::move(d));
    }
}

const TensorDesc* FitqWeightSource::find_tensor(const std::string& canonical) const {
    const auto it = by_canonical_.find(canonical);
    return it == by_canonical_.end() ? nullptr : &descs_[it->second];
}

const Record& FitqWeightSource::record_of(const std::string& canonical) const {
    const TensorDesc* d = find_tensor(canonical);
    if (!d) throw std::runtime_error("fitq: " + file_->path() + ": tensor '" + canonical + "' is missing");
    return file_->require(d->source_name);
}

WeightView FitqWeightSource::tensor_view(const std::string& canonical) const {
    const TensorDesc* d = find_tensor(canonical);
    if (!d) throw std::runtime_error("fitq: " + file_->path() + ": tensor '" + canonical + "' is missing");
    const Record& r = file_->require(d->source_name);
    WeightView v;
    v.codec = d->codec;
    std::memcpy(v.ne, d->ne, sizeof(v.ne));
    v.file_path = file_->path().c_str();
    const char* main = "data";
    switch (r.kind) {
        case Kind::Packed: main = "streams"; break;
        case Kind::Plain8: main = "u8"; break;
        case Kind::Int8Row: main = "u8"; break;
        case Kind::PackedRow: main = "streams"; break;
        default: break;
    }
    v.data = file_->part_data(r, main, &v.nbytes);
    v.file_offset = file_->part_file_offset(r, main);
    const char* sname = (r.kind == Kind::Int8Row || r.kind == Kind::PackedRow) ? "scale" : "s_row";
    v.s_row = reinterpret_cast<const uint16_t*>(file_->part_data(r, sname));
    v.s_row_file_offset = file_->part_file_offset(r, sname);
    v.out_signs = reinterpret_cast<const uint32_t*>(file_->part_data(r, "out_signs"));
    v.unit = r.unit;
    v.rot_in = uint16_t(r.rot_in);
    v.rot_out = uint16_t(r.rot_out);
    v.sign_in_name = r.sign_in;
    if (!r.sign_in.empty()) v.in_signs = find_signs(r.sign_in);
    if (r.kind == Kind::PackedRow) {
        v.row_code = static_cast<WeightCodec>(64 + r.code);
        v.row_stride_words = packedrow_stride_words(r.code, uint32_t(r.shape[1]));
    }
    v.exact_dtype = r.dtype;
    return v;
}

const uint32_t* FitqWeightSource::find_signs(const std::string& sign_name, uint32_t* out_n,
                                             uint16_t* out_block) const {
    const Record* s = file_->find(sign_name);
    if (!s || s->kind != Kind::Signs) return nullptr;
    if (out_n) *out_n = uint32_t(s->n);
    if (out_block) *out_block = uint16_t(s->block);
    return reinterpret_cast<const uint32_t*>(file_->part_data(*s, "bits"));
}

std::vector<WeightView> FitqWeightSource::ngram_table_shards() const {
    std::vector<std::pair<uint64_t, std::string>> shards;
    static const std::string kPre = "per_layer_token_embd.shard_";
    for (const auto& d : descs_) {
        if (d.name.compare(0, kPre.size(), kPre) == 0) {
            shards.emplace_back(std::stoull(d.name.substr(kPre.size())), d.name);
        }
    }
    std::sort(shards.begin(), shards.end());
    std::vector<WeightView> out;
    for (size_t k = 0; k < shards.size(); ++k) {
        if (shards[k].first != k) {
            throw std::runtime_error("fitq: " + file_->path() + ": n-gram table shard " + std::to_string(k) + " is missing");
        }
        out.push_back(tensor_view(shards[k].second));
    }
    return out;
}

Tokenizer FitqWeightSource::load_tokenizer() const {
    const TokenizerOptions opts = (detect_chat_template() == ChatTemplate::Qwen4)
                                      ? TokenizerOptions::Qwen4()
                                      : TokenizerOptions::FlashNext();
    return Tokenizer::from_hf_dir(file_->model_dir(), opts);
}

ChatTemplate FitqWeightSource::detect_chat_template() const {
    ChatTemplate ct = ChatTemplate::FlashNext;
    if (detect_chat_template_dir(file_->model_dir(), &ct)) return ct;
    const Value* model = file_->meta().find("model");
    const Value* mt = model ? model->find("model_type") : nullptr;
    const std::string t = (mt && mt->is_string()) ? mt->s : std::string();
    if (t == "qwen4_exp") return ChatTemplate::FlashNext;
    if (t == "qwen4_moe") return ChatTemplate::Qwen4;
    throw std::runtime_error("fitq: " + file_->path() + ": meta.model.model_type '" + t +
                             "' has no chat template in this engine");
}

uint64_t FitqWeightSource::weights_fingerprint() const {
    const std::string& h = file_->weights_sha256();
    return std::stoull(h.substr(0, 16), nullptr, 16);
}

ModelSpec FitqWeightSource::build_model_spec() const {
    const Value* model = file_->meta().find("model");
    if (!model || !model->is_object()) {
        throw std::runtime_error("fitq: " + file_->path() + ": meta.model is missing (needed for the model spec)");
    }
    const Value* mt = model->find("model_type");
    const std::string t = (mt && mt->is_string()) ? mt->s : std::string();
    if (t != "qwen4_exp" && t != "qwen4_moe") {
        throw std::runtime_error("ember only implements the 'qwen4exp' architecture, this FITQ file is '" + t + "'");
    }
    const Value* cfgv = model->find("config");
    if (!cfgv) throw std::runtime_error("fitq: " + file_->path() + ": meta.model.config is missing");
    Value parsed;
    const Value* cfg = cfgv;
    if (cfgv->is_string()) {
        parsed = mjson::parse(cfgv->s);
        cfg = &parsed;
    }
    if (!cfg->is_object()) throw std::runtime_error("fitq: " + file_->path() + ": meta.model.config is not an object");

    uint32_t vocab = 0;
    if (const TensorDesc* e = find_tensor("token_embd.weight")) vocab = uint32_t(e->ne[1]);
    std::vector<int64_t> mult, offs, sizes;
    for (const auto& d : descs_) {
        auto load = [&](std::vector<int64_t>& dst) {
            const Record& r = file_->require(d.source_name);
            uint64_t nb = 0;
            const uint8_t* p = file_->part_data(r, "data", &nb);
            dst = exact_i64(r.dtype, p, nb / exact_item_size(r.dtype));
        };
        const size_t dot = d.name.find(".ple_hash.");
        if (dot == std::string::npos) continue;
        const std::string what = d.name.substr(dot + 10);
        if (what == "layer_multipliers") load(mult);
        else if (what == "head_offsets") load(offs);
        else if (what == "head_vocab_sizes") load(sizes);
    }
    // MTP layers: records with role "mtp"
    uint32_t n_mtp = 0;
    for (const auto& r : file_->records()) {
        if (r.role == "mtp") {
            const Value* tc = cfg->find("text_config");
            const Value& c = (tc && tc->is_object()) ? *tc : *cfg;
            n_mtp = uint32_t(cfg_u_or(c, "mtp_num_hidden_layers", 1));
            break;
        }
    }
    ModelSpec s = model_spec_from_hf_config(*cfg, vocab, mult, offs, sizes, n_mtp);
    s.has_output = find_tensor("output.weight") != nullptr;
    s.tied_output = !s.has_output;
    return s;
}

std::unique_ptr<FitqWeightSource> open_fitq_weight_source(const std::string& path, const OpenOptions& opt) {
    return std::make_unique<FitqWeightSource>(FitqFile::open(path, opt));
}

} // namespace ember::fitq
