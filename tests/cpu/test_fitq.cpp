// ember — FITQ v1.0 conformance + container + 4-tier CPU parity tests (CPU only, no GPU).
//
//   * all 19 normative §6.8 test vectors (q prefix, sum, check, w[0:8] fp32 bits), decoded by
//     the §6.6 reference ring decoder AND the fast tile decoder; xorshift32 word generator;
//   * all-zero invariant (7 codes, tiles and every ring 32..256), packedrow tail pad refusal;
//   * §7.4 original-basis rule (<= 2^-22 per row) and the fp32 R^-1(R(x)) round trip;
//   * container: a synthetic model folder (every storage kind, all codes, signs, unknown vision
//     record, n-gram shards, table_const, meta.model.config -> ModelSpec, canonical names);
//   * §11.1 negatives: bad magic / version / header length / padding, duplicate JSON key,
//     extra top-level key, bad signature / weights_sha256 / tensor_sha256, misaligned part,
//     non-zero gap, trailing bytes, missing / malformed meta.names, sizes, partial, sign_in,
//     zero row scale, non-fp32 unit, centre, part size, unused sign bits, folder with two files,
//     source_files mismatch, packedrow pad bits in the payload;
//   * 4-tier CPU parity: Scalar == Avx2 == Avx2Vnni == Avx512Vnni == §6.6 oracle (int32 dots
//     and fp32 outputs, bitwise) on every code + plain8, including saturation-prone extreme
//     activations, and on a heterogeneous t2..t6 + plain8 MoE layer.
#include "ember/cpu_moe_fitq.h"
#include "ember/fitq.h"
#include "ember/mini_json.h"
#include "ember/prefix_cache.h"
#include "ember/weight_source.h"

#include "../../src/core/sha256.h"
#include "gguf_writer.h"
#include "harness.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace ember;
using namespace ember_test;
namespace fs = std::filesystem;
namespace mj = ember::mjson;

namespace {

// ---------------------------------------------------------------------------
// §6.8 vectors, verbatim from the spec (lines between <!-- vectors:begin/end -->)
// ---------------------------------------------------------------------------
const char* kVectors = R"FITQ(
code t2
unit f32:3C99E99B
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
q[0:64]  18 167 117 147  24 207 108  84  92  96 125 129  82 183 223  66
q[0:64]  54  76  73  41 142 204 104 135 168 135  16  89 222  27 166 134
q[0:64] 120 120  85 160  32  40 111  57 120 105  44  59 184 162 184 105
q[0:64] 174   0  65 115 102 133  77 121 176  99  91 170  56   9  66  40
sum 32953
check 0043D88E
w[0:8] BF2DADD8 3E824B99 BD6FEDC0 3E045C8C BF240FD8 3F014321 BDEB5EDD BE87C7B6

code t2p5
unit f32:3CA84241
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64] 148  86 115 106  90  81 219 165 106  71  83 228 130 106 159 126
q[0:64] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
q[0:64] 170 143 121  73  72 104 148 220 112 229 148 222 128 116 104 124
q[0:64] 206  62 121 104  54  80  63 122  66   0 246 183 104 105 100  44
sum 31815
check 003F11F1
w[0:8] 3E17B545 BE8D6D5D BD9F2EBE BE0EAC46 BE7ED16F BE9EF32B 3F22568A 3E876E60

code t2p5 ring 160
words F41BFF65 F514495E FBC95F61 D487F913 5F1414E1 6C831E85 E5249CAC A095D974
words 6CD1C189 C8F9B4D9 323F96E8 DCBC25B9 596E0000
q[0:64]  48  91 215 128 182 173  77 129  26 220 116 159  98  81 159  51
q[0:64] 222 171 126  67 106 127 127   9 196 120  94 152 106 164 175 126
q[0:64] 142 120 135  54 114  98 126 135  98  97  63 133  90 229 123 158
q[0:64]  62  78 133  89 130  81  65 165 202 106  81 142 162  66 185 140
sum 20388
check 00199276

code t2p5 ring 32
words 87985AA5 155B24A3 48200000
q[0:32] 148 166 115 121  90  81 155  79 106  71  83 228 130 106 159 126
q[0:32] 120 112  72  65 108  16 148  83  84 174 128 106  32 195  98  79
sum 3584
check 0000DE96

code t3
unit f32:3CAB35F1
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
q[0:64] 246 172 230 149 124 140 148 104  18  62  26 238 182 120  57  90
q[0:64] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
q[0:64] 162 150 128  88 112 183  35 139 206 122  24 166  84 183 206 126
q[0:64]  72 211 110 115  58 118 135 102 148 156 155 117  90  60 165 180
sum 33981
check 0040FF36
w[0:8] 3F5553CD 3EA2C4EE 3F38CC96 3E21806D BC8664F3 3DC2A06B 3E1A5E9F BE1F70A7

code t3 ring 160
words ECDB3505 C501D738 0333B1AB D5DB8E28 27C558C7 17622B89 10777280 3AC6BFF3
words 4A2D848F AD3F23F1 6165CD71 C1BBA394 0CE65770 070EBAF4 DA5A095C
q[0:64]  62 137 138  56 138  92 110 153  96  71 164 148 194 205  96  97
q[0:64] 138 122 145 156  54  18 177 221 126 189 104 203 198 156  68 183
q[0:64] 174 154 120 161 116  99 114  50 132 107  96  72 114  36  51  71
q[0:64]  88 126 187 141 142 144 220 159  36 191  81  41 170  93  79  43
sum 20040
check 0018BCCD

code t3 ring 32
words 87985AA5 155B24A3 4820F4C4
q[0:32] 246 124 135 107 124 140 148 190  18  62  26 238 182 120  57  90
q[0:32] 204 109 185 117  72 174 144 199 214  54 122 117 184 162 184 105
sum 4353
check 00011CC9

code t3p5
unit f32:3E14F4B8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9
q[0:64]   6  14  24  21  13  13  39  31  21  26  26  18  26  27  29  20
q[0:64]  19  25  33  13  21  31  15  29  20  23  26  20   8  20  21  25
q[0:64]  29  17  21  28  26  39  20  27  21  17  13   9  33  21  13  19
q[0:64]  21  17  24  20  24  31  24  27  16  15  25  27  28  22  22  16
sum 5395
check 000A6906
w[0:8] BF3A2642 BEADBD4F 3E14EB69 00000000 BEC68F36 BEC68F36 3F5F611D 3EF83304

code t3p5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5180000
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D
q[0:64]  18  27  15  23  17   9  14   2  21  26  34  17  26  27  25  20
q[0:64]  19  29  33  17  17  31  11  33  20  15  30  20   8  12  25  25
q[0:64]  21  13  25  32  30  39  28  23  33  29  25  17  33   9   9  15
q[0:64]  17  17  28  20  24  23  28  35  20  15  21  15  36  14  10   8
sum 3394
check 00042672

code t3p5 ring 32
words 87985AA5 155B0000 4820F4C4 81B3AC98
q[0:32]  10  14   5  20  17  14   4  33  13  30  12  10  30  35  21  12
q[0:32]  15  17  41  13  25  35  11  25  20  23  30   8  16  16  25  33
sum 633
check 00002C29

code t4
unit f32:3DF62ACF
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
q[0:64]  32  31  20  36  16  31  45  43  21  28  22  14  34  26  31  39
q[0:64]  36  29  31  33  37  17  30  40  17  39  31  23  26  39  26  25
q[0:64]  25  39  42  34  14  12  24  22  22  26  25  23  48  36  36  47
q[0:64]  17  25  20  27  18  30  11  20  31  52  29  33  36  39  31  13
sum 7444
check 000E8E63
w[0:8] 3E0F8FFF 3DCD16DA BEAE536D 3E99D124 BF002E49 3DCD16DA 3F2932DA 3F14B092

code t4 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94
q[0:64]  24  19  34  17  24  39  41  35  29  40  34  30  38  22  31  31
q[0:64]  32  21  35  33  33  21  34  40  25  39  27  15  30  31  18  17
q[0:64]  21  27  42  22   6  16  36  30  30  34  37  27  44  32  32  47
q[0:64]  21  25  24  31  18  30  11  24  31  48  37  45  28  39  23   9
sum 4656
check 0005B47D

code t4 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98
q[0:32]  24  12  13  37  20  31  35  26  17  40  30  21  38  34  23  31
q[0:32]  32  17  35  29  33  29  22  28  17  39  39  15  26  39  26  21
sum 879
check 000039F6

code t5
unit f32:3D073D59
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
q[0:64] 110 134 108 163  78 108 139 131 103 133 102  98 125 116 113 143
q[0:64] 135  89 106 149 107  68  88 140  66 131 122 109 121 159 121 101
q[0:64] 112 122 164  88  38  97  96  72 137 146 128  95 193 161 110 175
q[0:64] 110  96 101 122 105 137  56 115 122 181 165 139 119 129 118  78
sum 29464
check 00395CEA
w[0:8] BD4ACF58 3E5BB5F4 BD92794E 3F089D72 BECDA073 BD92794E 3E8A05FF 3E39E8BB

code t5 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6
q[0:64]  96  95 137  59 113 157 165 143  68 147 137 130 153 116  99 115
q[0:64] 128  96 134 128 128  96 137 161 101 124 122  95 107 138 100  94
q[0:64] 119 122 171 123  38  83 124 114 130 146 142  88 144 119  96 147
q[0:64]  75 103  94 150  91 123  49 122 136 209 151 132 133 143 125  85
sum 18894
check 00173B1B

code t5 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788
q[0:32] 124  76  52 148  64 150 168  79  68 140 109  91 125 123 134 108
q[0:32] 128 117 106 100 107  68 137 154  73 145 108  67 107 131  79  73
sum 3459
check 0000DCD3

code t6
unit f32:3D16A4F8
srow 3555
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B 0FD213FA F803D0AC
words C0D42547 CBE00859 9782E8AC 9876B107 8498B3AC CF42219A E555A062 7A60D10E
words 686504EE D7ECB2D2 776C9329 4431F40D 2CBD43F5 1CB79314 3479EBBE 28CBC819
q[0:64] 102 110 116 167  91 120 156 160 107 121 118  98 131 118 119 150
q[0:64] 155  77  98 121 136  92 124 154  64 154 120  60  99 169 108  64
q[0:64] 129 150 148 127  57  81 111  78 130 140 109  90 153 133 138 182
q[0:64] 104 113 113 135  56  94  73  86 111 187 149 177 118 138  88  72
sum 29236
check 0038D490
w[0:8] BE03C81C BCFB0341 3D2FB57B 3F2B009E BE86EB59 3DBC4270 3F087CF8 3F1509EF

code t6 ring 160
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
words D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69
words CD8C4692 EE9AA39D E7C283C9 40C4FA94 2D54BEBF EAE37C3E 29FB2F0C CF4BA921
words F79556D6 F4B8B651 AC2E0A68 C104A7F9 EA8E0D84 4CED9B7B
q[0:64] 120  99 133  79 109 117 149 126  92 127 133 130 149  94  92 120
q[0:64] 128  80 134 136 130  86 121 157  67 154 123  75  75 166  90  61
q[0:64] 102 150 154 124  60  84 132  96 115 143 130  78 162 142 135 185
q[0:64]  74  86 116 147  83 100  52 116 147 169 146 174 139 138 103  78
sum 18658
check 0016F249

code t6 ring 32
words 87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D
q[0:32] 108  60  52 172 100 153 146  84  92 148  97  87 131 118 125 132
q[0:32] 152  89 122 100 124  68  97 133  91 130 132  87  84 166 102  58
sum 3540
check 0000E2CD
)FITQ";

struct Vec {
    std::string code;
    uint32_t ring = 256;
    bool has_unit = false;
    uint32_t unit_bits = 0;
    uint16_t srow = 0;
    std::vector<uint32_t> words;
    std::vector<uint32_t> qprefix;
    uint64_t sum = 0;
    uint32_t check = 0;
    std::vector<uint32_t> wbits;
};

std::vector<Vec> parse_vectors() {
    std::vector<Vec> out;
    std::istringstream in(kVectors);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "code") {
            Vec v;
            ls >> v.code;
            std::string r;
            if (ls >> r && r == "ring") ls >> v.ring;
            out.push_back(v);
            continue;
        }
        Vec& v = out.back();
        if (tag == "unit") {
            const std::string s = line.substr(line.find(':') + 1);
            v.unit_bits = uint32_t(std::stoul(s, nullptr, 16));
            v.has_unit = true;
        } else if (tag == "srow") {
            std::string h;
            ls >> h;
            v.srow = uint16_t(std::stoul(h, nullptr, 16));
        } else if (tag == "words") {
            std::string h;
            while (ls >> h) v.words.push_back(uint32_t(std::stoul(h, nullptr, 16)));
        } else if (tag.rfind("q[", 0) == 0) {
            uint32_t x;
            while (ls >> x) v.qprefix.push_back(x);
        } else if (tag == "sum") {
            ls >> v.sum;
        } else if (tag == "check") {
            std::string h;
            ls >> h;
            v.check = uint32_t(std::stoul(h, nullptr, 16));
        } else if (tag == "w[0:8]") {
            std::string h;
            while (ls >> h) v.wbits.push_back(uint32_t(std::stoul(h, nullptr, 16)));
        }
    }
    return out;
}

std::vector<uint32_t> xorshift_words(size_t n) {
    std::vector<uint32_t> w;
    uint32_t x = 0x12345678u;
    for (size_t k = 0; k < n; ++k) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w.push_back(x);
    }
    return w;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t u32() { return uint32_t(next() >> 16); }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(double(next() >> 11) * (1.0 / 9007199254740992.0)); }
};

std::string tmpdir() {
    static std::string d = [] {
        const char* t = std::getenv("TMPDIR");
        std::string base = t ? t : "/tmp";
        std::string p = base + "/ember_test_fitq_" + std::to_string(::getpid());
        fs::create_directories(p);
        return p;
    }();
    return d;
}

// ---------------------------------------------------------------------------
// Minimal FITQ writer (test-side): canonical JSON, 64-aligned parts in code-point order,
// tensor_sha256, weights_sha256, signature — plus knobs to break each rule.
// ---------------------------------------------------------------------------
struct WPart {
    std::string name;
    std::vector<uint8_t> bytes;
};
struct WRec {
    std::string name;
    mj::Value keys = mj::make_object(); // every record key except "parts"
    std::vector<WPart> parts;
};
struct WOpts {
    std::string magic = "FITQ";
    uint32_t container_version = 1;
    bool drop_names = false;
    bool names_three = false;
    bool corrupt_weights_sha = false;
    bool corrupt_signature = false;
    bool dup_key = false;
    bool extra_top_key = false;
    bool add_sizes = false;
    bool partial = false;
    bool misalign = false;
    bool nonzero_gap = false;
    bool trailing = false;
    bool bad_padding = false;
    bool bad_header_len = false;
    bool header_version_real = false;
    bool drop_one_tensor_sha = false;
    bool upper_hex_weights = false;
    mj::Value meta_extra = mj::make_object();
};

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return std::vector<uint8_t>(b, b + n);
}
template <class T>
std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
    return bytes_of(v.data(), v.size() * sizeof(T));
}

uint64_t al64(uint64_t v) { return (v + 63) & ~uint64_t(63); }

std::vector<uint8_t> write_fitq(std::vector<WRec> recs, const WOpts& o) {
    std::sort(recs.begin(), recs.end(), [](const WRec& a, const WRec& b) { return a.name < b.name; });
    for (auto& r : recs) {
        std::sort(r.parts.begin(), r.parts.end(), [](const WPart& a, const WPart& b) { return a.name < b.name; });
    }
    // layout
    struct Placed {
        uint64_t off;
        const std::vector<uint8_t>* b;
    };
    std::vector<Placed> placed;
    uint64_t cur = 0;
    size_t part_no = 0;
    mj::Value tensors = mj::make_object();
    mj::Value tsha = mj::make_object();
    for (auto& r : recs) {
        mj::Value rec = r.keys;
        mj::Value parts = mj::make_object();
        Sha256 h;
        for (auto& p : r.parts) {
            uint64_t off = al64(cur);
            if (o.misalign && part_no == 1) off += 4;
            mj::Value arr = mj::make_array();
            arr.arr.push_back(mj::make_int(int64_t(off)));
            arr.arr.push_back(mj::make_int(int64_t(p.bytes.size())));
            mj::set(parts, p.name, arr);
            placed.push_back({off, &p.bytes});
            h.update(p.bytes.data(), p.bytes.size());
            cur = off + p.bytes.size();
            ++part_no;
        }
        mj::set(rec, "parts", parts);
        mj::set(tensors, r.name, rec);
        if (!(o.drop_one_tensor_sha && &r == &recs.front())) mj::set(tsha, r.name, mj::make_string(h.final_hex()));
    }
    const uint64_t payload = cur;
    const std::string T = mj::canonical(tsha), R = mj::canonical(tensors);
    std::string wsha = Sha256::hex("{\"tensor_sha256\":" + T + ",\"tensors\":" + R + "}");
    if (o.corrupt_weights_sha) wsha[0] = wsha[0] == '0' ? '1' : '0';
    if (o.upper_hex_weights) std::transform(wsha.begin(), wsha.end(), wsha.begin(), ::toupper);

    mj::Value meta = o.meta_extra;
    if (!o.drop_names) {
        mj::Value names = mj::make_object();
        mj::set(names, "layers", mj::make_string("model.language_model.layers."));
        mj::set(names, "experts", mj::make_string("mlp.experts"));
        mj::set(names, "embedding", mj::make_string("model.language_model.embed_tokens.weight"));
        if (!o.names_three) mj::set(names, "head", mj::make_string("lm_head.weight"));
        mj::set(meta, "names", names);
    }
    mj::set(meta, "snapshot", mj::make_string("1.0"));
    mj::set(meta, "tensor_sha256", tsha);
    mj::set(meta, "weights_sha256", mj::make_string(wsha));
    mj::set(meta, "signature", mj::make_string(std::string(64, '0')));
    if (o.add_sizes) mj::set(meta, "sizes", mj::make_object());
    mj::set(meta, "partial", o.partial ? mj::make_object() : mj::make_null());

    mj::Value root = mj::make_object();
    mj::set(root, "format", mj::make_string("FITQ"));
    mj::set(root, "version", o.header_version_real ? mj::make_real(1.0) : mj::make_int(1));
    mj::set(root, "meta", meta);
    mj::set(root, "tensors", tensors);
    if (o.extra_top_key) mj::set(root, "extra", mj::make_int(0));
    std::string text = mj::canonical(root);
    const std::string tag = "\"signature\":\"";
    const size_t at = text.find(tag) + tag.size();
    const std::string sig = Sha256::hex(text);
    text.replace(at, 64, sig);
    if (o.corrupt_signature) text[at] = text[at] == 'a' ? 'b' : 'a';
    if (o.dup_key) {
        const std::string f = "\"format\":\"FITQ\"";
        text.replace(text.find(f), f.size(), f + "," + f);
    }
    uint64_t H = al64(16 + text.size()) - 16;
    if (o.bad_padding) H += 64;
    std::vector<uint8_t> out(16 + H + payload + (o.trailing ? 64 : 0), 0);
    std::memcpy(out.data(), o.magic.data(), 4);
    std::memcpy(out.data() + 4, &o.container_version, 4);
    uint64_t Hs = o.bad_header_len ? uint64_t(out.size()) : H;
    std::memcpy(out.data() + 8, &Hs, 8);
    std::memcpy(out.data() + 16, text.data(), text.size());
    std::memset(out.data() + 16 + text.size(), ' ', size_t(H - text.size()));
    for (const auto& p : placed) std::memcpy(out.data() + 16 + H + p.off, p.b->data(), p.b->size());
    if (o.nonzero_gap) {
        // first gap after a part whose size is not a multiple of 64
        for (size_t k = 0; k + 1 < placed.size(); ++k) {
            const uint64_t end = placed[k].off + placed[k].b->size();
            if (placed[k + 1].off > end) {
                out[size_t(16 + H + end)] = 0x5A;
                break;
            }
        }
    }
    return out;
}

std::string save(const std::string& name, const std::vector<uint8_t>& b) {
    const std::string dir = tmpdir() + "/" + name;
    fs::create_directories(dir);
    const std::string p = dir + "/model.fitq";
    write_file(p, b);
    return p;
}

// ---------------------------------------------------------------------------
// Record builders
// ---------------------------------------------------------------------------
mj::Value common_keys(const char* kind, const char* role, int64_t layer, std::vector<uint64_t> shape) {
    mj::Value k = mj::make_object();
    mj::set(k, "kind", mj::make_string(kind));
    mj::set(k, "role", mj::make_string(role));
    mj::set(k, "layer", mj::make_int(layer));
    mj::Value s = mj::make_array();
    for (uint64_t d : shape) s.arr.push_back(mj::make_int(int64_t(d)));
    mj::set(k, "shape", s);
    return k;
}

const float kUnits[7] = {0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f, 0.14546477794647217f,
                         0.12019883841276169f, 0.033017490059137344f, 0.036778420209884644f};

std::vector<uint32_t> rand_signs(Rng& g, uint32_t n) {
    std::vector<uint32_t> s((n + 31) / 32);
    for (auto& w : s) w = g.u32();
    if (n % 32) s.back() &= (1u << (n % 32)) - 1u;
    return s;
}
std::vector<uint16_t> rand_srow(Rng& g, uint32_t n) {
    std::vector<uint16_t> s(n);
    for (auto& v : s) v = fitq::f32_to_f16(g.uniform(0.5f, 2.0f) * (g.u32() & 1 ? 1.f : -1.f));
    return s;
}

struct MatData {
    int code = 0;
    uint32_t N = 0, K = 0, rot_in = 1, rot_out = 1;
    std::vector<uint32_t> streams;
    std::vector<uint8_t> u8;
    std::vector<uint16_t> s_row;
    std::vector<uint32_t> out_signs, in_signs;
    float unit = 1.0f;
    fitq::MatrixView view() const {
        fitq::MatrixView m;
        m.code = code;
        m.data = code == fitq::kPlain8 ? static_cast<const void*>(u8.data()) : static_cast<const void*>(streams.data());
        m.s_row = s_row.data();
        m.out_signs = rot_out > 1 ? out_signs.data() : nullptr;
        m.in_signs = rot_in > 1 ? in_signs.data() : nullptr;
        m.unit = unit;
        m.N = N;
        m.K = K;
        m.rot_in = rot_in;
        m.rot_out = rot_out;
        return m;
    }
};

MatData rand_mat(Rng& g, int code, uint32_t N, uint32_t K, uint32_t rot_in, uint32_t rot_out) {
    MatData m;
    m.code = code;
    m.N = N;
    m.K = K;
    m.rot_in = rot_in;
    m.rot_out = rot_out;
    if (code == fitq::kPlain8) {
        m.u8.resize(size_t(N) * K);
        for (auto& b : m.u8) b = uint8_t(g.u32());
    } else {
        m.streams.resize(size_t(N / 16) * (K / 16) * fitq::kCodes[code].W);
        for (auto& w : m.streams) w = g.u32();
        m.unit = kUnits[code];
    }
    m.s_row = rand_srow(g, N);
    for (auto& v : m.s_row) v = fitq::f32_to_f16(0.02f * fitq::f16_to_f32(v));
    m.out_signs = rand_signs(g, N);
    m.in_signs = rand_signs(g, K);
    return m;
}

WRec rec_signs(const std::string& name, const std::vector<uint32_t>& bits, uint32_t n, uint32_t block) {
    WRec r;
    r.name = name;
    r.keys = common_keys("signs", "signs", -1, {n});
    mj::set(r.keys, "n", mj::make_int(n));
    mj::set(r.keys, "block", mj::make_int(block));
    r.parts.push_back({"bits", bytes_of(bits)});
    return r;
}

WRec rec_matrix(const std::string& name, const MatData& m, const std::string& sign_in, const char* role = "attn",
                int64_t layer = -1) {
    WRec r;
    r.name = name;
    const bool plain = m.code == fitq::kPlain8;
    r.keys = common_keys(plain ? "plain8" : "packed", role, layer, {m.N, m.K});
    if (!plain) {
        const fitq::CodeInfo& ci = fitq::kCodes[m.code];
        mj::set(r.keys, "code", mj::make_string(ci.name));
        mj::set(r.keys, "effort", mj::make_string("1x"));
        mj::set(r.keys, "unit", mj::make_real(double(m.unit)));
        mj::set(r.keys, "centre", mj::make_real(double(ci.c256) / 256.0));
        mj::set(r.keys, "L", mj::make_int(ci.L));
        mj::set(r.keys, "kS", mj::make_int(ci.kS));
        mj::set(r.keys, "V", mj::make_int(4));
        r.parts.push_back({"streams", bytes_of(m.streams)});
    } else {
        r.parts.push_back({"u8", m.u8});
    }
    mj::set(r.keys, "rot_in", mj::make_int(m.rot_in));
    mj::set(r.keys, "rot_out", mj::make_int(m.rot_out));
    mj::set(r.keys, "sign_in", m.rot_in > 1 ? mj::make_string(sign_in) : mj::make_null());
    r.parts.push_back({"s_row", bytes_of(m.s_row)});
    if (m.rot_out > 1) r.parts.push_back({"out_signs", bytes_of(m.out_signs)});
    return r;
}

WRec rec_exact(const std::string& name, const char* dtype, std::vector<uint64_t> shape, std::vector<uint8_t> data,
               const char* role = "norms", int64_t layer = -1) {
    WRec r;
    r.name = name;
    r.keys = common_keys("exact", role, layer, shape);
    mj::set(r.keys, "dtype", mj::make_string(dtype));
    r.parts.push_back({"data", std::move(data)});
    return r;
}

WRec rec_int8row(const std::string& name, uint32_t R, uint32_t d, Rng& g, const char* role = "embedding") {
    WRec r;
    r.name = name;
    r.keys = common_keys("int8row", role, -1, {R, d});
    std::vector<uint8_t> u(size_t(R) * d);
    for (auto& b : u) b = uint8_t(g.u32());
    r.parts.push_back({"scale", bytes_of(rand_srow(g, R))});
    r.parts.push_back({"u8", u});
    return r;
}

// packedrow rows: random words with the tail pad bits cleared
std::vector<uint32_t> rand_packedrow(Rng& g, int code, uint32_t R, uint32_t d) {
    const uint32_t S = fitq::packedrow_stride_words(code, d);
    std::vector<uint32_t> w(size_t(R) * S);
    for (auto& x : w) x = g.u32();
    const uint32_t tail = d % 256;
    if (tail) {
        const fitq::CodeInfo& ci = fitq::kCodes[code];
        const uint32_t steps = tail / 4;
        const uint32_t tail_off = (d / 256) * ci.W;
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t* tw = w.data() + size_t(r) * S + tail_off;
            const uint32_t bits = steps * ci.kS_c;
            const uint32_t nw = (bits + 31) / 32;
            const uint32_t pad = 32 * nw - bits;
            if (pad) tw[nw - 1] &= ~((1u << pad) - 1u);
        }
    }
    return w;
}

WRec rec_packedrow(const std::string& name, int code, uint32_t R, uint32_t d, const std::vector<uint32_t>& streams,
                   Rng& g, const char* role = "table", int64_t layer = -1) {
    WRec r;
    r.name = name;
    r.keys = common_keys("packedrow", role, layer, {R, d});
    const fitq::CodeInfo& ci = fitq::kCodes[code];
    mj::set(r.keys, "code", mj::make_string(ci.name));
    mj::set(r.keys, "effort", mj::make_string("1x"));
    mj::set(r.keys, "unit", mj::make_real(double(kUnits[code])));
    mj::set(r.keys, "centre", mj::make_real(double(ci.c256) / 256.0));
    mj::set(r.keys, "L", mj::make_int(ci.L));
    mj::set(r.keys, "kS", mj::make_int(ci.kS));
    mj::set(r.keys, "V", mj::make_int(4));
    r.parts.push_back({"scale", bytes_of(rand_srow(g, R))});
    r.parts.push_back({"streams", bytes_of(streams)});
    return r;
}

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) { return bytes_of(v); }
std::vector<uint8_t> i64_bytes(const std::vector<int64_t>& v) { return bytes_of(v); }

// A small but complete synthetic qwen4_exp-shaped model.
struct Model {
    std::vector<WRec> recs;
    mj::Value meta = mj::make_object();
    MatData qkv, z, gu0, dn0, gu1, dn1, head;
    std::vector<uint32_t> sig_lin, sig_moe, sig_dn0, sig_dn1;
    std::vector<uint32_t> shard0, shard1;
};

Model make_model(uint64_t seed = 7) {
    Rng g(seed);
    Model M;
    const std::string L = "model.language_model.layers.";
    const uint32_t H = 256, F = 32;
    M.qkv = rand_mat(g, fitq::kT3, 128, H, 256, 128);
    M.z = rand_mat(g, fitq::kT4, 64, H, 256, 64);
    M.z.in_signs = M.qkv.in_signs;
    M.sig_lin = M.qkv.in_signs;
    M.recs.push_back(rec_signs("L0.in.linear_attn.in_proj_qkv", M.sig_lin, H, 256));
    M.recs.push_back(rec_matrix(L + "0.linear_attn.in_proj_qkv.weight", M.qkv, "L0.in.linear_attn.in_proj_qkv", "linear_attn", 0));
    M.recs.push_back(rec_matrix(L + "0.linear_attn.in_proj_z.weight", M.z, "L0.in.linear_attn.in_proj_qkv", "linear_attn", 0));
    M.recs.push_back(rec_exact(L + "0.linear_attn.A_log", "F32", {4}, f32_bytes({0.1f, 0.2f, 0.3f, 0.4f}), "exact_misc", 0));
    // routed experts with different codes (gate_up t2 / down t6; gate_up plain8 / down t3p5)
    M.gu0 = rand_mat(g, fitq::kT2, 2 * F, H, 256, 32);
    M.gu1 = rand_mat(g, fitq::kPlain8, 2 * F, H, 256, 32);
    M.gu1.in_signs = M.gu0.in_signs;
    M.sig_moe = M.gu0.in_signs;
    M.dn0 = rand_mat(g, fitq::kT6, H, F, 32, 128);
    M.dn1 = rand_mat(g, fitq::kT3p5, H, F, 16, 1);
    M.sig_dn0 = M.dn0.in_signs;
    M.sig_dn1 = M.dn1.in_signs;
    M.recs.push_back(rec_signs("L1.in.mlp.experts.0.gate_up", M.sig_moe, H, 256));
    M.recs.push_back(rec_signs("L1.in.mlp.experts.0.down", M.sig_dn0, F, 32));
    M.recs.push_back(rec_signs("L1.in.mlp.experts.1.down", M.sig_dn1, F, 16));
    M.recs.push_back(rec_matrix(L + "1.mlp.experts.0.gate_up", M.gu0, "L1.in.mlp.experts.0.gate_up", "experts", 1));
    M.recs.push_back(rec_matrix(L + "1.mlp.experts.1.gate_up", M.gu1, "L1.in.mlp.experts.0.gate_up", "experts", 1));
    M.recs.push_back(rec_matrix(L + "1.mlp.experts.0.down", M.dn0, "L1.in.mlp.experts.0.down", "experts", 1));
    M.recs.push_back(rec_matrix(L + "1.mlp.experts.1.down", M.dn1, "L1.in.mlp.experts.1.down", "experts", 1));
    M.recs.push_back(rec_exact(L + "1.mlp.gate.weight", "BF16", {2, H}, std::vector<uint8_t>(2 * 2 * H, 0x3F), "router", 1));
    M.recs.push_back(rec_exact(L + "1.attn_hyper_connection.hc_norm.weight", "F32", {H},
                               f32_bytes(std::vector<float>(H, 0.5f)), "norms", 1));
    // head plain8 rot_out 1; embedding int8row
    M.head = rand_mat(g, fitq::kPlain8, 64, H, 1, 1);
    M.recs.push_back(rec_matrix("lm_head.weight", M.head, "", "head"));
    M.recs.push_back(rec_int8row("model.language_model.embed_tokens.weight", 64, H, g));
    M.recs.push_back(rec_exact("model.language_model.norm.weight", "F32", {H}, f32_bytes(std::vector<float>(H, 1.0f))));
    M.recs.push_back(rec_exact("model.language_model.hyper_connection_mixer.hc_norm.weight", "F32", {H},
                               f32_bytes(std::vector<float>(H, 1.0f)), "mixer_final"));
    // n-gram table: 2 shards (packedrow t2p5 d=160 with pad bits, and t3p5 d=160)
    M.shard0 = rand_packedrow(g, fitq::kT2p5, 8, 160);
    M.shard1 = rand_packedrow(g, fitq::kT3p5, 8, 160);
    M.recs.push_back(rec_packedrow(L + "0.ple.ple_embedding.ngram_embedding.shard_0.weight", fitq::kT2p5, 8, 160, M.shard0, g, "table", 0));
    M.recs.push_back(rec_packedrow(L + "0.ple.ple_embedding.ngram_embedding.shard_1.weight", fitq::kT3p5, 8, 160, M.shard1, g, "table", 0));
    std::vector<int64_t> mult = {1, 3, 5}, offs, sizes;
    for (int h = 0; h < 16; ++h) {
        offs.push_back(h);
        sizes.push_back(1);
    }
    M.recs.push_back(rec_exact(L + "0.ple.ple_embedding.layer_multipliers", "I64", {3}, i64_bytes(mult), "table_const", 0));
    M.recs.push_back(rec_exact(L + "0.ple.ple_embedding.ngram_heads_offsets", "I64", {16}, i64_bytes(offs), "table_const", 0));
    M.recs.push_back(rec_exact(L + "0.ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {16}, i64_bytes(sizes), "table_const", 0));
    // an unknown vision record (skipped by the reader, still layout/sha checked)
    {
        WRec r;
        r.name = "model.visual.blocks.0.hologram";
        r.keys = common_keys("hologram", "vision", -1, {4});
        r.parts.push_back({"data", std::vector<uint8_t>(16, 1)});
        M.recs.push_back(r);
    }
    // meta.model with an HF config
    const char* cfg = R"({"model_type":"qwen4_exp","image_token_id":99,"text_config":{
        "hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,
        "max_position_embeddings":4096,"rms_norm_eps":1e-06,"layer_types":["linear_attention","full_attention"],
        "linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_num_key_heads":2,
        "linear_num_value_heads":4,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,
        "num_experts":2,"num_experts_per_tok":1,"hc_count":4,"hc_lowrank":8,"indexer_n_heads":4,
        "indexer_head_dim":16,"indexer_budget":64,"indexer_compress_ratio":4,"ple_layer_ids":[1],
        "ple_embed_dim":256,"ngram_size":3,"heads_per_ngram":8,"ple_conv_kernel_size":4,"eos_token_id":7,
        "bos_token_id":7,"partial_rotary_factor":0.25,
        "rope_parameters":{"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000}}})";
    mj::Value model = mj::make_object();
    mj::set(model, "model_type", mj::make_string("qwen4_exp"));
    mj::set(model, "config", mj::parse(cfg));
    mj::set(M.meta, "model", model);
    return M;
}

fitq::OpenOptions strict_open_opts() {
    fitq::OpenOptions o;
    o.verify_gaps = true;
    o.verify_values = true;
    return o;
}

std::string open_error(const std::string& path, const fitq::OpenOptions& o = {}) {
    try {
        fitq::FitqFile::open(path, o);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void expect_refused(const std::string& tag, const std::vector<uint8_t>& file, const char* substr,
                    const fitq::OpenOptions& o = strict_open_opts()) {
    const std::string path = save("neg_" + tag, file);
    const std::string err = open_error(path, o);
    if (err.empty()) {
        fail("negative '" + tag + "': file was accepted");
    } else if (err.find(substr) == std::string::npos) {
        fail("negative '" + tag + "': error '" + err + "' does not mention '" + substr + "'");
    } else {
        std::printf("       refused %-22s -> %s\n", tag.c_str(), err.substr(err.find(": ", 7) + 2).c_str());
    }
}

} // namespace

// ===========================================================================
// §6.8 test vectors
// ===========================================================================
EMBER_TEST(spec_vectors_6_8) {
    const auto vecs = parse_vectors();
    expect_eq(vecs.size(), 19, "number of §6.8 vectors");
    int ok = 0;
    const auto xs = xorshift_words(48);
    for (const auto& v : vecs) {
        const int code = fitq::code_by_name(v.code.c_str());
        const std::string tag = v.code + " ring " + std::to_string(v.ring);
        if (code < 0) {
            fail("unknown code in vectors: " + v.code);
            continue;
        }
        expect_eq(v.words.size(), fitq::ring_words(code, v.ring), (tag + ": word count").c_str());
        if (v.ring == 256) {
            // the 256-value tile words are the xorshift32 sequence
            expect_true(std::equal(v.words.begin(), v.words.end(), xs.begin()), tag + ": words == xorshift32");
        }
        expect_eq(uint64_t(fitq::check_pad_bits(code, v.words.data(), v.ring)), 0, (tag + ": pad bits").c_str());
        std::vector<uint8_t> q(v.ring);
        fitq::decode_ring(code, v.words.data(), v.ring, q.data());
        bool good = true;
        for (size_t k = 0; k < v.qprefix.size(); ++k) good &= q[k] == v.qprefix[k];
        uint64_t sum = 0;
        uint32_t check = 0;
        for (uint32_t p = 0; p < v.ring; ++p) {
            sum += q[p];
            check += (p + 1) * uint32_t(q[p]);
        }
        good &= sum == v.sum && check == v.check;
        if (v.ring == 256) {
            uint8_t qf[256];
            fitq::decode_tile(code, v.words.data(), qf);
            good &= std::equal(qf, qf + 256, q.begin());
        }
        if (v.has_unit) {
            const float unit = fitq::bits_to_f32(v.unit_bits);
            expect_eq(v.wbits.size(), 8, (tag + ": w count").c_str());
            for (size_t k = 0; k < v.wbits.size(); ++k) {
                good &= fitq::f32_to_bits(fitq::packed_weight(code, q[k], unit, v.srow)) == v.wbits[k];
            }
            expect_eq(fitq::f32_to_bits(kUnits[code]), v.unit_bits, (tag + ": default unit bits").c_str());
        }
        if (!good) fail("vector " + tag + " does not reproduce");
        else ++ok;
    }
    std::printf("       §6.8 vectors reproduced bit-exactly: %d/%zu (q prefix, sum, check, w[0:8])\n", ok, vecs.size());
}

EMBER_TEST(all_zero_invariant) {
    int n = 0;
    for (int c = 0; c < 7; ++c) {
        for (uint32_t ring = 32; ring <= 256; ring += 32) {
            std::vector<uint32_t> w(fitq::ring_words(c, ring), 0u);
            std::vector<uint8_t> q(ring, 0xFF);
            fitq::decode_ring(c, w.data(), ring, q.data());
            expect_true(std::all_of(q.begin(), q.end(), [](uint8_t x) { return x == 0; }),
                        std::string(fitq::kCodes[c].name) + " ring " + std::to_string(ring));
            ++n;
        }
        std::vector<uint32_t> w(fitq::kCodes[c].W, 0u);
        uint8_t q[256];
        fitq::decode_tile(c, w.data(), q);
        expect_true(std::all_of(q, q + 256, [](uint8_t x) { return x == 0; }), "tile fast path");
    }
    std::printf("       all-zero streams decode to 0 for 7 codes x %d rings + fast tile path\n", n / 7);
}

EMBER_TEST(packedrow_pad_bits) {
    const auto vecs = parse_vectors();
    int rejected = 0;
    for (const auto& v : vecs) {
        const int code = fitq::code_by_name(v.code.c_str());
        if (v.ring == 256) continue;
        const uint32_t nw = fitq::ring_words(code, v.ring);
        const fitq::CodeInfo& ci = fitq::kCodes[code];
        const uint32_t steps = v.ring / 4;
        const uint32_t cbits = steps * ci.kS_c;
        const uint32_t cw = (cbits + 31) / 32;
        const uint32_t pad = 32 * cw - cbits;
        if (!pad) continue; // this code fills whole words at this ring
        std::vector<uint32_t> w = v.words;
        w[cw - 1] |= 1u; // lowest pad bit
        expect_true(fitq::check_pad_bits(code, w.data(), v.ring) != 0, v.code + " ring pad detection");
        // as a packedrow row
        const uint16_t scale = 0x3C00;
        std::vector<float> out(v.ring);
        const bool okrow = fitq::decode_packedrow_row(code, w.data(), &scale, 1.0f, v.ring, 0, out.data());
        expect_true(!okrow, v.code + " decode_packedrow_row refuses pad bits");
        const bool okclean = fitq::decode_packedrow_row(code, v.words.data(), &scale, 1.0f, v.ring, 0, out.data());
        expect_true(okclean, v.code + " clean row decodes");
        ++rejected;
        (void)nw;
    }
    expect_eq(uint64_t(rejected), 4, "rings with pad bits (t2p5 r160/r32, t3p5 r160/r32)");
    std::printf("       non-zero tail pad bits refused on %d/4 padded rings\n", rejected);
}

// ===========================================================================
// §7 rotation
// ===========================================================================
EMBER_TEST(hadamard_round_trip_7_4) {
    Rng g(11);
    const uint32_t n = 4096;
    std::vector<uint32_t> s = rand_signs(g, n);
    double worst = 0;
    for (uint32_t b = 2; b <= 4096; b <<= 1) {
        std::vector<float> x(n), y(n);
        for (auto& v : x) v = g.uniform(-3.f, 3.f);
        y = x;
        fitq::rotate(y.data(), n, s.data(), b);
        fitq::unrotate(y.data(), n, s.data(), b);
        double mx = 0, err = 0;
        for (uint32_t i = 0; i < n; ++i) {
            mx = std::max(mx, std::fabs(double(x[i])));
            err = std::max(err, std::fabs(double(y[i]) - double(x[i])));
        }
        worst = std::max(worst, err / mx);
    }
    // The runtime path is fp32 (24 butterfly stages at b = 4096): informational bound 2^-20.
    // The NORMATIVE §7.4 rule (2^-22 per row) is on the fp64 original-basis weight, below.
    std::printf("       fp32 runtime R^-1(R(x)) worst error / max|x| over b=2..4096: %.3g (gate 2^-20 = %.3g)\n",
                worst, std::ldexp(1.0, -20));
    expect_true(worst <= std::ldexp(1.0, -20), "fp32 round trip within 2^-20 of max|x|");

    // §7.4: random original W -> stored W~ = V W U^T (fp64, rounded once) -> reader's original
    // basis must match W row by row within 2^-22 * max|W_row|.
    struct Cfg {
        uint32_t rout, rin, N;
    };
    int s74 = 0;
    for (const Cfg& cfg : std::vector<Cfg>{{64, 128, 128}, {128, 4096, 128}, {16, 1, 64}, {1, 64, 32}}) {
        const uint32_t rin = cfg.rin, rout = cfg.rout;
        const uint32_t N = cfg.N, K = std::max<uint32_t>(rin, 64);
        std::vector<uint32_t> si = rand_signs(g, K), so = rand_signs(g, N);
        std::vector<double> W(size_t(N) * K);
        for (auto& v : W) v = double(g.uniform(-1.f, 1.f));
        std::vector<float> Wf(W.begin(), W.end());
        // W~ = had_out diag(so) W diag(si) had_in   (rotate rows by R_in, columns by R_out)
        std::vector<double> T(W.begin(), W.end());
        // independent fp64 transform: dense +-1 matrix for b <= 128, recursive Sylvester split above
        std::function<void(double*, uint32_t, uint32_t)> wht = [&](double* v, uint32_t stride, uint32_t b) {
            if (b <= 128) {
                std::vector<double> tmp(b);
                for (uint32_t i = 0; i < b; ++i) {
                    double acc = 0;
                    for (uint32_t j = 0; j < b; ++j) {
                        const double x = v[size_t(j) * stride];
                        acc += (__builtin_popcount(i & j) & 1) ? -x : x;
                    }
                    tmp[i] = acc;
                }
                for (uint32_t i = 0; i < b; ++i) v[size_t(i) * stride] = tmp[i];
                return;
            }
            const uint32_t hb = b / 2; // H_b = [[H, H], [H, -H]]
            wht(v, stride, hb);
            wht(v + size_t(hb) * stride, stride, hb);
            for (uint32_t i = 0; i < hb; ++i) {
                const double a = v[size_t(i) * stride], c = v[size_t(i + hb) * stride];
                v[size_t(i) * stride] = a + c;
                v[size_t(i + hb) * stride] = a - c;
            }
        };
        auto had = [&](double* v, uint32_t len, uint32_t stride, uint32_t b) {
            for (uint32_t base = 0; base < len; base += b) {
                double* blk = v + size_t(base) * stride;
                wht(blk, stride, b);
                for (uint32_t i = 0; i < b; ++i) blk[size_t(i) * stride] /= std::sqrt(double(b));
            }
        };
        for (uint32_t r = 0; r < N; ++r) {
            double* row = T.data() + size_t(r) * K;
            for (uint32_t c = 0; c < K; ++c) {
                if (rin > 1 && fitq::sign_bit(si.data(), c)) row[c] = -row[c];
            }
            if (rin > 1) had(row, K, 1, rin);
        }
        for (uint32_t c = 0; c < K; ++c) {
            for (uint32_t r = 0; r < N; ++r) {
                if (rout > 1 && fitq::sign_bit(so.data(), r)) T[size_t(r) * K + c] = -T[size_t(r) * K + c];
            }
            if (rout > 1) had(T.data() + c, N, K, rout);
        }
        std::vector<float> Tf(T.begin(), T.end());
        const std::vector<float> back = fitq::original_basis_from_rotated(
            Tf, N, K, rin > 1 ? si.data() : nullptr, rin, rout > 1 ? so.data() : nullptr, rout);
        bool rows_ok = true;
        for (uint32_t r = 0; r < N; ++r) {
            double mx = 0, err = 0;
            for (uint32_t c = 0; c < K; ++c) mx = std::max(mx, std::fabs(double(Wf[size_t(r) * K + c])));
            for (uint32_t c = 0; c < K; ++c) {
                err = std::max(err, std::fabs(double(back[size_t(r) * K + c]) - double(Wf[size_t(r) * K + c])));
            }
            rows_ok &= err <= std::ldexp(1.0, -22) * mx;
        }
        expect_true(rows_ok, "§7.4 per-row rule rot_out=" + std::to_string(rout) + " rot_in=" + std::to_string(rin));
        if (rows_ok) ++s74;
    }
    std::printf("       §7.4 W -> W~ (fp32) -> original_basis: per-row <= 2^-22 * max|row| in %d/4 rotation configs\n", s74);
}

EMBER_TEST(json_hardening) {
    EXPECT_THROW_MSG([] { mj::parse(R"({"a":1,"a":2})"); }, "duplicate object key", "duplicate key");
    EXPECT_THROW_MSG([] { mj::parse(R"({"a":01})"); }, "leading zero", "leading zero");
    EXPECT_THROW_MSG([] { mj::parse("{\"a\":\"\x01\"}"); }, "control character", "control char");
    EXPECT_THROW_MSG([] { mj::parse(R"({"a":"\ud800"})"); }, "surrogate", "lone surrogate");
    EXPECT_THROW_MSG([] { mj::parse("{\"a\":\"\xC3\"}"); }, "UTF-8", "bad utf-8");
    EXPECT_THROW_MSG([] { mj::parse(R"({"a":1} x)"); }, "trailing", "trailing");
    const mj::Value v = mj::parse("{\"i\":30,\"r\":30.0,\"big\":123456789012345678901234567890,\"s\":\"\\u00e9\"}");
    expect_true(v.find("i")->is_int() && v.find("r")->is_real(), "30 != 30.0");
    expect_true(!v.find("big")->int_fits && v.find("big")->s == "123456789012345678901234567890", "big int digits");
    expect_true(v.find("s")->s == "\xC3\xA9", "escape unescapes to UTF-8");
    expect_eq_str(mj::canonical(v), "{\"big\":123456789012345678901234567890,\"i\":30,\"r\":30.0,\"s\":\"\\u00e9\"}",
                  "canonical");
    expect_eq_str(mj::real_repr(1e-05), "1e-05", "repr 1e-05");
    expect_eq_str(mj::real_repr(0.0001), "0.0001", "repr 0.0001");
    expect_eq_str(mj::real_repr(1e16), "1e+16", "repr 1e16");
    expect_eq_str(mj::real_repr(1e15), "1000000000000000.0", "repr 1e15");
    expect_eq_str(mj::real_repr(126.35546875), "126.35546875", "repr centre");
    expect_eq_str(mj::real_repr(double(0.01878814958035946f)), "0.01878814958035946", "repr unit t2");
    const std::string src = R"({"x":[1,2,{"y":true}],"z":null})";
    const mj::Value w = mj::parse(src);
    const mj::Value* x = w.find("x");
    expect_eq_str(src.substr(x->begin, x->end - x->begin), R"([1,2,{"y":true}])", "raw slice");
    expect_eq_str(Sha256::hex(std::string("abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                  "sha256(abc)");
    expect_eq_str(Sha256::hex(std::string(1000, 'a')),
                  "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3", "sha256(1000 a)");
}

// ===========================================================================
// Container: positive
// ===========================================================================
EMBER_TEST(container_model_folder) {
    Model M = make_model();
    WOpts o;
    o.meta_extra = M.meta;
    const std::vector<uint8_t> file = write_fitq(M.recs, o);
    const std::string path = save("model_ok", file);
    const std::string dir = fs::path(path).parent_path().string();
    // folder resolution + payload verification
    fitq::OpenOptions oo;
    oo.verify_payload_sha256 = true;
    auto f = fitq::FitqFile::open(dir, oo);
    expect_eq(f->records().size(), M.recs.size(), "record count");
    expect_eq(f->file_size(), file.size(), "file size");
    expect_eq(f->payload_offset() % 64, 0, "payload alignment");
    const auto sk = f->skipped();
    expect_true(sk.size() == 1 && sk[0].first == "model.visual.blocks.0.hologram", "unknown vision record skipped");

    // matrices decode to the exact rotated weights that were written
    const fitq::MatrixView qv = f->matrix("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
    expect_true(qv.code == fitq::kT3 && qv.N == 128 && qv.K == 256 && qv.rot_in == 256 && qv.rot_out == 128, "qkv view");
    expect_true(std::memcmp(qv.in_signs, M.sig_lin.data(), M.sig_lin.size() * 4) == 0, "sign_in resolved");
    const auto a = fitq::rotated_basis(qv), b = fitq::rotated_basis(M.qkv.view());
    expect_true(a == b, "rotated basis identical");

    // WeightSource
    auto ws = open_weight_source(dir, true);
    expect_true(ws->kind() == ContainerKind::Fitq, "kind fitq");
    expect_true(ws->norm_needs_plus_one() && ws->gdn_v_grouped() && ws->ssm_a_is_alog(), "fitq semantic flags");
    const std::map<std::string, WeightCodec> want = {
        {"blk.0.attn_qkv.weight", WeightCodec::FitqT3},
        {"blk.0.attn_gate.weight", WeightCodec::FitqT4},
        {"blk.0.ssm_a", WeightCodec::F32},
        {"blk.1.exp.0.gate_up", WeightCodec::FitqT2},
        {"blk.1.exp.1.gate_up", WeightCodec::FitqPlain8},
        {"blk.1.exp.0.down", WeightCodec::FitqT6},
        {"blk.1.exp.1.down", WeightCodec::FitqT3p5},
        {"blk.1.ffn_gate_inp.weight", WeightCodec::BF16},
        {"blk.1.hc_attn_norm.weight", WeightCodec::F32},
        {"output.weight", WeightCodec::FitqPlain8},
        {"token_embd.weight", WeightCodec::FitqInt8Row},
        {"output_norm.weight", WeightCodec::F32},
        {"output_hc_norm.weight", WeightCodec::F32},
        {"per_layer_token_embd.shard_0.weight", WeightCodec::FitqPackedRow},
        {"per_layer_token_embd.shard_1.weight", WeightCodec::FitqPackedRow},
        {"blk.0.ple_hash.layer_multipliers", WeightCodec::I64},
    };
    for (const auto& [name, codec] : want) {
        const TensorDesc* d = ws->find_tensor(name);
        if (!d) {
            fail("canonical tensor missing: " + name);
            continue;
        }
        expect_true(d->codec == codec, name + " codec " + weight_codec_name(d->codec));
    }
    const TensorDesc* e = ws->find_tensor("token_embd.weight");
    expect_true(e && e->ne[0] == 256 && e->ne[1] == 64 && e->n_dims == 2, "GGML ne order");
    const WeightView gv = ws->tensor_view("blk.1.exp.0.down");
    expect_true(gv.rot_in == 32 && gv.rot_out == 128 && gv.sign_in_name == "L1.in.mlp.experts.0.down", "down view");
    expect_true(std::memcmp(gv.data, M.dn0.streams.data(), gv.nbytes) == 0 && gv.nbytes == M.dn0.streams.size() * 4,
                "view bytes");
    expect_true(gv.file_offset % 64 == 0 && gv.file_path != nullptr, "O_DIRECT location");
    {
        std::ifstream in(gv.file_path, std::ios::binary);
        in.seekg(std::streamoff(gv.file_offset));
        std::vector<uint8_t> buf(64);
        in.read(reinterpret_cast<char*>(buf.data()), 64);
        expect_true(std::memcmp(buf.data(), gv.data, 64) == 0, "file_offset points at the part");
    }
    uint32_t sn = 0;
    uint16_t sb = 0;
    expect_true(ws->find_signs("L1.in.mlp.experts.0.gate_up", &sn, &sb) != nullptr && sn == 256 && sb == 256, "find_signs");
    const auto shards = ws->ngram_table_shards();
    expect_eq(shards.size(), 2, "ngram shards");
    if (shards.size() == 2) {
        expect_true(shards[0].row_code == WeightCodec::FitqT2p5 && shards[1].row_code == WeightCodec::FitqT3p5, "shard codes");
        std::vector<float> row(160);
        const bool ok = fitq::decode_packedrow_row(fitq::kT2p5, reinterpret_cast<const uint32_t*>(shards[0].data),
                                                   shards[0].s_row, shards[0].unit, 160, 3, row.data());
        expect_true(ok, "shard row decodes (clean pad bits)");
    }
    const ModelSpec s = ws->build_model_spec();
    expect_true(s.arch == "qwen4exp" && s.hidden == 256 && s.n_layers == 2 && s.vocab == 64, "spec basics");
    expect_true(s.layers[0] == LayerKind::Gdn && s.layers[1] == LayerKind::Qsa, "layer kinds");
    expect_true(s.ple.present && s.ple.layer == 0 && s.ple.head_dim == 16 && s.ple.n_heads == 16, "ple");
    expect_true(s.ple.layer_multipliers.size() == 3 && s.ple.layer_multipliers[2] == 5, "table_const multipliers");
    expect_true(s.rope_dims == 16 && s.rope_theta == 1e7 && s.compress_ratios[1] == 4, "rope / compress");
    expect_true(s.gdn_v_heads == 4 && s.gdn_qk_heads == 2 && s.gdn_head_dim == 32, "gdn dims");
    expect_true(s.has_output && !s.tied_output && s.eos_token_id == 7, "head / eos");
    expect_true(ws->detect_chat_template() == ChatTemplate::FlashNext, "chat template");
    expect_eq(ws->weights_fingerprint(), std::stoull(f->weights_sha256().substr(0, 16), nullptr, 16), "fingerprint");
    std::printf("       model folder: %zu records (%zu skipped), %zu canonical tensors, spec: %s\n",
                f->records().size(), sk.size(), ws->tensors().size(), "ok");
}

EMBER_TEST(gguf_adapter) {
    const std::string p = tmpdir() + "/simple.gguf";
    write_file(p, make_simple_gguf());
    auto ws = open_weight_source(p);
    expect_true(ws->kind() == ContainerKind::Gguf, "kind gguf");
    expect_true(!ws->norm_needs_plus_one() && !ws->gdn_v_grouped() && !ws->ssm_a_is_alog(), "gguf flags");
    expect_eq(ws->tensors().size(), 2, "gguf tensors");
    const WeightView v = ws->tensor_view("t.a");
    expect_true(v.codec == WeightCodec::F32 && v.ne[0] == 4 && v.ne[1] == 3 && v.nbytes == 48, "gguf view");
    expect_true(v.data && v.data[0] == 3, "gguf bytes");
    expect_true(ws->as_gguf() != nullptr && ws->weights_fingerprint() != 0, "gguf handle + fingerprint");
    expect_true(open_weight_source(p)->weights_fingerprint() == ws->weights_fingerprint(), "stable fingerprint");
    const std::string bad = tmpdir() + "/bad.bin";
    write_file(bad, std::vector<uint8_t>(32, 7));
    EXPECT_THROW_MSG([&] { open_weight_source(bad); }, "bad magic", "factory refuses unknown magic");
}

EMBER_TEST(weight_cache_identity_and_admission) {
    // Same descriptors, differing only in sampled payload bytes must not alias (a
    // same-architecture fine-tune swapped in place); identical inputs must match.
    TensorDesc d0;
    d0.name = "t.a";
    d0.source_name = "t.a";
    d0.n_dims = 2;
    d0.ne[0] = 4;
    d0.ne[1] = 3;
    d0.codec = WeightCodec::F32;
    d0.nbytes = 48;
    TensorDesc d1 = d0;
    d1.name = "t.b";
    d1.source_name = "t.b";
    d1.nbytes = 20;
    const std::vector<TensorDesc> descs{d0, d1};
    const std::vector<uint8_t> s0{1, 2, 3, 4};
    const std::vector<uint8_t> s1{9, 9, 9};
    const std::vector<uint8_t> s1_other{9, 9, 8};
    auto ident = [&](const std::vector<TensorDesc>& ds, const std::vector<uint8_t>& b1) {
        return weight_cache_identity(ds, {{s0.data(), s0.size()}, {b1.data(), b1.size()}});
    };
    expect_true(ident(descs, s1) == ident(descs, s1), "identical descriptors+samples match");
    expect_true(ident(descs, s1) != ident(descs, s1_other), "differing sampled byte changes identity");
    std::vector<TensorDesc> descs2 = descs;
    descs2[1].nbytes = 21;
    expect_true(ident(descs2, s1) != ident(descs, s1), "differing descriptor changes identity");

    // Pre-capture admission: fits RAM, fits only SSD, fits nowhere.
    expect_true(prefix_capture_disposition(100, 200, false, 0) == PrefixCaptureDisposition::Ram,
                "admission: fits RAM");
    expect_true(prefix_capture_disposition(300, 200, true, 1000) == PrefixCaptureDisposition::Ssd,
                "admission: over RAM, fits SSD");
    expect_true(prefix_capture_disposition(300, 200, false, 0) == PrefixCaptureDisposition::Reject,
                "admission: over RAM, no SSD");
    expect_true(prefix_capture_disposition(3000, 200, true, 1000) == PrefixCaptureDisposition::Reject,
                "admission: over RAM and SSD budgets");
    expect_true(prefix_capture_disposition(300, 0, true, 0) == PrefixCaptureDisposition::Ssd,
                "admission: zero RAM budget is SSD-only");
}

// ===========================================================================
// Container: §11.1 negatives
// ===========================================================================
EMBER_TEST(container_negatives_11_1) {
    Model M = make_model();
    auto build = [&](const WOpts& o, std::function<void(std::vector<WRec>&)> mut = nullptr) {
        std::vector<WRec> r = M.recs;
        if (mut) mut(r);
        WOpts oo = o;
        oo.meta_extra = M.meta;
        return write_fitq(r, oo);
    };
    auto find_rec = [](std::vector<WRec>& r, const std::string& n) -> WRec& {
        for (auto& x : r) {
            if (x.name == n) return x;
        }
        throw std::runtime_error("no record " + n);
    };
    const std::string QKV = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    int n = 0;
    auto neg = [&](const std::string& tag, const std::vector<uint8_t>& f, const char* sub,
                   const fitq::OpenOptions& o = strict_open_opts()) {
        expect_refused(tag, f, sub, o);
        ++n;
    };
    { WOpts o; o.magic = "FITX"; neg("bad_magic", build(o), "magic"); }
    { WOpts o; o.container_version = 2; neg("container_version", build(o), "container version"); }
    { WOpts o; o.bad_header_len = true; neg("header_len_past_eof", build(o), "header length"); }
    { WOpts o; o.bad_padding = true; neg("padding_not_minimal", build(o), "padding is not minimal"); }
    { WOpts o; o.dup_key = true; neg("duplicate_json_key", build(o), "duplicate object key"); }
    { WOpts o; o.extra_top_key = true; neg("extra_top_level_key", build(o), "top-level key"); }
    { WOpts o; o.header_version_real = true; neg("version_not_integer", build(o), "version"); }
    { WOpts o; o.corrupt_signature = true; neg("bad_signature", build(o), "meta.signature"); }
    { WOpts o; o.corrupt_weights_sha = true; neg("bad_weights_sha256", build(o), "meta.weights_sha256"); }
    { WOpts o; o.upper_hex_weights = true; neg("uppercase_hash", build(o), "lowercase hex"); }
    { WOpts o; o.drop_one_tensor_sha = true; neg("tensor_sha256_names", build(o), "meta.tensor_sha256"); }
    {
        std::vector<uint8_t> f = build(WOpts{});
        const std::string path0 = save("tmp_sha", f);
        auto ff = fitq::FitqFile::open(path0);
        const fitq::Record& r = ff->require(QKV);
        const uint64_t at = ff->part_file_offset(r, "streams") + 5;
        ff.reset();
        f[size_t(at)] ^= 0x10;
        fitq::OpenOptions vo;
        vo.verify_payload_sha256 = true;
        neg("bad_tensor_sha256", f, "meta.tensor_sha256", vo);
        // without the payload pass the (header-valid) file opens; the payload check is explicit
        const std::string lazy = save("lazy_sha", f);
        expect_true(open_error(lazy).empty(), "header-only open does not read the payload");
        auto lf = fitq::FitqFile::open(lazy);
        EXPECT_THROW_MSG([&] { lf->verify_payload(4); }, "does not match", "explicit verify_payload");
    }
    { WOpts o; o.misalign = true; neg("misaligned_part", build(o), "misaligned"); }
    { WOpts o; o.nonzero_gap = true; neg("nonzero_gap", build(o), "non-zero gap"); }
    { WOpts o; o.trailing = true; neg("trailing_bytes", build(o), "trailing bytes"); }
    { WOpts o; o.drop_names = true; neg("missing_meta_names", build(o), "meta.names"); }
    { WOpts o; o.names_three = true; neg("names_three_keys", build(o), "meta.names"); }
    { WOpts o; o.add_sizes = true; neg("meta_sizes", build(o), "meta.sizes"); }
    {
        WOpts o;
        o.partial = true;
        neg("partial_file", build(o), "meta.partial");
        fitq::OpenOptions ap;
        ap.allow_partial = true;
        expect_true(open_error(save("partial_ok", build(o)), ap).empty(), "allow_partial opens a partial file");
    }
    neg("sign_in_null", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "sign_in", mj::make_null()); }),
        "sign_in");
    neg("sign_in_dangling", build(WOpts{}, [&](auto& r) {
            mj::set(find_rec(r, QKV).keys, "sign_in", mj::make_string("nope"));
        }), "names no signs record");
    neg("rot_in_not_pow2", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "rot_in", mj::make_int(96)); }),
        "rot_in");
    neg("zero_row_scale", build(WOpts{}, [&](auto& r) {
            auto& p = find_rec(r, QKV).parts;
            for (auto& x : p) {
                if (x.name == "s_row") { x.bytes[2] = 0; x.bytes[3] = 0; }
            }
        }), "row scale");
    neg("unit_not_fp32", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "unit", mj::make_real(0.1)); }),
        "unit");
    neg("unit_integer", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "unit", mj::make_int(1)); }),
        "unit");
    neg("centre_mismatch", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "centre", mj::make_real(1.5)); }),
        "centre");
    neg("kS_mismatch", build(WOpts{}, [&](auto& r) { mj::set(find_rec(r, QKV).keys, "kS", mj::make_int(10)); }), "kS");
    neg("part_wrong_size", build(WOpts{}, [&](auto& r) {
            auto& p = find_rec(r, QKV).parts;
            for (auto& x : p) {
                if (x.name == "s_row") x.bytes.resize(x.bytes.size() - 2);
            }
        }), "wrong size");
    neg("out_signs_with_rot1", build(WOpts{}, [&](auto& r) {
            find_rec(r, "lm_head.weight").parts.push_back({"out_signs", std::vector<uint8_t>(8, 0)});
        }), "present with rot_out = 1");
    neg("unused_sign_bits", build(WOpts{}, [&](auto& r) {
            auto& s = find_rec(r, "L1.in.mlp.experts.1.down");
            mj::set(s.keys, "n", mj::make_int(16));
            mj::Value sh = mj::make_array();
            sh.arr.push_back(mj::make_int(16));
            mj::set(s.keys, "shape", sh);
            s.parts[0].bytes = bytes_of(std::vector<uint32_t>{0xFFFFFFFFu});
        }), "signs n != K");
    neg("unused_sign_bits_signs", build(WOpts{}, [&](auto& r) {
            WRec s = rec_signs("ZZ.extra.signs", std::vector<uint32_t>{0x00010000u}, 16, 16);
            r.push_back(s);
        }), "unused sign bits");
    neg("shape_not_mult16", build(WOpts{}, [&](auto& r) {
            mj::Value sh = mj::make_array();
            sh.arr.push_back(mj::make_int(120));
            sh.arr.push_back(mj::make_int(256));
            mj::set(find_rec(r, QKV).keys, "shape", sh);
        }), "shape");
    neg("record_key_wrong_type", build(WOpts{}, [&](auto& r) {
            mj::set(find_rec(r, QKV).keys, "layer", mj::make_string("0"));
        }), "layer");
    neg("bool_byte", build(WOpts{}, [&](auto& r) {
            r.push_back(rec_exact("zz.flags", "BOOL", {4}, std::vector<uint8_t>{0, 1, 2, 0}));
        }), "BOOL");
    {
        // packedrow pad bits live in the payload: refused by the payload pass
        fitq::OpenOptions vo;
        vo.verify_payload_sha256 = true;
        neg("packedrow_pad_bits", build(WOpts{}, [&](auto& r) {
                auto& s = find_rec(r, "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight");
                for (auto& p : s.parts) {
                    if (p.name == "streams") p.bytes[12 * 4] |= 0x01; // word 12 of row 0: low pad bits of t2p5 r160
                }
            }), "pad bit", vo);
    }
    // unknown record needed by the text model -> FitqWeightSource refuses by name
    {
        const auto f = build(WOpts{}, [&](auto& r) {
            WRec u;
            u.name = "model.language_model.layers.1.mlp.mystery";
            u.keys = common_keys("quantum", "mlp", 1, {4});
            u.parts.push_back({"data", std::vector<uint8_t>(4, 0)});
            r.push_back(u);
        });
        const std::string p = save("unknown_needed", f);
        expect_true(open_error(p).empty(), "FitqFile lists an unknown record");
        EXPECT_THROW_MSG([&] { fitq::open_fitq_weight_source(p); }, "unknown record needed", "unknown needed");
        ++n;
    }
    // folder with two .fitq files
    {
        const std::string d = tmpdir() + "/two_files";
        fs::create_directories(d);
        write_file(d + "/a.fitq", build(WOpts{}));
        write_file(d + "/b.fitq", build(WOpts{}));
        const std::string err = open_error(d);
        expect_true(err.find("exactly one") != std::string::npos, "two .fitq files refused: " + err);
        ++n;
    }
    // source_files: present + correct opens; size/sha mismatch and missing file refused
    {
        const std::string cfg = "{\"model_type\":\"qwen4_exp\"}";
        mj::Value sf = mj::make_object();
        mj::Value ent = mj::make_object();
        mj::set(ent, "bytes", mj::make_int(int64_t(cfg.size())));
        mj::set(ent, "sha256", mj::make_string(Sha256::hex(cfg)));
        mj::set(sf, "config.json", ent);
        Model M2 = make_model();
        mj::set(M2.meta, "source_files", sf);
        WOpts o;
        o.meta_extra = M2.meta;
        const auto f = write_fitq(M2.recs, o);
        const std::string p = save("source_files", f);
        const std::string dir = fs::path(p).parent_path().string();
        {
            std::ofstream c(dir + "/config.json", std::ios::binary);
            c << cfg;
        }
        expect_true(open_error(p).empty(), "source_files verified: " + open_error(p));
        {
            std::ofstream c(dir + "/config.json", std::ios::binary);
            c << cfg.substr(0, cfg.size() - 1) << ' ' << '}';
        }
        const std::string e1 = open_error(p);
        expect_true(e1.find("source_files.config.json") != std::string::npos, "changed sidecar refused: " + e1);
        fs::remove(dir + "/config.json");
        const std::string e2 = open_error(p);
        expect_true(e2.find("missing beside") != std::string::npos, "missing sidecar refused: " + e2);
        n += 2;
    }
    std::printf("       §11.1 negative cases refused with the right field: %d\n", n);
}

// ===========================================================================
// 4-tier CPU parity
// ===========================================================================
namespace {

std::vector<cpu::FitqIsa> all_isas() {
    return {cpu::FitqIsa::Scalar, cpu::FitqIsa::Avx2, cpu::FitqIsa::Avx2Vnni, cpu::FitqIsa::Avx512Vnni};
}

} // namespace

EMBER_TEST(cpu_isa_report) {
    for (auto isa : all_isas()) {
        std::printf("       tier %-10s : %s\n", cpu::fitq_isa_name(isa),
                    cpu::fitq_isa_supported(isa) ? "supported (tested)" : "NOT supported on this CPU (skipped)");
    }
    std::printf("       runtime dispatch picks: %s\n", cpu::fitq_isa_name(cpu::fitq_best_isa()));
}

EMBER_TEST(cpu_4tier_gemv_parity) {
    Rng g(1234);
    int checked = 0, tiers_run = 0;
    for (int code = 0; code <= fitq::kPlain8; ++code) {
        for (uint32_t M : {1u, 3u, 16u, 17u}) {
            const uint32_t N = 64, K = 512;
            MatData m = rand_mat(g, code, N, K, 512, 64);
            const fitq::MatrixView v = m.view();
            // activations: random, plus saturation-prone extremes (all +127, all -127, alternating)
            std::vector<int8_t> a(size_t(M) * K);
            std::vector<fitq::A8Stats> st(M);
            for (uint32_t t = 0; t < M; ++t) {
                int8_t* at = a.data() + size_t(t) * K;
                if (t == 0) {
                    std::vector<float> x(K), xt(K);
                    for (auto& f : x) f = g.uniform(-2.f, 2.f);
                    st[t] = fitq::rotate_quantize(x.data(), K, m.in_signs.data(), 512, xt.data(), at);
                } else {
                    int32_t s = 0;
                    for (uint32_t j = 0; j < K; ++j) {
                        int v8 = t % 3 == 1 ? 127 : (t % 3 == 2 ? -127 : ((j & 1) ? 127 : -127));
                        if (t > 6) v8 = int(g.u32() % 255) - 127;
                        at[j] = int8_t(v8);
                        s += v8;
                    }
                    st[t].amax127 = 0.01f;
                    st[t].sum = s;
                }
            }
            // oracle: §6.6 decoder + scalar dot, per token
            std::vector<int32_t> ref(size_t(M) * N);
            std::vector<float> yref(size_t(M) * N);
            for (uint32_t t = 0; t < M; ++t) {
                fitq::ref_accumulate(v, a.data() + size_t(t) * K, ref.data() + size_t(t) * N);
                fitq::finish_rows(v, ref.data() + size_t(t) * N, st[t], yref.data() + size_t(t) * N);
            }
            for (auto isa : all_isas()) {
                if (!cpu::fitq_isa_supported(isa)) continue;
                std::vector<int32_t> acc(size_t(M) * N, -1);
                cpu::fitq_accumulate(isa, v, a.data(), K, M, acc.data());
                std::vector<float> y(size_t(M) * N);
                cpu::fitq_gemv_a8(isa, v, a.data(), K, st.data(), M, y.data());
                const bool ok = acc == ref && std::memcmp(y.data(), yref.data(), y.size() * 4) == 0;
                if (!ok) {
                    fail(std::string("tier ") + cpu::fitq_isa_name(isa) + " code " +
                         (code == fitq::kPlain8 ? "plain8" : fitq::kCodes[code].name) + " M=" + std::to_string(M) +
                         " differs from the oracle");
                }
                ++tiers_run;
            }
            ++checked;
        }
    }
    std::printf("       %d (code, M) cases x supported tiers = %d runs, all bit-identical to the §6.6 oracle\n", checked,
                tiers_run);
}

EMBER_TEST(cpu_4tier_moe_parity) {
    Rng g(99);
    const uint32_t H = 256, F = 128, E = 8;
    const int gu_codes[E] = {fitq::kT2, fitq::kT2p5, fitq::kT3, fitq::kT3p5, fitq::kT4, fitq::kT5, fitq::kT6, fitq::kPlain8};
    std::vector<MatData> gu(E), dn(E);
    const std::vector<uint32_t> group = rand_signs(g, H);
    for (uint32_t e = 0; e < E; ++e) {
        gu[e] = rand_mat(g, gu_codes[e], 2 * F, H, 256, 128);
        gu[e].in_signs = group;
        dn[e] = rand_mat(g, gu_codes[(e + 3) % E], H, F, e % 2 ? 128 : 64, e % 3 ? 128 : 32);
    }
    std::vector<cpu::FitqCpuExpert> ex(E);
    for (uint32_t e = 0; e < E; ++e) ex[e] = {gu[e].view(), dn[e].view()};
    const uint32_t T = 4, k = 5;
    int runs = 0;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> x(H), xt(H);
        for (auto& v : x) v = g.uniform(-1.f, 1.f);
        std::vector<int8_t> a(H);
        const fitq::A8Stats st = fitq::rotate_quantize(x.data(), H, group.data(), 256, xt.data(), a.data());
        std::vector<int32_t> ids;
        while (ids.size() < k) {
            const int32_t id = int32_t(g.u32() % E);
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        }
        std::vector<float> w(k);
        for (auto& v : w) v = g.uniform(0.05f, 0.4f);
        // test-side reference: the same pipeline on the §6.6 oracle GEMV
        std::vector<float> yref(H, 0.0f);
        {
            std::vector<uint32_t> ord(k);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t p, uint32_t q) { return ids[p] < ids[q]; });
            for (uint32_t i : ord) {
                const uint32_t e = uint32_t(ids[i]);
                std::vector<float> guo(2 * F), h(F), yd(H);
                fitq::ref_gemv_a8(gu[e].view(), a.data(), st, guo.data());
                for (uint32_t j = 0; j < F; ++j) {
                    const float gg = guo[j];
                    h[j] = (gg / (1.0f + std::exp(-gg))) * guo[F + j];
                }
                std::vector<int8_t> ad(F);
                const fitq::A8Stats sd = fitq::rotate_quantize(h.data(), F, dn[e].in_signs.data(), dn[e].rot_in, h.data(), ad.data());
                fitq::ref_gemv_a8(dn[e].view(), ad.data(), sd, yd.data());
                for (uint32_t j = 0; j < H; ++j) {
                    const float p = w[i] * yd[j];
                    yref[j] = yref[j] + p;
                }
            }
        }
        for (auto isa : all_isas()) {
            if (!cpu::fitq_isa_supported(isa)) continue;
            std::vector<float> y(H);
            cpu::fitq_moe_token(isa, ex.data(), ids.data(), w.data(), k, a.data(), st, H, F, y.data());
            if (std::memcmp(y.data(), yref.data(), H * 4) != 0) {
                fail(std::string("moe tier ") + cpu::fitq_isa_name(isa) + " token " + std::to_string(t) + " differs");
            }
            ++runs;
        }
    }
    std::printf("       heterogeneous MoE (gate_up t2,t2p5,t3,t3p5,t4,t5,t6,plain8; down rotated codes): %d runs bit-identical\n",
                runs);
}

EMBER_TEST(cpu_4tier_matvec_batch_parity) {
    Rng g(5678);
    struct Shape {
        uint32_t N, K, rot_in, rot_out;
    };
    const Shape shapes[] = {
        {64u, 512u, 512u, 64u},
        {48u, 80u, 16u, 16u},   // non-power-of-two N, K % 64 == 16
        {16u, 48u, 16u, 1u},    // K < 64, rot_out == 1 (no out_signs)
        {80u, 112u, 16u, 16u},  // non-power-of-two N, K % 64 == 48
    };

    int cases = 0;
    int runs = 0;
    constexpr float kCanary = -123456.25f;

    for (const Shape& sh : shapes) {
        for (int code = 0; code <= fitq::kPlain8; ++code) {
            MatData m = rand_mat(g, code, sh.N, sh.K, sh.rot_in, sh.rot_out);
            const fitq::MatrixView v = m.view();

            // 4 separate, non-contiguous activation vectors (including saturation-prone extremes).
            std::vector<int8_t> a_buf[4];
            fitq::A8Stats st_buf[4];
            for (uint32_t t = 0; t < 4u; ++t) {
                a_buf[t].resize(sh.K);
                if (t == 0u) {
                    std::vector<float> x(sh.K), xt(sh.K);
                    for (auto& f : x) f = g.uniform(-2.0f, 2.0f);
                    st_buf[t] = fitq::rotate_quantize(x.data(), sh.K, v.in_signs, sh.rot_in, xt.data(),
                                                      a_buf[t].data());
                } else {
                    int32_t sum = 0;
                    for (uint32_t j = 0; j < sh.K; ++j) {
                        int v8 = 0;
                        if (t == 1u) v8 = 127;
                        else if (t == 2u) v8 = -127;
                        else v8 = (j & 1u) ? 127 : -127;
                        if ((j % 7u) == 0u) v8 = int(g.u32() % 255u) - 127;
                        a_buf[t][j] = int8_t(v8);
                        sum += v8;
                    }
                    st_buf[t].amax127 = 0.01f * float(t + 1u);
                    st_buf[t].sum = sum;
                }
            }

            // Single-token reference via scalar oracle + single-token fitq_gemv_a8.
            std::vector<float> y_ref[4];
            for (uint32_t t = 0; t < 4u; ++t) {
                y_ref[t].resize(sh.N);
                fitq::ref_gemv_a8(v, a_buf[t].data(), st_buf[t], y_ref[t].data());
            }

            for (auto isa : all_isas()) {
                if (!cpu::fitq_isa_supported(isa)) continue;

                // Single-token baseline on this tier.
                for (uint32_t t = 0; t < 4u; ++t) {
                    std::vector<float> y1(sh.N);
                    cpu::fitq_gemv_a8(isa, v, a_buf[t].data(), sh.K, &st_buf[t], 1u, y1.data());
                    if (std::memcmp(y1.data(), y_ref[t].data(), size_t(sh.N) * sizeof(float)) != 0) {
                        fail(std::string("single-token baseline mismatch tier=") + cpu::fitq_isa_name(isa));
                    }
                }

                for (uint32_t cnt : {1u, 2u, 3u, 4u}) {
                    const int8_t* a_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    const fitq::A8Stats* st_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    float* y_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    std::vector<float> y_guarded[4];
                    for (uint32_t t = 0; t < cnt; ++t) {
                        // Permute token order so pointers are non-sequential.
                        const uint32_t src = (t + cnt) & 3u;
                        a_ptrs[t] = a_buf[src].data();
                        st_ptrs[t] = &st_buf[src];
                        y_guarded[t].assign(size_t(sh.N) + 8u, kCanary);
                        y_ptrs[t] = y_guarded[t].data() + 4u;
                    }

                    std::vector<int32_t> scratch(size_t(cnt) * sh.N, -777);
                    cpu::fitq_matvec_batch(isa, v, a_ptrs, st_ptrs, y_ptrs, cnt, scratch.data());

                    for (uint32_t t = 0; t < cnt; ++t) {
                        const uint32_t src = (t + cnt) & 3u;
                        for (uint32_t gidx = 0; gidx < 4u; ++gidx) {
                            if (y_guarded[t][gidx] != kCanary || y_guarded[t][4u + sh.N + gidx] != kCanary) {
                                fail("fitq_matvec_batch wrote past output buffer bounds");
                            }
                        }
                        if (std::memcmp(y_ptrs[t], y_ref[src].data(), size_t(sh.N) * sizeof(float)) != 0) {
                            float max_abs = 0.0f;
                            for (uint32_t r = 0; r < sh.N; ++r) {
                                max_abs = std::fmax(max_abs, std::fabs(y_ptrs[t][r] - y_ref[src][r]));
                            }
                            fail(std::string("fitq_matvec_batch mismatch tier=") + cpu::fitq_isa_name(isa) +
                                 " code=" + (code == fitq::kPlain8 ? "plain8" : fitq::kCodes[code].name) +
                                 " N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K) +
                                 " cnt=" + std::to_string(cnt) + " max_abs=" + std::to_string(max_abs));
                        }
                    }

                    // Also verify nullptr acc_scratch fallback for cnt=4 on first shape.
                    if (sh.N == 64u && cnt == 4u) {
                        for (uint32_t t = 0; t < cnt; ++t) {
                            std::fill(y_ptrs[t], y_ptrs[t] + sh.N, kCanary);
                        }
                        cpu::fitq_matvec_batch(isa, v, a_ptrs, st_ptrs, y_ptrs, cnt, nullptr);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            const uint32_t src = (t + cnt) & 3u;
                            if (std::memcmp(y_ptrs[t], y_ref[src].data(), size_t(sh.N) * sizeof(float)) != 0) {
                                fail("fitq_matvec_batch nullptr scratch fallback mismatch");
                            }
                        }
                    }
                    ++runs;
                }
            }
            ++cases;
        }
    }

    // Row-sliced MatrixView parity (mirrors cpu_moe.cpp slice_fitq_mat with non-zero row0 & out_signs offset).
    for (int code : {fitq::kT2, fitq::kT3p5, fitq::kT4, fitq::kT5, fitq::kT6, fitq::kPlain8}) {
        const uint32_t full_N = 192u, K = 144u, row0 = 64u, nrows = 64u;
        MatData full = rand_mat(g, code, full_N, K, 16u, 64u);
        fitq::MatrixView sub = full.view();
        sub.N = nrows;
        sub.s_row = full.s_row.data() + row0;
        if (code == fitq::kPlain8) {
            sub.data = full.u8.data() + size_t(row0) * K;
        } else {
            const size_t nt = K / 16u;
            const size_t W = fitq::kCodes[code].W;
            sub.data = full.streams.data() + size_t(row0 / 16u) * nt * W;
        }
        sub.out_signs = full.out_signs.data() + (row0 >> 5);

        std::vector<int8_t> a_buf[4];
        fitq::A8Stats st_buf[4];
        std::vector<float> y_ref[4];
        for (uint32_t t = 0; t < 4u; ++t) {
            a_buf[t].resize(K);
            std::vector<float> x(K), xt(K);
            for (auto& f : x) f = g.uniform(-1.5f, 1.5f);
            st_buf[t] = fitq::rotate_quantize(x.data(), K, sub.in_signs, sub.rot_in, xt.data(), a_buf[t].data());
            y_ref[t].resize(nrows);
            fitq::ref_gemv_a8(sub, a_buf[t].data(), st_buf[t], y_ref[t].data());
        }
        const int8_t* a_ptrs[4] = {a_buf[0].data(), a_buf[1].data(), a_buf[2].data(), a_buf[3].data()};
        const fitq::A8Stats* st_ptrs[4] = {&st_buf[0], &st_buf[1], &st_buf[2], &st_buf[3]};
        for (auto isa : all_isas()) {
            if (!cpu::fitq_isa_supported(isa)) continue;
            std::vector<float> y_out[4];
            float* y_ptrs[4];
            for (uint32_t t = 0; t < 4u; ++t) {
                y_out[t].assign(nrows, kCanary);
                y_ptrs[t] = y_out[t].data();
            }
            std::vector<int32_t> scratch(4u * nrows, 0);
            cpu::fitq_matvec_batch(isa, sub, a_ptrs, st_ptrs, y_ptrs, 4u, scratch.data());
            for (uint32_t t = 0; t < 4u; ++t) {
                if (std::memcmp(y_out[t].data(), y_ref[t].data(), size_t(nrows) * sizeof(float)) != 0) {
                    fail(std::string("fitq_matvec_batch sliced view mismatch tier=") + cpu::fitq_isa_name(isa));
                }
            }
            ++runs;
        }
        // cnt == 0 is a safe no-op; cnt > 4 throws.
        float* dummy_y[4] = {nullptr, nullptr, nullptr, nullptr};
        cpu::fitq_matvec_batch(cpu::FitqIsa::Scalar, sub, a_ptrs, st_ptrs, dummy_y, 0u, nullptr);
        bool threw = false;
        try {
            cpu::fitq_matvec_batch(cpu::FitqIsa::Scalar, sub, a_ptrs, st_ptrs, dummy_y, 5u, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) fail("fitq_matvec_batch(cnt=5) did not throw");
    }

    std::printf("       fitq_matvec_batch: %d (shape, code) cases x cnt=1..4 x supported tiers = %d runs, all bit-identical\n",
                cases, runs);
}

int main() {
    const int rc = run_all();
    std::error_code ec;
    fs::remove_all(tmpdir(), ec);
    return rc;
}
