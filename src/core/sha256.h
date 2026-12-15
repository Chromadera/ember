// ember — compact zero-dependency SHA-256 (FIPS 180-4), header-only.
//
// Used by the FITQ reader for meta.signature, meta.weights_sha256, meta.tensor_sha256
// and meta.source_files (FITQ §4.2.1). Portable C++, no intrinsics: ~350-450 MB/s on
// one Zen 4 core, which is plenty for header hashing; full-payload verification fans
// out over records on up to 8 threads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace ember {

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        static constexpr uint32_t kInit[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::memcpy(h_, kInit, sizeof(h_));
        nbytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        nbytes_ += n;
        if (buf_len_) {
            const size_t take = n < 64 - buf_len_ ? n : 64 - buf_len_;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            n -= take;
            if (buf_len_ == 64) {
                block(buf_);
                buf_len_ = 0;
            }
        }
        while (n >= 64) {
            block(p);
            p += 64;
            n -= 64;
        }
        if (n) {
            std::memcpy(buf_, p, n);
            buf_len_ = n;
        }
    }
    void update(const std::string& s) { update(s.data(), s.size()); }

    void final(uint8_t out[32]) {
        const uint64_t bits = nbytes_ * 8u;
        const uint8_t pad0 = 0x80;
        update(&pad0, 1);
        const uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int k = 0; k < 8; ++k) len[k] = uint8_t(bits >> (56 - 8 * k));
        update(len, 8);
        for (int k = 0; k < 8; ++k) {
            out[4 * k + 0] = uint8_t(h_[k] >> 24);
            out[4 * k + 1] = uint8_t(h_[k] >> 16);
            out[4 * k + 2] = uint8_t(h_[k] >> 8);
            out[4 * k + 3] = uint8_t(h_[k]);
        }
    }

    std::string final_hex() {
        uint8_t d[32];
        final(d);
        return to_hex(d);
    }

    static std::string to_hex(const uint8_t d[32]) {
        static const char* kHex = "0123456789abcdef";
        std::string s(64, '0');
        for (int k = 0; k < 32; ++k) {
            s[size_t(2 * k)] = kHex[d[k] >> 4];
            s[size_t(2 * k + 1)] = kHex[d[k] & 15];
        }
        return s;
    }

    static std::string hex(const void* data, size_t n) {
        Sha256 h;
        h.update(data, n);
        return h.final_hex();
    }
    static std::string hex(const std::string& s) { return hex(s.data(), s.size()); }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
            0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
            0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
            0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
            0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
            0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
            0xc67178f2u};
        uint32_t w[64];
        for (int t = 0; t < 16; ++t) {
            w[t] = (uint32_t(p[4 * t]) << 24) | (uint32_t(p[4 * t + 1]) << 16) |
                   (uint32_t(p[4 * t + 2]) << 8) | uint32_t(p[4 * t + 3]);
        }
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int t = 0; t < 64; ++t) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[t] + w[t];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8];
    uint64_t nbytes_ = 0;
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
};

} // namespace ember
