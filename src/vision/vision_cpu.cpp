// ember — CPU-only Qwen4-Exp / Qwen3-VL Vision Transformer forward (see vision_cpu.h).
//
// Mirrors the HIP pipeline in vision_encoder.cpp op-for-op (same FP32 math, same
// 2-D axial RoPE tables computed in FP64, same bidirectional per-image attention,
// same merger), so GPU and CPU embeddings agree to FP32 summation-order noise.
//
// GEMM: Y[M][N] (+)= X[M][K] . W[N][K]^T (+ bias). Register-blocked dot-product
// micro-kernels (AVX-512 4x4 / AVX2+FMA 4x3 / scalar) over K-chunks that keep the
// current W row group L1-resident; tiles of 32 x 64 outputs are handed out
// dynamically to a persistent thread pool. F16/BF16 weights are expanded to FP32
// once per GEMM call into a shared scratch panel.
#include "vision_cpu.h"

#include "ember/quant.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define EMBER_VIS_CPU_X86 1
#else
#define EMBER_VIS_CPU_X86 0
#endif

namespace ember::vision_cpu {

uint64_t Weights::bytes() const {
    auto fb = [](const std::vector<float>& v) { return uint64_t(v.size()) * sizeof(float); };
    uint64_t total = fb(patch_w) + fb(patch_b) + fb(pos_emb) + fb(post_ln_w) + fb(post_ln_b) +
                     mm0_w.bytes() + fb(mm0_b) + mm2_w.bytes() + fb(mm2_b);
    for (const auto& b : blocks) {
        total += fb(b.ln1_w) + fb(b.ln1_b) + fb(b.ln2_w) + fb(b.ln2_b) + b.qkv_w.bytes() +
                 fb(b.qkv_b) + b.out_w.bytes() + fb(b.out_b) + b.up_w.bytes() + fb(b.up_b) +
                 b.down_w.bytes() + fb(b.down_b);
    }
    return total;
}

uint32_t default_threads() {
    uint32_t phys = 0;
    {
        std::ifstream f("/proc/cpuinfo");
        std::set<std::pair<int, int>> cores;
        int phys_id = -1;
        int core_id = -1;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) {
                if (phys_id >= 0 && core_id >= 0) cores.insert({phys_id, core_id});
                phys_id = core_id = -1;
                continue;
            }
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = line.substr(0, colon);
            const std::string val = line.substr(colon + 1);
            if (key.rfind("physical id", 0) == 0) phys_id = std::atoi(val.c_str());
            else if (key.rfind("core id", 0) == 0) core_id = std::atoi(val.c_str());
        }
        if (phys_id >= 0 && core_id >= 0) cores.insert({phys_id, core_id});
        phys = uint32_t(cores.size());
    }
    if (phys == 0) phys = std::thread::hardware_concurrency();
    if (phys == 0) phys = 4;
    return std::min<uint32_t>(phys, 16u);
}

namespace {

// ---------------------------------------------------------------------------
// Persistent thread pool (caller participates as thread 0)
// ---------------------------------------------------------------------------
class Pool {
public:
    explicit Pool(uint32_t n) : n_(std::max(1u, n)) {
        workers_.reserve(n_ - 1u);
        for (uint32_t t = 1; t < n_; ++t) workers_.emplace_back([this, t] { worker(t); });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    uint32_t size() const { return n_; }

    // Runs fn(tid) on every thread of the pool and returns when all have finished.
    void run(const std::function<void(uint32_t)>& fn) {
        if (n_ == 1u) {
            fn(0u);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            pending_ = n_ - 1u;
            ++gen_;
        }
        cv_.notify_all();
        fn(0u);
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [this] { return pending_ == 0u; });
        fn_ = nullptr;
    }

private:
    void worker(uint32_t tid) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(uint32_t)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = fn_;
            }
            if (fn) (*fn)(tid);
            std::lock_guard<std::mutex> lk(mu_);
            if (--pending_ == 0u) done_cv_.notify_one();
        }
    }

    uint32_t                               n_ = 1;
    std::vector<std::thread>               workers_;
    std::mutex                             mu_;
    std::condition_variable                cv_;
    std::condition_variable                done_cv_;
    const std::function<void(uint32_t)>*   fn_ = nullptr;
    uint64_t                               gen_ = 0;
    uint32_t                               pending_ = 0;
    bool                                   stop_ = false;
};

// Dynamic work distribution: fn(item, tid) for item in [0, n_items).
template <class F>
void parallel_items(Pool& pool, uint32_t n_items, F&& fn) {
    if (n_items == 0u) return;
    if (pool.size() == 1u || n_items == 1u) {
        for (uint32_t i = 0; i < n_items; ++i) fn(i, 0u);
        return;
    }
    std::atomic<uint32_t> next{0u};
    pool.run([&](uint32_t tid) {
        for (;;) {
            const uint32_t i = next.fetch_add(1u, std::memory_order_relaxed);
            if (i >= n_items) break;
            fn(i, tid);
        }
    });
}

// Static contiguous row ranges: fn(begin, end).
template <class F>
void parallel_rows(Pool& pool, uint32_t n_rows, F&& fn) {
    if (n_rows == 0u) return;
    const uint32_t nt = pool.size();
    if (nt == 1u || n_rows < 2u * nt) {
        fn(0u, n_rows);
        return;
    }
    pool.run([&](uint32_t tid) {
        const uint32_t b = uint32_t((uint64_t(n_rows) * tid) / nt);
        const uint32_t e = uint32_t((uint64_t(n_rows) * (tid + 1u)) / nt);
        if (b < e) fn(b, e);
    });
}

// ---------------------------------------------------------------------------
// ISA dispatch
// ---------------------------------------------------------------------------
enum class Isa : uint8_t { Scalar = 0, Avx2 = 1, Avx512 = 2 };

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Avx512: return "avx512";
        case Isa::Avx2: return "avx2";
        default: return "scalar";
    }
}

struct IsaCaps {
    Isa  isa = Isa::Scalar;
    bool f16c = false;
};

IsaCaps detect_isa() {
    IsaCaps c{};
#if EMBER_VIS_CPU_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) c.isa = Isa::Avx512;
    else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) c.isa = Isa::Avx2;
    c.f16c = __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx");
#endif
    // Test hook: EMBER_VISION_CPU_ISA=scalar|avx2|avx512 forces a (supported) tier.
    if (const char* ev = std::getenv("EMBER_VISION_CPU_ISA"); ev && *ev) {
        const std::string s(ev);
        if (s == "scalar") {
            c.isa = Isa::Scalar;
            c.f16c = false;
        } else if (s == "avx2" && c.isa == Isa::Avx512) {
            c.isa = Isa::Avx2;
        }
    }
    return c;
}

// ---------------------------------------------------------------------------
// GEMM micro-kernels: Y[i][j] (+)= sum_k X[i][k] * W[j][k] (+ bias[j]), i < MR, j < NR.
// ---------------------------------------------------------------------------
struct TileArgs {
    const float* X;
    size_t       ldx;
    const float* W;
    size_t       ldw;
    const float* bias; // may be null; indexed by j
    float*       Y;
    size_t       ldy;
    uint32_t     K;
    bool         accumulate;
};

inline void store_tile(const TileArgs& a, int i, int j, float s) {
    if (a.bias) s += a.bias[j];
    float* y = a.Y + size_t(i) * a.ldy + size_t(j);
    *y = a.accumulate ? (*y + s) : s;
}

template <int MR, int NR>
void kern_scalar(const TileArgs& a) {
    for (int i = 0; i < MR; ++i) {
        const float* x = a.X + size_t(i) * a.ldx;
        for (int j = 0; j < NR; ++j) {
            const float* w = a.W + size_t(j) * a.ldw;
            float s = 0.0f;
            for (uint32_t k = 0; k < a.K; ++k) s += x[k] * w[k];
            store_tile(a, i, j, s);
        }
    }
}

#if EMBER_VIS_CPU_X86
__attribute__((target("avx2,fma"))) static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

template <int MR, int NR>
__attribute__((target("avx2,fma"))) void kern_avx2(const TileArgs& a) {
    __m256 acc[MR][NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_setzero_ps();
    const uint32_t K8 = a.K & ~7u;
    for (uint32_t k = 0; k < K8; k += 8u) {
        __m256 w[NR];
        for (int j = 0; j < NR; ++j) w[j] = _mm256_loadu_ps(a.W + size_t(j) * a.ldw + k);
        for (int i = 0; i < MR; ++i) {
            const __m256 x = _mm256_loadu_ps(a.X + size_t(i) * a.ldx + k);
            for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_fmadd_ps(x, w[j], acc[i][j]);
        }
    }
    for (int i = 0; i < MR; ++i) {
        const float* x = a.X + size_t(i) * a.ldx;
        for (int j = 0; j < NR; ++j) {
            const float* w = a.W + size_t(j) * a.ldw;
            float s = hsum256(acc[i][j]);
            for (uint32_t k = K8; k < a.K; ++k) s += x[k] * w[k];
            store_tile(a, i, j, s);
        }
    }
}

template <int MR, int NR>
__attribute__((target("avx512f"))) void kern_avx512(const TileArgs& a) {
    __m512 acc[MR][NR];
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) acc[i][j] = _mm512_setzero_ps();
    const uint32_t K16 = a.K & ~15u;
    for (uint32_t k = 0; k < K16; k += 16u) {
        __m512 w[NR];
        for (int j = 0; j < NR; ++j) w[j] = _mm512_loadu_ps(a.W + size_t(j) * a.ldw + k);
        for (int i = 0; i < MR; ++i) {
            const __m512 x = _mm512_loadu_ps(a.X + size_t(i) * a.ldx + k);
            for (int j = 0; j < NR; ++j) acc[i][j] = _mm512_fmadd_ps(x, w[j], acc[i][j]);
        }
    }
    if (K16 < a.K) {
        const __mmask16 m = __mmask16((1u << (a.K - K16)) - 1u);
        __m512 w[NR];
        for (int j = 0; j < NR; ++j) w[j] = _mm512_maskz_loadu_ps(m, a.W + size_t(j) * a.ldw + K16);
        for (int i = 0; i < MR; ++i) {
            const __m512 x = _mm512_maskz_loadu_ps(m, a.X + size_t(i) * a.ldx + K16);
            for (int j = 0; j < NR; ++j) acc[i][j] = _mm512_fmadd_ps(x, w[j], acc[i][j]);
        }
    }
    for (int i = 0; i < MR; ++i)
        for (int j = 0; j < NR; ++j) store_tile(a, i, j, _mm512_reduce_add_ps(acc[i][j]));
}
#endif // EMBER_VIS_CPU_X86

using KernFn = void (*)(const TileArgs&);

struct KernTable {
    KernFn   k[5][5] = {}; // [mr][nr], 1..4
    uint32_t mr = 4;
    uint32_t nr = 4;
};

#define EMBER_VIS_FILL_TABLE(tbl, fn)                                                     \
    do {                                                                                   \
        (tbl).k[1][1] = &fn<1, 1>; (tbl).k[1][2] = &fn<1, 2>; (tbl).k[1][3] = &fn<1, 3>;  \
        (tbl).k[1][4] = &fn<1, 4>; (tbl).k[2][1] = &fn<2, 1>; (tbl).k[2][2] = &fn<2, 2>;  \
        (tbl).k[2][3] = &fn<2, 3>; (tbl).k[2][4] = &fn<2, 4>; (tbl).k[3][1] = &fn<3, 1>;  \
        (tbl).k[3][2] = &fn<3, 2>; (tbl).k[3][3] = &fn<3, 3>; (tbl).k[3][4] = &fn<3, 4>;  \
        (tbl).k[4][1] = &fn<4, 1>; (tbl).k[4][2] = &fn<4, 2>; (tbl).k[4][3] = &fn<4, 3>;  \
        (tbl).k[4][4] = &fn<4, 4>;                                                         \
    } while (0)

KernTable make_kern_table(Isa isa) {
    KernTable t{};
#if EMBER_VIS_CPU_X86
    if (isa == Isa::Avx512) {
        EMBER_VIS_FILL_TABLE(t, kern_avx512);
        t.mr = 4u;
        t.nr = 4u; // 16 zmm accumulators + 4 W + 1 X of 32 registers
        return t;
    }
    if (isa == Isa::Avx2) {
        EMBER_VIS_FILL_TABLE(t, kern_avx2);
        t.mr = 4u;
        t.nr = 3u; // 12 ymm accumulators + 3 W + 1 X = all 16 registers, no spills
        return t;
    }
#else
    (void)isa;
#endif
    EMBER_VIS_FILL_TABLE(t, kern_scalar);
    t.mr = 4u;
    t.nr = 4u;
    return t;
}

// One output tile [M x N] of Y, all of K, with K-chunking so the current W row
// group (nr rows x KC floats) stays L1-resident while X rows stream from L2.
void gemm_tile(const KernTable& kt, const float* X, size_t ldx, const float* W, size_t ldw,
               const float* bias, float* Y, size_t ldy, uint32_t M, uint32_t N, uint32_t K,
               bool accumulate) {
    constexpr uint32_t kMaxKc = 1024u;
    const uint32_t n_chunks = std::max<uint32_t>(1u, (K + kMaxKc - 1u) / kMaxKc);
    const uint32_t kc_len = ((K + n_chunks - 1u) / n_chunks + 15u) & ~15u;
    for (uint32_t kc = 0; kc < K; kc += kc_len) {
        const uint32_t kl = std::min(kc_len, K - kc);
        const bool acc = accumulate || (kc > 0u);
        const float* bias_c = (kc == 0u) ? bias : nullptr;
        for (uint32_t n = 0; n < N; n += kt.nr) {
            const uint32_t nr = std::min(kt.nr, N - n);
            for (uint32_t m = 0; m < M; m += kt.mr) {
                const uint32_t mr = std::min(kt.mr, M - m);
                const TileArgs a{X + size_t(m) * ldx + kc, ldx,
                                 W + size_t(n) * ldw + kc, ldw,
                                 bias_c ? bias_c + n : nullptr,
                                 Y + size_t(m) * ldy + n, ldy,
                                 kl, acc};
                kt.k[mr][nr](a);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// F16 / BF16 -> F32 row expansion
// ---------------------------------------------------------------------------
#if EMBER_VIS_CPU_X86
__attribute__((target("avx,f16c"))) void expand_f16_f16c(const uint16_t* src, float* dst,
                                                           size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

__attribute__((target("avx2"))) void expand_bf16_avx2(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(w));
    }
    for (; i < n; ++i) dst[i] = bf16_to_fp32(src[i]);
}
#endif

void expand_f16_scalar(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

void expand_bf16_scalar(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(src[i]);
}

inline float gelu_elem(float v, bool approx_tanh) {
    if (approx_tanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
        return 0.5f * v * (1.0f + std::tanh(inner));
    }
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * v * (1.0f + std::erf(v * kInvSqrt2));
}

} // namespace

// ---------------------------------------------------------------------------
// CpuVit::Impl
// ---------------------------------------------------------------------------
struct CpuVit::Impl {
    Weights   w;
    IsaCaps   caps{};
    KernTable kt{};
    std::unique_ptr<Pool> pool;
    std::mutex encode_mu;

    // Reusable activation buffers (grown on demand; serialized by encode_mu).
    std::vector<float> x, norm, qkv, q, k, vt, attn, mlp, mm0, out, rope_cos, rope_sin;
    std::vector<float> wpanel; // fp32 expansion of the current F16/BF16 weight matrix
    std::vector<std::vector<float>> scores; // per-thread attention score scratch

    using ExpandFn = void (*)(const uint16_t*, float*, size_t);
    ExpandFn expand_f16 = &expand_f16_scalar;
    ExpandFn expand_bf16 = &expand_bf16_scalar;

    Impl(Weights weights, uint32_t n_threads) : w(std::move(weights)) {
        caps = detect_isa();
        kt = make_kern_table(caps.isa);
#if EMBER_VIS_CPU_X86
        if (caps.f16c) expand_f16 = &expand_f16_f16c;
        if (caps.isa != Isa::Scalar) expand_bf16 = &expand_bf16_avx2;
#endif
        const uint32_t nt = (n_threads == 0u) ? default_threads() : n_threads;
        pool = std::make_unique<Pool>(nt);
        scores.resize(nt);
    }

    static void ensure(std::vector<float>& v, size_t n) {
        if (v.size() < n) v.resize(n);
    }

    // Returns an fp32 view of `m` (direct for F32, expanded into wpanel otherwise).
    const float* weight_f32(const HostMat& m) {
        if (m.kind == HostMat::Kind::F32) return reinterpret_cast<const float*>(m.data.data());
        const size_t n = size_t(m.N) * m.K;
        ensure(wpanel, n);
        const auto* src = reinterpret_cast<const uint16_t*>(m.data.data());
        float* dst = wpanel.data();
        const ExpandFn fn = (m.kind == HostMat::Kind::F16) ? expand_f16 : expand_bf16;
        parallel_rows(*pool, m.N, [&](uint32_t b, uint32_t e) {
            fn(src + size_t(b) * m.K, dst + size_t(b) * m.K, size_t(e - b) * m.K);
        });
        return dst;
    }

    // Y[M][N] (+)= X[M][K] . W[N][K]^T (+ bias) with an fp32 weight pointer.
    void gemm_f32(const float* X, const float* W, uint32_t N, uint32_t K, const float* bias,
                  float* Y, uint32_t M, bool accumulate) {
        if (N == 0u || K == 0u || M == 0u) return;
        constexpr uint32_t kMT = 32u;
        constexpr uint32_t kNT = 64u;
        const uint32_t m_tiles = (M + kMT - 1u) / kMT;
        const uint32_t n_tiles = (N + kNT - 1u) / kNT;
        parallel_items(*pool, m_tiles * n_tiles, [&](uint32_t t, uint32_t) {
            const uint32_t mt = t / n_tiles;
            const uint32_t ntile = t % n_tiles;
            const uint32_t m0 = mt * kMT;
            const uint32_t n0 = ntile * kNT;
            const uint32_t mlen = std::min(kMT, M - m0);
            const uint32_t nlen = std::min(kNT, N - n0);
            gemm_tile(kt, X + size_t(m0) * K, K, W + size_t(n0) * K, K,
                      bias ? bias + n0 : nullptr, Y + size_t(m0) * N + n0, N, mlen, nlen, K,
                      accumulate);
        });
    }

    // Same with a HostMat (F16/BF16 expanded to fp32 once per call).
    void gemm(const float* X, const HostMat& Wm, const float* bias, float* Y, uint32_t M,
              bool accumulate) {
        if (Wm.N == 0u || Wm.K == 0u || M == 0u) return;
        gemm_f32(X, weight_f32(Wm), Wm.N, Wm.K, bias, Y, M, accumulate);
    }

    // y[n][d] = ((x[n][d] - mean) * rsqrt(var + eps)) * w[d] + b[d]   (two-pass, like the GPU)
    void layernorm(const float* X, const float* wgt, const float* bias, float* Y, uint32_t N,
                   uint32_t D, float eps) {
        parallel_rows(*pool, N, [&](uint32_t b, uint32_t e) {
            for (uint32_t n = b; n < e; ++n) {
                const float* xr = X + size_t(n) * D;
                float* yr = Y + size_t(n) * D;
                float sum = 0.0f;
                for (uint32_t d = 0; d < D; ++d) sum += xr[d];
                const float mean = sum / float(D);
                float var = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    const float diff = xr[d] - mean;
                    var += diff * diff;
                }
                const float inv_std = 1.0f / std::sqrt(var / float(D) + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    float v = (xr[d] - mean) * inv_std * wgt[d];
                    if (bias) v += bias[d];
                    yr[d] = v;
                }
            }
        });
    }

    void gelu_inplace(float* X, uint32_t N, uint32_t D, bool approx_tanh) {
        parallel_rows(*pool, N, [&](uint32_t b, uint32_t e) {
            float* p = X + size_t(b) * D;
            const size_t n = size_t(e - b) * D;
            for (size_t i = 0; i < n; ++i) p[i] = gelu_elem(p[i], approx_tanh);
        });
    }

    // Bilinear (align_corners=True) 4-tap position-embedding gather + 2-D (h, w) ids,
    // packed cu_seqlens, identical to VisionEncoder::Impl::build_batch_meta.
    void build_batch_meta(const std::vector<PreprocessedImage>& batch,
                          std::vector<int32_t>& idx4, std::vector<float>& w4,
                          std::vector<int32_t>& pos_hw, std::vector<uint32_t>& cu_seqlens) const {
        const VisionSpec& s = w.spec;
        const uint32_t side = s.num_grid_per_side;
        const uint32_t sm = s.spatial_merge_size;
        uint32_t total = 0;
        for (const auto& pre : batch) total += pre.n_patches();
        idx4.resize(size_t(total) * 4u);
        w4.resize(size_t(total) * 4u);
        pos_hw.resize(size_t(total) * 2u);
        cu_seqlens.clear();
        cu_seqlens.push_back(0u);
        size_t p = 0;
        for (const auto& pre : batch) {
            const uint32_t gh = pre.grid_h;
            const uint32_t gw = pre.grid_w;
            if (gh == 0u || gw == 0u || (gh % sm) != 0u || (gw % sm) != 0u) {
                throw std::runtime_error("CpuVit: grid_h/grid_w must be divisible by "
                                         "spatial_merge_size");
            }
            for (uint32_t tt = 0; tt < pre.grid_t; ++tt) {
                for (uint32_t bh = 0; bh < gh / sm; ++bh) {
                    for (uint32_t bw = 0; bw < gw / sm; ++bw) {
                        for (uint32_t ih = 0; ih < sm; ++ih) {
                            for (uint32_t iw = 0; iw < sm; ++iw) {
                                const uint32_t r = bh * sm + ih;
                                const uint32_t c = bw * sm + iw;
                                pos_hw[p * 2u + 0u] = int32_t(r);
                                pos_hw[p * 2u + 1u] = int32_t(c);
                                const float fy = (gh > 1u)
                                    ? (float(r) * float(side - 1u) / float(gh - 1u)) : 0.0f;
                                const float fx = (gw > 1u)
                                    ? (float(c) * float(side - 1u) / float(gw - 1u)) : 0.0f;
                                const uint32_t y0 = uint32_t(std::floor(fy));
                                const uint32_t x0 = uint32_t(std::floor(fx));
                                const uint32_t y1 = std::min(y0 + 1u, side - 1u);
                                const uint32_t x1 = std::min(x0 + 1u, side - 1u);
                                const float dy = fy - float(y0);
                                const float dx = fx - float(x0);
                                idx4[p * 4u + 0u] = int32_t(y0 * side + x0);
                                idx4[p * 4u + 1u] = int32_t(y0 * side + x1);
                                idx4[p * 4u + 2u] = int32_t(y1 * side + x0);
                                idx4[p * 4u + 3u] = int32_t(y1 * side + x1);
                                w4[p * 4u + 0u] = (1.0f - dy) * (1.0f - dx);
                                w4[p * 4u + 1u] = (1.0f - dy) * dx;
                                w4[p * 4u + 2u] = dy * (1.0f - dx);
                                w4[p * 4u + 3u] = dy * dx;
                                ++p;
                            }
                        }
                    }
                }
            }
            cu_seqlens.push_back(uint32_t(p));
        }
    }

    // 2-D axial RoPE tables [N][hd/2]: first hd/4 entries use the row (h) position,
    // the rest the column (w) position; FP64 pow/sincos cast to FP32 like the GPU.
    void rope_tables(const std::vector<int32_t>& pos_hw, uint32_t N, uint32_t hd) {
        const uint32_t half_d = hd >> 1;
        const uint32_t quarter_d = half_d >> 1;
        const double theta = double(w.spec.rope_theta);
        ensure(rope_cos, size_t(N) * half_d);
        ensure(rope_sin, size_t(N) * half_d);
        std::vector<double> inv_freq(half_d);
        for (uint32_t t = 0; t < half_d; ++t) {
            const uint32_t k_idx = (t < quarter_d) ? t : (t - quarter_d);
            inv_freq[t] = std::pow(theta, -double(2u * k_idx) / double(half_d));
        }
        parallel_rows(*pool, N, [&](uint32_t b, uint32_t e) {
            for (uint32_t n = b; n < e; ++n) {
                const int32_t ph = pos_hw[size_t(n) * 2u + 0u];
                const int32_t pw = pos_hw[size_t(n) * 2u + 1u];
                for (uint32_t t = 0; t < half_d; ++t) {
                    const double angle = double(t < quarter_d ? ph : pw) * inv_freq[t];
                    rope_cos[size_t(n) * half_d + t] = float(std::cos(angle));
                    rope_sin[size_t(n) * half_d + t] = float(std::sin(angle));
                }
            }
        });
    }

    // Split fused QKV [N][3D] (bias already applied by the GEMM) into
    //   q  [nh][N][hd] (RoPE'd, pre-scaled by 1/sqrt(hd)),
    //   k  [nh][N][hd] (RoPE'd),
    //   vt [nh][hd][N] (transposed so P.V is a row-dot GEMM).
    void split_qkv_rope(uint32_t N, uint32_t nh, uint32_t hd) {
        const uint32_t D = nh * hd;
        const uint32_t half_d = hd >> 1;
        const float scale = 1.0f / std::sqrt(float(hd));
        parallel_rows(*pool, N, [&](uint32_t b, uint32_t e) {
            for (uint32_t n = b; n < e; ++n) {
                const float* row = qkv.data() + size_t(n) * 3u * D;
                const float* c = rope_cos.data() + size_t(n) * half_d;
                const float* s = rope_sin.data() + size_t(n) * half_d;
                for (uint32_t h = 0; h < nh; ++h) {
                    const float* qi = row + size_t(h) * hd;
                    const float* ki = row + size_t(D) + size_t(h) * hd;
                    const float* vi = row + size_t(2u * D) + size_t(h) * hd;
                    float* qo = q.data() + (size_t(h) * N + n) * hd;
                    float* ko = k.data() + (size_t(h) * N + n) * hd;
                    for (uint32_t t = 0; t < half_d; ++t) {
                        const float q1 = qi[t], q2 = qi[t + half_d];
                        qo[t] = (q1 * c[t] - q2 * s[t]) * scale;
                        qo[t + half_d] = (q2 * c[t] + q1 * s[t]) * scale;
                        const float k1 = ki[t], k2 = ki[t + half_d];
                        ko[t] = k1 * c[t] - k2 * s[t];
                        ko[t + half_d] = k2 * c[t] + k1 * s[t];
                    }
                    float* vo = vt.data() + size_t(h) * hd * N + n;
                    for (uint32_t d = 0; d < hd; ++d) vo[size_t(d) * N] = vi[d];
                }
            }
        });
    }

    // Bidirectional attention per image segment, output [N][D] into `attn`.
    void attention(const std::vector<uint32_t>& cu, uint32_t N, uint32_t nh, uint32_t hd) {
        const uint32_t D = nh * hd;
        constexpr uint32_t kQB = 32u;
        struct Task { uint32_t seg, q0, q1; };
        std::vector<Task> tasks;
        for (uint32_t sgi = 0; sgi + 1u < cu.size(); ++sgi) {
            for (uint32_t q0 = cu[sgi]; q0 < cu[sgi + 1u]; q0 += kQB) {
                tasks.push_back({sgi, q0, std::min(q0 + kQB, cu[sgi + 1u])});
            }
        }
        const uint32_t n_tasks = uint32_t(tasks.size()) * nh;
        parallel_items(*pool, n_tasks, [&](uint32_t ti, uint32_t tid) {
            const Task& t = tasks[ti / nh];
            const uint32_t h = ti % nh;
            const uint32_t L0 = cu[t.seg];
            const uint32_t L = cu[t.seg + 1u] - L0;
            const uint32_t QB = t.q1 - t.q0;
            std::vector<float>& S = scores[tid];
            if (S.size() < size_t(QB) * L) S.resize(size_t(QB) * L);

            const float* qh = q.data() + (size_t(h) * N + t.q0) * hd;
            const float* kh = k.data() + (size_t(h) * N + L0) * hd;
            const float* vth = vt.data() + size_t(h) * hd * N + L0;

            // S[QB][L] = Q . K^T (Q pre-scaled)
            gemm_tile(kt, qh, hd, kh, hd, nullptr, S.data(), L, QB, L, hd, false);

            // Row softmax (unnormalised probabilities; divide by l after P.V like the GPU).
            std::vector<float> inv_l(QB);
            for (uint32_t i = 0; i < QB; ++i) {
                float* sr = S.data() + size_t(i) * L;
                float m = -1e30f;
                for (uint32_t j = 0; j < L; ++j) m = std::max(m, sr[j]);
                float l = 0.0f;
                for (uint32_t j = 0; j < L; ++j) {
                    const float p = std::exp(sr[j] - m);
                    sr[j] = p;
                    l += p;
                }
                inv_l[i] = (l > 0.0f) ? (1.0f / l) : 0.0f;
            }

            // O[QB][hd] = P . V  (V^T rows are [hd][L], ld = N)
            float* o = attn.data() + size_t(t.q0) * D + size_t(h) * hd;
            gemm_tile(kt, S.data(), L, vth, N, nullptr, o, D, QB, hd, L, false);
            for (uint32_t i = 0; i < QB; ++i) {
                float* orow = o + size_t(i) * D;
                for (uint32_t d = 0; d < hd; ++d) orow[d] *= inv_l[i];
            }
        });
    }

    std::vector<EncodedImage> encode_batch(const std::vector<PreprocessedImage>& batch) {
        if (batch.empty()) return {};
        std::lock_guard<std::mutex> lk(encode_mu);

        const VisionSpec& s = w.spec;
        const uint32_t D = s.hidden_size;
        const uint32_t nh = s.num_heads;
        const uint32_t hd = s.head_dim;
        const uint32_t P = s.patch_size;
        const uint32_t patch_dim = 3u * P * P;
        const uint32_t sm = s.spatial_merge_size;
        const uint32_t sm_unit = sm * sm;
        const uint32_t merge_dim = D * sm_unit;
        const uint32_t out_dim = s.projection_dim;
        const uint32_t F = s.intermediate_size;
        if ((hd & 1u) != 0u) throw std::runtime_error("CpuVit: head_dim must be even");

        uint32_t N = 0;
        for (const auto& pre : batch) {
            const uint32_t np = pre.n_patches();
            if (pre.patches.size() != size_t(np) * patch_dim) {
                throw std::runtime_error("CpuVit::encode_batch: patch buffer size mismatch");
            }
            N += np;
        }
        if (N == 0u || (N % sm_unit) != 0u) {
            throw std::runtime_error("CpuVit::encode_batch: patch count not divisible by merge unit");
        }
        const uint32_t N_merged = N / sm_unit;

        std::vector<int32_t> idx4, pos_hw;
        std::vector<float> w4;
        std::vector<uint32_t> cu;
        build_batch_meta(batch, idx4, w4, pos_hw, cu);

        std::vector<float> patches(size_t(N) * patch_dim);
        {
            size_t off = 0;
            for (const auto& pre : batch) {
                std::memcpy(patches.data() + off * patch_dim, pre.patches.data(),
                            pre.patches.size() * sizeof(float));
                off += pre.n_patches();
            }
        }

        ensure(x, size_t(N) * D);
        ensure(norm, size_t(N) * D);
        ensure(qkv, size_t(N) * 3u * D);
        ensure(q, size_t(N) * D);
        ensure(k, size_t(N) * D);
        ensure(vt, size_t(N) * D);
        ensure(attn, size_t(N) * D);
        ensure(mlp, size_t(N) * F);
        ensure(mm0, size_t(N_merged) * merge_dim);
        ensure(out, size_t(N_merged) * out_dim);

        rope_tables(pos_hw, N, hd);

        // 1. Conv3d patch embedding (temporal taps pre-summed) + bias
        gemm_f32(patches.data(), w.patch_w.data(), D, patch_dim, w.patch_b.data(), x.data(), N,
                 false);

        // 2. Bilinear 2-D position embeddings
        parallel_rows(*pool, N, [&](uint32_t b, uint32_t e) {
            for (uint32_t n = b; n < e; ++n) {
                float* xr = x.data() + size_t(n) * D;
                const int32_t* id = idx4.data() + size_t(n) * 4u;
                const float* wt = w4.data() + size_t(n) * 4u;
                for (uint32_t d = 0; d < D; ++d) {
                    float pe = 0.0f;
                    pe += wt[0] * w.pos_emb[size_t(id[0]) * D + d];
                    pe += wt[1] * w.pos_emb[size_t(id[1]) * D + d];
                    pe += wt[2] * w.pos_emb[size_t(id[2]) * D + d];
                    pe += wt[3] * w.pos_emb[size_t(id[3]) * D + d];
                    xr[d] += pe;
                }
            }
        });

        // 3. ViT blocks
        for (uint32_t il = 0; il < s.depth; ++il) {
            const Block& blk = w.blocks[il];
            layernorm(x.data(), blk.ln1_w.data(), blk.ln1_b.data(), norm.data(), N, D, s.ln_eps);
            gemm(norm.data(), blk.qkv_w, blk.qkv_b.data(), qkv.data(), N, false);
            split_qkv_rope(N, nh, hd);
            attention(cu, N, nh, hd);
            gemm(attn.data(), blk.out_w, blk.out_b.data(), x.data(), N, /*accumulate=*/true);

            layernorm(x.data(), blk.ln2_w.data(), blk.ln2_b.data(), norm.data(), N, D, s.ln_eps);
            gemm(norm.data(), blk.up_w, blk.up_b.data(), mlp.data(), N, false);
            gelu_inplace(mlp.data(), N, F, s.mlp_gelu_tanh);
            gemm(mlp.data(), blk.down_w, blk.down_b.data(), x.data(), N, /*accumulate=*/true);
        }

        // 4. Patch merger: post_ln -> view [N_merged][4D] -> mm.0 -> exact GELU -> mm.2
        layernorm(x.data(), w.post_ln_w.data(), w.post_ln_b.data(), norm.data(), N, D, s.ln_eps);
        gemm(norm.data(), w.mm0_w, w.mm0_b.data(), mm0.data(), N_merged, false);
        gelu_inplace(mm0.data(), N_merged, merge_dim, /*approx_tanh=*/false);
        gemm(mm0.data(), w.mm2_w, w.mm2_b.data(), out.data(), N_merged, false);

        std::vector<EncodedImage> results;
        results.reserve(batch.size());
        size_t tok_off = 0;
        for (const auto& pre : batch) {
            EncodedImage enc;
            enc.grid_t = pre.grid_t;
            enc.grid_h = pre.grid_h;
            enc.grid_w = pre.grid_w;
            enc.spatial_merge = sm;
            enc.out_dim = out_dim;
            const size_t nt = enc.n_tokens();
            enc.embeds.assign(out.data() + tok_off * out_dim,
                              out.data() + (tok_off + nt) * out_dim);
            tok_off += nt;
            results.push_back(std::move(enc));
        }
        return results;
    }
};

CpuVit::CpuVit(Weights weights, uint32_t n_threads)
    : impl_(std::make_unique<Impl>(std::move(weights), n_threads)) {
    const VisionSpec& s = impl_->w.spec;
    if (impl_->w.blocks.size() != s.depth) {
        throw std::runtime_error("CpuVit: block count does not match VisionSpec depth");
    }
    auto check_mat = [](const HostMat& m, uint32_t N, uint32_t K, const char* what) {
        const size_t elem = (m.kind == HostMat::Kind::F32) ? 4u : 2u;
        if (m.N != N || m.K != K || m.data.size() != size_t(N) * K * elem) {
            throw std::runtime_error(std::string("CpuVit: bad host matrix ") + what);
        }
    };
    const uint32_t D = s.hidden_size;
    const uint32_t merge_dim = D * s.spatial_merge_size * s.spatial_merge_size;
    for (const auto& b : impl_->w.blocks) {
        check_mat(b.qkv_w, 3u * D, D, "attn_qkv");
        check_mat(b.out_w, D, D, "attn_out");
        check_mat(b.up_w, s.intermediate_size, D, "ffn_up");
        check_mat(b.down_w, D, s.intermediate_size, "ffn_down");
    }
    check_mat(impl_->w.mm0_w, merge_dim, merge_dim, "mm.0");
    check_mat(impl_->w.mm2_w, s.projection_dim, merge_dim, "mm.2");
}

CpuVit::~CpuVit() = default;

const VisionSpec& CpuVit::spec() const { return impl_->w.spec; }
uint32_t          CpuVit::n_threads() const { return impl_->pool->size(); }
uint64_t          CpuVit::weight_bytes() const { return impl_->w.bytes(); }
const char*       CpuVit::isa_name() const { return vision_cpu::isa_name(impl_->caps.isa); }

std::vector<EncodedImage> CpuVit::encode_batch(const std::vector<PreprocessedImage>& batch) {
    return impl_->encode_batch(batch);
}

} // namespace ember::vision_cpu
