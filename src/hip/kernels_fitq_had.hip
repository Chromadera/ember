// ember — FITQ Hadamard kernels: R_in + A8 quantisation (had_in, blocks <= 4096) and the
// standalone R_out^-1 (had_out). See include/ember/kernels_fitq.h.
#include "fitq_core.h"

namespace ember::kern {

namespace {

using namespace ::ember::fitqdev;

// One workgroup per token.
__global__ void __launch_bounds__(kThreads)
k_fitq_had_in_a8(const float* __restrict__ x, uint32_t ldx, uint32_t K, const uint32_t* __restrict__ signs,
                 uint32_t rot, float* xt, int8_t* __restrict__ q, float* __restrict__ amax127,
                 int32_t* __restrict__ sum) {
    __shared__ float lds[kMaxRotIn];
    __shared__ float fred[kWaves];
    __shared__ int32_t ired[kWaves];
    const uint32_t m = blockIdx.x;
    rotate_quant_row(x + uint64_t(m) * ldx, K, signs, rot, xt + uint64_t(m) * K, q + uint64_t(m) * K,
                     amax127 + m, sum + m, lds, fred, ired);
}

// grid (N / b_chunk, M): each workgroup transforms whole blocks of one token through LDS.
__global__ void __launch_bounds__(kThreads)
k_fitq_had_out(float* __restrict__ y, uint32_t N, const uint32_t* __restrict__ signs, uint32_t rot,
               uint32_t chunk) {
    __shared__ float lds[kMaxRotIn];
    const uint32_t m = blockIdx.y;
    const uint32_t base = blockIdx.x * chunk;
    float* row = y + uint64_t(m) * N + base;
    for (uint32_t i = threadIdx.x; i < chunk; i += kThreads) lds[i] = row[i];
    __syncthreads();
    lds_butterflies(lds, chunk, 1, rot);
    const float inv = inv_sqrt_pow2(rot);
    for (uint32_t i = threadIdx.x; i < chunk; i += kThreads) {
        const float v = lds[i] * inv;
        row[i] = sign_of(signs, base + i) ? -v : v;
    }
}

// Fast register-only R_out^-1 for rot <= 128 (N multiple of 128): 1 wave32 per 128-element block,
// zero LDS, zero barriers. Bit-identical to k_fitq_had_out.
__global__ void __launch_bounds__(32)
k_fitq_had_out_w128(float* __restrict__ y, uint32_t N, const uint32_t* __restrict__ signs, uint32_t rot) {
    const uint32_t m = blockIdx.y;
    const uint32_t base = blockIdx.x * 128u;
    const uint32_t lane = threadIdx.x;
    float* row = y + uint64_t(m) * N + base;
    float v0 = row[lane + 0u];
    float v1 = row[lane + 32u];
    float v2 = row[lane + 64u];
    float v3 = row[lane + 96u];
    wave_had_128(v0, v1, v2, v3, lane, rot);
    const float inv = inv_sqrt_pow2(rot);
    v0 *= inv; row[lane + 0u]  = sign_of(signs, base + lane + 0u)  ? -v0 : v0;
    v1 *= inv; row[lane + 32u] = sign_of(signs, base + lane + 32u) ? -v1 : v1;
    v2 *= inv; row[lane + 64u] = sign_of(signs, base + lane + 64u) ? -v2 : v2;
    v3 *= inv; row[lane + 96u] = sign_of(signs, base + lane + 96u) ? -v3 : v3;
}

} // namespace

void fitq_had_in_a8(rt::Device& d, rt::StreamHandle s, const float* x, uint32_t ldx, uint32_t M, uint32_t K,
                    const uint32_t* signs, uint32_t rot_in, float* xt, int8_t* q, float* amax127, int32_t* sum) {
    (void)d;
    if (M == 0 || K == 0) throw std::runtime_error("fitq_had_in_a8: zero dims");
    if (ldx < K) throw std::runtime_error("fitq_had_in_a8: ldx < K");
    check_rot(rot_in, K, kMaxRotIn, "fitq_had_in_a8: rot_in");
    if (rot_in > 1 && !signs) throw std::runtime_error("fitq_had_in_a8: rot_in > 1 needs signs");
    if (xt == x && ldx != K) throw std::runtime_error("fitq_had_in_a8: in-place needs ldx == K");
    EMBER_FITQ_LAUNCH(k_fitq_had_in_a8, dim3(M), dim3(kThreads), 0, hs(s), x, ldx, K, signs, rot_in, xt, q, amax127,
                      sum);
}

void fitq_had_out(rt::Device& d, rt::StreamHandle s, float* y, uint32_t M, uint32_t N, const uint32_t* signs,
                  uint32_t rot_out) {
    (void)d;
    if (M == 0 || N == 0) throw std::runtime_error("fitq_had_out: zero dims");
    check_rot(rot_out, N, kMaxRotIn, "fitq_had_out: rot_out");
    if (rot_out == 1) return;
    if (!signs) throw std::runtime_error("fitq_had_out: rot_out > 1 needs signs");
    if (rot_out <= 128u && (N & 127u) == 0u) {
        EMBER_FITQ_LAUNCH(k_fitq_had_out_w128, dim3(N / 128u, M), dim3(32u), 0, hs(s), y, N, signs, rot_out);
        return;
    }
    // chunk: the largest multiple of rot_out <= 4096 dividing N (whole blocks per workgroup)
    uint32_t chunk = rot_out;
    while (chunk * 2 <= kMaxRotIn && N % (chunk * 2) == 0) chunk *= 2;
    EMBER_FITQ_LAUNCH(k_fitq_had_out, dim3(N / chunk, M), dim3(kThreads), 0, hs(s), y, N, signs, rot_out, chunk);
}

} // namespace ember::kern
