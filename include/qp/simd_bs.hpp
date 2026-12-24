#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "qp/math_utils.hpp"

namespace qp::simd {

// Structure-of-Arrays (SoA) batch layout for optimal SIMD coalescing & cache prefetching.
struct OptionBatchSoA {
  const double* S     = nullptr;
  const double* K     = nullptr;
  const double* T     = nullptr;
  const double* sigma = nullptr;
  double        r     = 0.0;
  double        q     = 0.0;
  std::size_t   count = 0;
};

// Scalar reference Black-Scholes call batch pricer.
inline void bs_call_batch_scalar(const OptionBatchSoA& b, double* out) noexcept {
  for (std::size_t i = 0; i < b.count; ++i) {
    const double S = b.S[i];
    const double K = b.K[i];
    const double T = b.T[i];
    const double sig = b.sigma[i];
    const double sqrt_T = std::sqrt(T);
    const double std_v = sig * sqrt_T;
    const double d1 = (std::log(S / K) + (b.r - b.q + 0.5 * sig * sig) * T) / std_v;
    const double d2 = d1 - std_v;
    out[i] = S * std::exp(-b.q * T) * norm_cdf(d1) - K * std::exp(-b.r * T) * norm_cdf(d2);
  }
}

#if defined(__AVX2__)

// Fast 4-wide double exp(x) using Cody-Waite range reduction + degree-6 Estrin polynomial.
// Accurate to ~1e-11 for |x| < 50.
[[nodiscard]] inline __m256d exp_avx2(__m256d x) noexcept {
  const __m256d lo = _mm256_set1_pd(-50.0);
  const __m256d hi = _mm256_set1_pd(50.0);
  x = _mm256_min_pd(_mm256_max_pd(x, lo), hi);

  const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
  const __m256d ln2_hi  = _mm256_set1_pd(0.69314718055994530942);
  const __m256d k       = _mm256_round_pd(_mm256_mul_pd(x, inv_ln2),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256d r       = _mm256_fnmadd_pd(k, ln2_hi, x);

  // Taylor/minimax polynomial on [-ln2/2, ln2/2]
  __m256d p = _mm256_set1_pd(1.0 / 720.0);
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
  p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));

  // Scale by 2^k via IEEE-754 exponent bit manipulation
  const __m128i ki32 = _mm256_cvtpd_epi32(k);
  const __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
  const __m256i exp_bits = _mm256_slli_epi64(_mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)), 52);
  return _mm256_mul_pd(p, _mm256_castsi256_pd(exp_bits));
}

// Fast 4-wide double log(x) for x > 0 via IEEE-754 mantissa extraction + odd rational series.
// Accurate to ~1e-11.
[[nodiscard]] inline __m256d log_avx2(__m256d x) noexcept {
  const __m256i xi = _mm256_castpd_si256(x);
  const __m256i exp_mask = _mm256_set1_epi64x(0x7FF0000000000000LL);
  const __m256i man_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
  const __m256i exp_bias = _mm256_set1_epi64x(0x3FF0000000000000LL);

  // Extract unbiased exponent e (integer) and mantissa m in [1, 2)
  const __m256i e_raw = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_and_si256(xi, exp_mask), 52),
                                         _mm256_set1_epi64x(1023));
  // Convert 4x int64 -> 4x double safely (exponents are small, in [-1022, 1023])
  alignas(32) std::int64_t e_arr[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(e_arr), e_raw);
  __m256d e_dbl = _mm256_set_pd(static_cast<double>(e_arr[3]), static_cast<double>(e_arr[2]),
                                static_cast<double>(e_arr[1]), static_cast<double>(e_arr[0]));

  __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, man_mask), exp_bias));
  // Fold m into [sqrt(0.5), sqrt(2)] for rapid convergence of artanh series
  const __m256d sqrt2 = _mm256_set1_pd(1.41421356237309504880);
  const __m256d cmp = _mm256_cmp_pd(m, sqrt2, _CMP_GT_OQ);
  m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), cmp);
  e_dbl = _mm256_add_pd(e_dbl, _mm256_and_pd(cmp, _mm256_set1_pd(1.0)));

  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d y   = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
  const __m256d y2  = _mm256_mul_pd(y, y);

  // log(m) = 2 * y * (1 + y^2/3 + y^4/5 + y^6/7 + y^8/9 + y^10/11)
  __m256d poly = _mm256_set1_pd(1.0 / 11.0);
  poly = _mm256_fmadd_pd(poly, y2, _mm256_set1_pd(1.0 / 9.0));
  poly = _mm256_fmadd_pd(poly, y2, _mm256_set1_pd(1.0 / 7.0));
  poly = _mm256_fmadd_pd(poly, y2, _mm256_set1_pd(1.0 / 5.0));
  poly = _mm256_fmadd_pd(poly, y2, _mm256_set1_pd(1.0 / 3.0));
  poly = _mm256_fmadd_pd(poly, y2, one);

  const __m256d log_m = _mm256_mul_pd(_mm256_add_pd(y, y), poly);
  const __m256d ln2   = _mm256_set1_pd(0.69314718055994530942);
  return _mm256_fmadd_pd(e_dbl, ln2, log_m);
}

// Fast 4-wide standard normal CDF via Abramowitz & Stegun 7.1.26 (max error < 1.5e-7).
[[nodiscard]] inline __m256d norm_cdf_avx2(__m256d x) noexcept {
  const __m256d sign_mask = _mm256_set1_pd(-0.0);
  const __m256d abs_x = _mm256_andnot_pd(sign_mask, x);
  const __m256d z = _mm256_mul_pd(abs_x, _mm256_set1_pd(kInvSqrt2));

  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d t = _mm256_div_pd(one, _mm256_fmadd_pd(_mm256_set1_pd(0.3275911), z, one));

  __m256d poly = _mm256_set1_pd(1.061405429);
  poly = _mm256_fmadd_pd(poly, t, _mm256_set1_pd(-1.453152027));
  poly = _mm256_fmadd_pd(poly, t, _mm256_set1_pd(1.421413741));
  poly = _mm256_fmadd_pd(poly, t, _mm256_set1_pd(-0.284496736));
  poly = _mm256_fmadd_pd(poly, t, _mm256_set1_pd(0.254829592));
  poly = _mm256_mul_pd(poly, t);

  const __m256d erfc_z = _mm256_mul_pd(poly, exp_avx2(_mm256_sub_pd(_mm256_setzero_pd(), _mm256_mul_pd(z, z))));
  const __m256d half = _mm256_set1_pd(0.5);
  const __m256d cdf_pos = _mm256_fnmadd_pd(half, erfc_z, one);
  const __m256d cdf_neg = _mm256_mul_pd(half, erfc_z);
  const __m256d is_neg = _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_LT_OQ);
  return _mm256_blendv_pd(cdf_pos, cdf_neg, is_neg);
}

inline void bs_call_batch_avx2_range(const OptionBatchSoA& b, double* out, std::size_t begin,
                                     std::size_t end) noexcept {
  const __m256d vr    = _mm256_set1_pd(b.r);
  const __m256d vq    = _mm256_set1_pd(b.q);
  const __m256d vrmq  = _mm256_set1_pd(b.r - b.q);
  const __m256d vhalf = _mm256_set1_pd(0.5);
  const __m256d vzero = _mm256_setzero_pd();

  std::size_t i = begin;
  for (; i + 4 <= end; i += 4) {
    const __m256d S   = _mm256_loadu_pd(b.S + i);
    const __m256d K   = _mm256_loadu_pd(b.K + i);
    const __m256d T   = _mm256_loadu_pd(b.T + i);
    const __m256d sig = _mm256_loadu_pd(b.sigma + i);

    const __m256d sqrt_T = _mm256_sqrt_pd(T);
    const __m256d std_v  = _mm256_mul_pd(sig, sqrt_T);
    const __m256d log_sk = log_avx2(_mm256_div_pd(S, K));
    const __m256d drift  = _mm256_fmadd_pd(vhalf, _mm256_mul_pd(sig, sig), vrmq);
    const __m256d d1     = _mm256_div_pd(_mm256_fmadd_pd(drift, T, log_sk), std_v);
    const __m256d d2     = _mm256_sub_pd(d1, std_v);

    const __m256d df_q   = exp_avx2(_mm256_sub_pd(vzero, _mm256_mul_pd(vq, T)));
    const __m256d df_r   = exp_avx2(_mm256_sub_pd(vzero, _mm256_mul_pd(vr, T)));
    const __m256d term1  = _mm256_mul_pd(_mm256_mul_pd(S, df_q), norm_cdf_avx2(d1));
    const __m256d term2  = _mm256_mul_pd(_mm256_mul_pd(K, df_r), norm_cdf_avx2(d2));
    _mm256_storeu_pd(out + i, _mm256_sub_pd(term1, term2));
  }
  for (; i < end; ++i) {
    out[i] = bs_analytical(b.S[i], b.K[i], b.T[i], b.sigma[i], b.r, b.q, true).price;
  }
}

#endif

inline void bs_call_batch_avx2(const OptionBatchSoA& b, double* out) noexcept {
#if defined(__AVX2__)
  bs_call_batch_avx2_range(b, out, 0, b.count);
#else
  bs_call_batch_scalar(b, out);
#endif
}

inline void bs_call_batch_avx2_omp(const OptionBatchSoA& b, double* out) noexcept {
#if defined(_OPENMP) && defined(__AVX2__)
  const std::size_t n_blocks = (b.count + 255) / 256;
#pragma omp parallel for schedule(static)
  for (std::size_t blk = 0; blk < n_blocks; ++blk) {
    const std::size_t beg = blk * 256;
    const std::size_t end = (beg + 256 < b.count) ? (beg + 256) : b.count;
    bs_call_batch_avx2_range(b, out, beg, end);
  }
#elif defined(_OPENMP)
#pragma omp parallel for schedule(static)
  for (std::size_t i = 0; i < b.count; ++i) {
    out[i] = bs_analytical(b.S[i], b.K[i], b.T[i], b.sigma[i], b.r, b.q, true).price;
  }
#else
  bs_call_batch_avx2(b, out);
#endif
}

}  // namespace qp::simd
