#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "qp/math_utils.hpp"
#include "qp/monte_carlo.hpp"
#include "qp/simd_bs.hpp"
#include "qp/sobol.hpp"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  // 1. Acklam norm_inv_cdf round-trip accuracy (< 2e-9)
  for (double p : {1e-6, 1e-3, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.999, 1.0 - 1e-6}) {
    const double z = qp::norm_inv_cdf(p);
    const double p_back = qp::norm_cdf(z);
    CHECK(std::abs(p_back - p) < 2e-9);
  }
  std::cout << "[SIMD/QMC 1] Acklam norm_inv_cdf round-trip PASSED (< 2e-9)\n";

  // 2. AVX2 SIMD batch Black-Scholes vs exact scalar across 50,000 random options
  constexpr std::size_t kN = 50'003;  // Non-multiple of 4 to test tail loop too
  std::mt19937_64 rng(2026);
  std::uniform_real_distribution<double> u_s(60.0, 150.0);
  std::uniform_real_distribution<double> u_k(60.0, 150.0);
  std::uniform_real_distribution<double> u_t(0.05, 3.0);
  std::uniform_real_distribution<double> u_v(0.08, 0.80);

  std::vector<double> S(kN), K(kN), T(kN), sig(kN);
  for (std::size_t i = 0; i < kN; ++i) {
    S[i] = u_s(rng);
    K[i] = u_k(rng);
    T[i] = u_t(rng);
    sig[i] = u_v(rng);
  }
  qp::simd::OptionBatchSoA batch{S.data(), K.data(), T.data(), sig.data(), 0.04, 0.01, kN};
  std::vector<double> out_scalar(kN), out_avx2(kN), out_omp(kN);
  qp::simd::bs_call_batch_scalar(batch, out_scalar.data());
  qp::simd::bs_call_batch_avx2(batch, out_avx2.data());
  qp::simd::bs_call_batch_avx2_omp(batch, out_omp.data());

  double max_err = 0.0;
  for (std::size_t i = 0; i < kN; ++i) {
    max_err = std::max(max_err, std::abs(out_avx2[i] - out_scalar[i]));
    CHECK(std::abs(out_omp[i] - out_avx2[i]) < 1e-13);
  }
  CHECK(max_err < 2e-5);  // < 0.002 cents across 50k options!
  std::cout << "[SIMD/QMC 2] AVX2 + OpenMP BS batch matches exact scalar PASSED (max_err="
            << max_err << ")\n";

  // 3. Sobol QMC & Kemna-Vorst Control Variate variance reduction on 12-step Asian Call
  const auto mc_plain = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, 16'384, false, false, 7);
  const auto mc_cv    = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, 16'384, false, true, 7);
  const auto qmc_cv   = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, 16'384, true, true, 7);

  // Control variate reduces SE by > 10x!
  CHECK(mc_cv.se < mc_plain.se * 0.10);
  CHECK(std::abs(qmc_cv.price - mc_cv.price) < 4.0 * mc_cv.se + 0.01);
  std::cout << "[SIMD/QMC 3] Asian Call CV & Sobol QMC PASSED (plain SE=" << mc_plain.se
            << ", CV SE=" << mc_cv.se << ", QMC+CV px=" << qmc_cv.price << ")\n";
  return 0;
}
