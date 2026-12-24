#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "qp/aad.hpp"
#include "qp/math_utils.hpp"
#include "qp/monte_carlo.hpp"
#include "qp/pde_solver.hpp"
#include "qp/simd_bs.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
  const std::string json_out = (argc >= 2) ? argv[1] : "";

  // ------------------------------------------------------------------
  // 1. Batch Black-Scholes Throughput: Scalar vs AVX2 vs AVX2 + OpenMP
  // ------------------------------------------------------------------
  constexpr std::size_t kBatchN = 1'000'000;
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u_s(70.0, 130.0);
  std::uniform_real_distribution<double> u_k(70.0, 130.0);
  std::uniform_real_distribution<double> u_t(0.1, 2.5);
  std::uniform_real_distribution<double> u_v(0.10, 0.60);

  std::vector<double> S(kBatchN), K(kBatchN), T(kBatchN), sig(kBatchN), out(kBatchN);
  for (std::size_t i = 0; i < kBatchN; ++i) {
    S[i] = u_s(rng);
    K[i] = u_k(rng);
    T[i] = u_t(rng);
    sig[i] = u_v(rng);
  }
  qp::simd::OptionBatchSoA batch{S.data(), K.data(), T.data(), sig.data(), 0.04, 0.01, kBatchN};

  auto time_fn = [&](auto fn, int repeats) {
    fn();  // Warmup
    const auto t0 = Clock::now();
    for (int r = 0; r < repeats; ++r) fn();
    const auto t1 = Clock::now();
    return std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(repeats);
  };

  const double sec_scalar = time_fn([&]() { qp::simd::bs_call_batch_scalar(batch, out.data()); }, 5);
  const double sec_avx2   = time_fn([&]() { qp::simd::bs_call_batch_avx2(batch, out.data()); }, 10);
  const double sec_omp    = time_fn([&]() { qp::simd::bs_call_batch_avx2_omp(batch, out.data()); }, 15);

  const double mops_scalar = static_cast<double>(kBatchN) / sec_scalar / 1e6;
  const double mops_avx2   = static_cast<double>(kBatchN) / sec_avx2 / 1e6;
  const double mops_omp    = static_cast<double>(kBatchN) / sec_omp / 1e6;

  std::cout << "=== 1. Batch Black-Scholes Pricing (1,000,000 options) ===\n"
            << std::fixed << std::setprecision(2)
            << "  Scalar C++20:        " << (sec_scalar * 1e3) << " ms (" << mops_scalar << " M opts/s)\n"
            << "  AVX2+FMA (1 core):   " << (sec_avx2 * 1e3) << " ms (" << mops_avx2 << " M opts/s, "
            << (sec_scalar / sec_avx2) << "x)\n"
            << "  AVX2+FMA + OpenMP:   " << (sec_omp * 1e3) << " ms (" << mops_omp << " M opts/s, "
            << (sec_scalar / sec_omp) << "x)\n";

  // ------------------------------------------------------------------
  // 2. AAD vs Bump-and-Revalue Scaling on N-Asset Correlated Basket MC
  // ------------------------------------------------------------------
  struct AadRow {
    std::size_t assets;
    std::size_t greeks;
    double      aad_ms;
    double      bump_ms;
    double      speedup;
  };
  std::vector<AadRow> aad_rows;
  std::cout << "\n=== 2. Reverse-Mode AAD vs Bump-and-Revalue (Basket MC, 20k antithetic paths) ===\n";
  for (std::size_t d : {1UL, 5UL, 10UL, 25UL, 50UL}) {
    qp::mc::BasketSpec spec{};
    spec.spots.assign(d, 100.0);
    spec.vols.assign(d, 0.22);
    spec.weights.assign(d, 1.0 / static_cast<double>(d));
    spec.corr = 0.35;
    spec.strike = 100.0;
    spec.tau = 1.0;
    spec.r = 0.03;

    const auto ta0 = Clock::now();
    const auto r_aad = qp::mc::price_basket_aad(spec, 20'000, 42);
    const auto ta1 = Clock::now();
    const double aad_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();

    const auto tb0 = Clock::now();
    const auto r_bump = qp::mc::price_basket_bump_revalue(spec, 20'000, 42);
    const auto tb1 = Clock::now();
    const double bump_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    if (std::abs(r_aad.price - r_bump.price) > 1e-9) {
      std::cerr << "ERROR: AAD vs Bump price mismatch!\n";
      return 1;
    }
    const double sp = bump_ms / aad_ms;
    aad_rows.push_back({d, 2 * d + 1, aad_ms, bump_ms, sp});
    std::cout << "  N=" << std::setw(2) << d << " (" << std::setw(3) << (2 * d + 1)
              << " Greeks) | AAD=" << std::setw(7) << aad_ms << " ms | Bump=" << std::setw(8)
              << bump_ms << " ms | Speedup=" << std::setw(5) << sp << "x\n";
  }

  // ------------------------------------------------------------------
  // 3. Variance Reduction & QMC Convergence (12-step Asian Call)
  // ------------------------------------------------------------------
  struct QmcRow {
    std::size_t n_paths;
    double      prng_se;
    double      cv_se;
    double      qmc_cv_err;
  };
  // High-precision Sobol+CV reference at 262,144 paths
  const double asian_ref =
      qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, 262'144, true, true, 99).price;
  std::vector<QmcRow> qmc_rows;
  std::cout << "\n=== 3. 12-Step Asian Call Variance Reduction (ref=" << std::setprecision(5)
            << asian_ref << ") ===\n";
  for (std::size_t np : {1024UL, 4096UL, 16384UL, 65536UL}) {
    const auto p_plain = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, np, false, false, 7);
    const auto p_cv    = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, np, false, true, 7);
    const auto p_qmc   = qp::mc::price_asian_call_mc(100.0, 100.0, 1.0, 0.25, 0.05, 12, np, true, true, 7);
    const double q_err = std::abs(p_qmc.price - asian_ref);
    qmc_rows.push_back({np, p_plain.se, p_cv.se, q_err});
    std::cout << "  N=" << std::setw(5) << np << " | PRNG SE=" << std::setprecision(5) << p_plain.se
              << " | PRNG+CV SE=" << p_cv.se << " (" << std::setprecision(1)
              << (p_plain.se / p_cv.se) << "x tighter) | Sobol+CV |err|=" << std::setprecision(6)
              << q_err << "\n";
  }

  // ------------------------------------------------------------------
  // 4. Crank-Nicolson + Rannacher PDE Benchmarks
  // ------------------------------------------------------------------
  qp::pde::PdeSpec barrier_spec{};
  barrier_spec.S0 = 100.0;
  barrier_spec.K = 95.0;
  barrier_spec.barrier = 125.0;
  barrier_spec.T = 0.75;
  barrier_spec.sigma = 0.22;
  barrier_spec.r = 0.04;
  barrier_spec.q = 0.01;
  barrier_spec.payoff = qp::pde::PayoffType::UpAndOutCall;
  barrier_spec.n_space = 500;
  barrier_spec.n_time = 300;
  const auto tp0 = Clock::now();
  const auto pde_bar = qp::pde::solve_bs_pde(barrier_spec);
  const auto tp1 = Clock::now();
  const double pde_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
  const double bar_ref = qp::bs_up_and_out_call(100.0, 95.0, 125.0, 0.75, 0.22, 0.04, 0.01);
  std::cout << "\n=== 4. Crank-Nicolson + Rannacher PDE (500x300 grid) ===\n"
            << std::setprecision(4) << "  Up-and-Out Barrier Call: PDE=" << pde_bar.price
            << " vs Exact=" << bar_ref << " (|err|=" << std::abs(pde_bar.price - bar_ref)
            << ", runtime=" << std::setprecision(2) << pde_ms << " ms)\n";

  if (!json_out.empty()) {
    std::ofstream jf(json_out);
    jf << "{\n"
       << "  \"batch_bs_1m\": {\n"
       << "    \"scalar_ms\": " << std::setprecision(4) << (sec_scalar * 1e3) << ",\n"
       << "    \"avx2_ms\": " << (sec_avx2 * 1e3) << ",\n"
       << "    \"avx2_omp_ms\": " << (sec_omp * 1e3) << ",\n"
       << "    \"scalar_mops\": " << mops_scalar << ",\n"
       << "    \"avx2_mops\": " << mops_avx2 << ",\n"
       << "    \"avx2_omp_mops\": " << mops_omp << "\n"
       << "  },\n"
       << "  \"aad_scaling\": [\n";
    for (std::size_t i = 0; i < aad_rows.size(); ++i) {
      const auto& r = aad_rows[i];
      jf << "    {\"assets\": " << r.assets << ", \"greeks\": " << r.greeks
         << ", \"aad_ms\": " << r.aad_ms << ", \"bump_ms\": " << r.bump_ms
         << ", \"speedup\": " << r.speedup << "}" << (i + 1 < aad_rows.size() ? "," : "") << "\n";
    }
    jf << "  ],\n"
       << "  \"qmc_asian\": [\n";
    for (std::size_t i = 0; i < qmc_rows.size(); ++i) {
      const auto& r = qmc_rows[i];
      jf << "    {\"n_paths\": " << r.n_paths << ", \"prng_se\": " << std::setprecision(6)
         << r.prng_se << ", \"cv_se\": " << r.cv_se << ", \"qmc_cv_err\": " << r.qmc_cv_err << "}"
         << (i + 1 < qmc_rows.size() ? "," : "") << "\n";
    }
    jf << "  ],\n"
       << "  \"pde_barrier\": {\"pde\": " << pde_bar.price << ", \"exact\": " << bar_ref
       << ", \"runtime_ms\": " << pde_ms << "}\n"
       << "}\n";
    std::cout << "\nWrote benchmark JSON to " << json_out << "\n";
  }
  return 0;
}
