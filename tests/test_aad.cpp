#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "qp/aad.hpp"
#include "qp/math_utils.hpp"
#include "qp/monte_carlo.hpp"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  // 1. Analytical Black-Scholes AAD Greeks vs exact closed-form formulas (< 1e-12)
  for (bool is_call : {true, false}) {
    for (double K : {85.0, 100.0, 120.0}) {
      const auto ref = qp::bs_analytical(100.0, K, 0.75, 0.25, 0.04, 0.015, is_call);
      const auto aad = qp::aad::bs_aad_greeks(100.0, K, 0.75, 0.25, 0.04, 0.015, is_call);
      CHECK(std::abs(aad.price - ref.price) < 1e-12);
      CHECK(std::abs(aad.delta - ref.delta) < 1e-12);
      CHECK(std::abs(aad.vega - ref.vega) < 1e-12);
      CHECK(std::abs(aad.rho - ref.rho) < 1e-12);
      CHECK(std::abs(aad.theta - ref.theta) < 1e-12);
    }
  }
  std::cout << "[AAD 1] Exact BS 5-Greeks in 1 reverse sweep PASSED (< 1e-12)\n";

  // 2. 10-asset correlated Basket MC: ALL 21 AAD Greeks vs Bump-and-Revalue CRN!
  qp::mc::BasketSpec spec{};
  constexpr std::size_t kAssets = 10;
  spec.spots.assign(kAssets, 100.0);
  spec.vols.resize(kAssets);
  spec.weights.assign(kAssets, 1.0 / static_cast<double>(kAssets));
  for (std::size_t i = 0; i < kAssets; ++i) {
    spec.spots[i] = 95.0 + 1.5 * static_cast<double>(i);
    spec.vols[i]  = 0.18 + 0.015 * static_cast<double>(i);
  }
  spec.corr = 0.40;
  spec.strike = 100.0;
  spec.tau = 1.0;
  spec.r = 0.03;

  const auto aad_res  = qp::mc::price_basket_aad(spec, 30'000, 123);
  const auto bump_res = qp::mc::price_basket_bump_revalue(spec, 30'000, 123);

  // Also check rho with central difference to eliminate one-sided truncation bias
  qp::mc::BasketSpec sp_up = spec; sp_up.r += 1e-5;
  qp::mc::BasketSpec sp_dn = spec; sp_dn.r -= 1e-5;
  const double central_rho =
      (qp::mc::price_basket_scalar(sp_up, 30'000, 123) -
       qp::mc::price_basket_scalar(sp_dn, 30'000, 123)) / 2e-5;
  std::cout << "  rho: AAD=" << aad_res.rho << ", central=" << central_rho
            << ", fwd_bump=" << bump_res.rho << "\n";

  CHECK(std::abs(aad_res.price - bump_res.price) < 1e-11);
  CHECK(std::abs(aad_res.rho - central_rho) < 5e-3);
  for (std::size_t i = 0; i < kAssets; ++i) {
    CHECK(std::abs(aad_res.deltas[i] - bump_res.deltas[i]) < 2e-3);
    CHECK(std::abs(aad_res.vegas[i] - bump_res.vegas[i]) < 5e-3);
  }
  std::cout << "[AAD 2] 10-asset Basket MC (21 Greeks) matches CRN Bump-and-Revalue PASSED\n";
  return 0;
}
