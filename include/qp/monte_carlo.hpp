#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "qp/aad.hpp"
#include "qp/math_utils.hpp"
#include "qp/sobol.hpp"

namespace qp::mc {

// Deterministic SplitMix64 PRNG for thread-independent reproducible Monte Carlo streams.
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

  [[nodiscard]] std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  [[nodiscard]] double next_uniform() noexcept {
    return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  }

  [[nodiscard]] double next_normal() noexcept { return norm_inv_cdf(next_uniform()); }

 private:
  std::uint64_t state_;
};

struct BasketSpec {
  std::vector<double> spots;
  std::vector<double> vols;
  std::vector<double> weights;
  double              corr   = 0.35;  // Equicorrelation factor rho in [0, 1)
  double              strike = 100.0;
  double              tau    = 1.0;
  double              r      = 0.03;
};

struct BasketGreeksResult {
  double              price = 0.0;
  double              se    = 0.0;
  std::vector<double> deltas;  // dV/dS_i
  std::vector<double> vegas;   // dV/dsigma_i
  double              rho = 0.0;
};

// Evaluates equal-factor correlated basket call using one-factor Cholesky decomposition:
//   Z_i = sqrt(corr) * Z_common + sqrt(1 - corr) * Z_idio_i   (exact O(N) correlation!)
// Computes price + ALL (2N + 1) pathwise Greeks simultaneously via Reverse-Mode AAD in ONE pass!
[[nodiscard]] inline BasketGreeksResult price_basket_aad(const BasketSpec& spec,
                                                         std::size_t n_paths,
                                                         std::uint64_t seed = 42) {
  const std::size_t d = spec.spots.size();
  const double sqrt_c  = std::sqrt(spec.corr);
  const double sqrt_1c = std::sqrt(1.0 - spec.corr);

  double sum_p = 0.0;
  double sum_p2 = 0.0;
  std::vector<double> sum_delta(d, 0.0);
  std::vector<double> sum_vega(d, 0.0);
  double sum_rho = 0.0;

#pragma omp parallel
  {
    aad::Tape tape(d * 18 + 64);
    std::vector<aad::Var> S_vars(d);
    std::vector<aad::Var> sig_vars(d);
    std::vector<double> loc_delta(d, 0.0);
    std::vector<double> loc_vega(d, 0.0);
    double loc_p = 0.0, loc_p2 = 0.0, loc_rho = 0.0;

#pragma omp for schedule(static)
    for (std::size_t p = 0; p < n_paths; ++p) {
      // Antithetic pair per path index for variance reduction
      SplitMix64 rng(seed ^ (static_cast<std::uint64_t>(p) * 0x9e3779b97f4a7c15ULL));
      const double z_comm = rng.next_normal();
      std::vector<double> z_idio(d);
      for (std::size_t j = 0; j < d; ++j) {
        z_idio[j] = rng.next_normal();
      }

      double pair_p = 0.0;
      for (double sign : {1.0, -1.0}) {
        tape.clear();
        aad::Var r_var(&tape, spec.r);
        aad::Var df = aad::exp(r_var * (-spec.tau));
        aad::Var basket(&tape, 0.0);

        for (std::size_t j = 0; j < d; ++j) {
          S_vars[j]   = aad::Var(&tape, spec.spots[j]);
          sig_vars[j] = aad::Var(&tape, spec.vols[j]);
          const double z_j = sign * (sqrt_c * z_comm + sqrt_1c * z_idio[j]);
          const double sq_dt_z = std::sqrt(spec.tau) * z_j;
          aad::Var exponent = (r_var - 0.5 * sig_vars[j] * sig_vars[j]) * spec.tau +
                              sig_vars[j] * sq_dt_z;
          aad::Var ST_j = S_vars[j] * aad::exp(exponent);
          basket += ST_j * spec.weights[j];
        }

        aad::Var payoff = aad::max_zero(basket - spec.strike);
        aad::Var pv     = df * payoff;
        pv.backward();

        pair_p += 0.5 * pv.val();
        loc_rho += 0.5 * r_var.grad();
        for (std::size_t j = 0; j < d; ++j) {
          loc_delta[j] += 0.5 * S_vars[j].grad();
          loc_vega[j]  += 0.5 * sig_vars[j].grad();
        }
      }
      loc_p  += pair_p;
      loc_p2 += pair_p * pair_p;
    }

#pragma omp critical
    {
      sum_p   += loc_p;
      sum_p2  += loc_p2;
      sum_rho += loc_rho;
      for (std::size_t j = 0; j < d; ++j) {
        sum_delta[j] += loc_delta[j];
        sum_vega[j]  += loc_vega[j];
      }
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n_paths);
  BasketGreeksResult res{};
  res.price = sum_p * inv_n;
  const double var = std::max(0.0, sum_p2 * inv_n - res.price * res.price);
  res.se = std::sqrt(var * inv_n);
  res.rho = sum_rho * inv_n;
  res.deltas.resize(d);
  res.vegas.resize(d);
  for (std::size_t j = 0; j < d; ++j) {
    res.deltas[j] = sum_delta[j] * inv_n;
    res.vegas[j]  = sum_vega[j] * inv_n;
  }
  return res;
}

// Pure scalar forward basket price (used by Bump-and-Revalue finite differences).
[[nodiscard]] inline double price_basket_scalar(const BasketSpec& spec, std::size_t n_paths,
                                                std::uint64_t seed = 42) {
  const std::size_t d = spec.spots.size();
  const double sqrt_c  = std::sqrt(spec.corr);
  const double sqrt_1c = std::sqrt(1.0 - spec.corr);
  const double sqrt_t  = std::sqrt(spec.tau);
  const double df      = std::exp(-spec.r * spec.tau);

  double sum_p = 0.0;
#pragma omp parallel for reduction(+ : sum_p) schedule(static)
  for (std::size_t p = 0; p < n_paths; ++p) {
    SplitMix64 rng(seed ^ (static_cast<std::uint64_t>(p) * 0x9e3779b97f4a7c15ULL));
    const double z_comm = rng.next_normal();
    double b_pos = 0.0;
    double b_neg = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
      const double z = sqrt_c * z_comm + sqrt_1c * rng.next_normal();
      const double drift = (spec.r - 0.5 * spec.vols[j] * spec.vols[j]) * spec.tau;
      const double diff  = spec.vols[j] * sqrt_t * z;
      b_pos += spec.weights[j] * spec.spots[j] * std::exp(drift + diff);
      b_neg += spec.weights[j] * spec.spots[j] * std::exp(drift - diff);
    }
    const double p_pos = df * std::max(b_pos - spec.strike, 0.0);
    const double p_neg = df * std::max(b_neg - spec.strike, 0.0);
    sum_p += 0.5 * (p_pos + p_neg);
  }
  return sum_p / static_cast<double>(n_paths);
}

// Bump-and-Revalue finite differences using Common Random Numbers (CRN): requires (2N + 2) runs!
[[nodiscard]] inline BasketGreeksResult price_basket_bump_revalue(const BasketSpec& spec,
                                                                  std::size_t n_paths,
                                                                  std::uint64_t seed = 42) {
  const std::size_t d = spec.spots.size();
  BasketGreeksResult res{};
  res.price = price_basket_scalar(spec, n_paths, seed);
  res.deltas.resize(d);
  res.vegas.resize(d);

  constexpr double eps_s = 1e-3;
  constexpr double eps_v = 1e-4;
  constexpr double eps_r = 1e-4;

  for (std::size_t j = 0; j < d; ++j) {
    BasketSpec bumped = spec;
    bumped.spots[j] += eps_s;
    res.deltas[j] = (price_basket_scalar(bumped, n_paths, seed) - res.price) / eps_s;
  }
  for (std::size_t j = 0; j < d; ++j) {
    BasketSpec bumped = spec;
    bumped.vols[j] += eps_v;
    res.vegas[j] = (price_basket_scalar(bumped, n_paths, seed) - res.price) / eps_v;
  }
  {
    BasketSpec bumped = spec;
    bumped.r += eps_r;
    res.rho = (price_basket_scalar(bumped, n_paths, seed) - res.price) / eps_r;
  }
  return res;
}

// Arithmetic-Average Asian Call pricing comparing PRNG vs Antithetic vs Control Variate vs Sobol QMC.
// Control variate uses the exact closed-form Kemna-Vorst (1990) Geometric-Average Asian Call!
[[nodiscard]] inline double geometric_asian_call_exact(double S0, double K, double T, double sigma,
                                                       double r, std::size_t m_steps) noexcept {
  const double m = static_cast<double>(m_steps);
  const double sig_g = sigma * std::sqrt((2.0 * m + 1.0) / (6.0 * (m + 1.0)));
  const double rho_g = 0.5 * (r - 0.5 * sigma * sigma + sig_g * sig_g);
  const double sqrt_T = std::sqrt(T);
  const double d1 = (std::log(S0 / K) + (rho_g + 0.5 * sig_g * sig_g) * T) / (sig_g * sqrt_T);
  const double d2 = d1 - sig_g * sqrt_T;
  return std::exp(-r * T) * (S0 * std::exp(rho_g * T) * norm_cdf(d1) - K * norm_cdf(d2));
}

struct AsianMcSummary {
  double price = 0.0;
  double se    = 0.0;
};

[[nodiscard]] inline AsianMcSummary price_asian_call_mc(double S0, double K, double T, double sigma,
                                                        double r, std::size_t m_steps,
                                                        std::size_t n_paths, bool use_sobol,
                                                        bool use_control_variate,
                                                        std::uint64_t seed = 42) {
  const double dt = T / static_cast<double>(m_steps);
  const double drift = (r - 0.5 * sigma * sigma) * dt;
  const double vol_dt = sigma * std::sqrt(dt);
  const double df = std::exp(-r * T);
  const double exact_geo = geometric_asian_call_exact(S0, K, T, sigma, r, m_steps);

  SobolGenerator sobol(use_sobol ? m_steps : 1);
  SplitMix64 rng(seed);
  std::vector<double> u(m_steps);

  double sum_y = 0.0;
  double sum_y2 = 0.0;

  for (std::size_t p = 0; p < n_paths; ++p) {
    if (use_sobol) {
      sobol.next(u.data());
    } else {
      for (std::size_t k = 0; k < m_steps; ++k) u[k] = rng.next_uniform();
    }

    double S = S0;
    double sum_S = 0.0;
    double sum_log_S = 0.0;
    for (std::size_t k = 0; k < m_steps; ++k) {
      const double z = norm_inv_cdf(u[k]);
      S *= std::exp(drift + vol_dt * z);
      sum_S += S;
      sum_log_S += std::log(S);
    }
    const double arith_avg = sum_S / static_cast<double>(m_steps);
    const double geo_avg   = std::exp(sum_log_S / static_cast<double>(m_steps));

    const double pay_a = df * std::max(arith_avg - K, 0.0);
    const double pay_g = df * std::max(geo_avg - K, 0.0);
    const double y = use_control_variate ? (pay_a + (exact_geo - pay_g)) : pay_a;
    sum_y += y;
    sum_y2 += y * y;
  }

  const double inv_n = 1.0 / static_cast<double>(n_paths);
  const double mean = sum_y * inv_n;
  const double var = std::max(0.0, sum_y2 * inv_n - mean * mean);
  return AsianMcSummary{mean, std::sqrt(var * inv_n)};
}

}  // namespace qp::mc
