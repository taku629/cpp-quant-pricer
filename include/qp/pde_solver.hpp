#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace qp::pde {

enum class PayoffType {
  EuropeanCall,
  EuropeanPut,
  DigitalCall,
  UpAndOutCall,
  AmericanPut,
};

struct PdeSpec {
  double      S0      = 100.0;
  double      K       = 100.0;
  double      T       = 1.0;
  double      sigma   = 0.20;
  double      r       = 0.05;
  double      q       = 0.0;
  double      barrier = 130.0;  // Used for UpAndOutCall
  PayoffType  payoff  = PayoffType::EuropeanCall;
  std::size_t n_space = 400;    // Spatial grid points
  std::size_t n_time  = 200;    // Time steps
  bool        rannacher = true; // 4 half-step implicit Euler startup to suppress CN oscillations
};

struct PdeResult {
  double price = 0.0;
  double delta = 0.0;
  double gamma = 0.0;
};

// O(M) Thomas algorithm tridiagonal solver (reuses caller buffers, 0 heap allocs per time step).
inline void solve_tridiagonal(const std::vector<double>& a, const std::vector<double>& b,
                              const std::vector<double>& c, const std::vector<double>& rhs,
                              std::vector<double>& c_prime, std::vector<double>& d_prime,
                              std::vector<double>& x) noexcept {
  const std::size_t m = b.size();
  c_prime[0] = c[0] / b[0];
  d_prime[0] = rhs[0] / b[0];
  for (std::size_t i = 1; i < m; ++i) {
    const double denom = b[i] - a[i] * c_prime[i - 1];
    c_prime[i] = (i + 1 < m) ? (c[i] / denom) : 0.0;
    d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
  }
  x[m - 1] = d_prime[m - 1];
  for (std::size_t i = m - 1; i-- > 0;) {
    x[i] = d_prime[i] - c_prime[i] * x[i + 1];
  }
}

// Solves the Black-Scholes log-spot PDE:
//   dV/dtau = 0.5*sigma^2 * V_xx + (r - q - 0.5*sigma^2) * V_x - r * V
// using Crank-Nicolson with Rannacher startup smoothing (and PSOR for American Put).
[[nodiscard]] inline PdeResult solve_bs_pde(const PdeSpec& spec) {
  const double v2 = spec.sigma * spec.sigma;
  const double mu = spec.r - spec.q - 0.5 * v2;
  const double span = std::max(5.5 * spec.sigma * std::sqrt(spec.T), 1.2);

  const double x_center = std::log(spec.S0);
  const double x_min = x_center - span;
  const double x_max = (spec.payoff == PayoffType::UpAndOutCall) ? std::log(spec.barrier)
                                                                 : (x_center + span);

  const std::size_t N = spec.n_space;
  const double dx = (x_max - x_min) / static_cast<double>(N);
  std::vector<double> x_grid(N + 1);
  std::vector<double> S_grid(N + 1);
  std::vector<double> V(N + 1, 0.0);
  std::vector<double> intrinsic(N + 1, 0.0);

  for (std::size_t i = 0; i <= N; ++i) {
    x_grid[i] = x_min + static_cast<double>(i) * dx;
    S_grid[i] = std::exp(x_grid[i]);
    switch (spec.payoff) {
      case PayoffType::EuropeanCall:
        V[i] = std::max(S_grid[i] - spec.K, 0.0);
        break;
      case PayoffType::EuropeanPut:
      case PayoffType::AmericanPut:
        V[i] = std::max(spec.K - S_grid[i], 0.0);
        break;
      case PayoffType::DigitalCall: {
        const double x_k = std::log(spec.K);
        const double lo = x_grid[i] - 0.5 * dx;
        const double hi = x_grid[i] + 0.5 * dx;
        if (hi <= x_k) {
          V[i] = 0.0;
        } else if (lo >= x_k) {
          V[i] = 1.0;
        } else {
          V[i] = (hi - x_k) / dx;
        }
        break;
      }
      case PayoffType::UpAndOutCall:
        V[i] = (i < N) ? std::max(S_grid[i] - spec.K, 0.0) : 0.0;
        break;
    }
    intrinsic[i] = V[i];
  }

  // Interior spatial operator L(V)_i = l_low * V_{i-1} + l_mid * V_i + l_up * V_{i+1}
  const double l_low = 0.5 * v2 / (dx * dx) - 0.5 * mu / dx;
  const double l_mid = -v2 / (dx * dx) - spec.r;
  const double l_up  = 0.5 * v2 / (dx * dx) + 0.5 * mu / dx;

  const std::size_t M = N - 1;  // Number of interior nodes i = 1..N-1
  std::vector<double> a(M), b(M), c(M), rhs(M), c_prime(M), d_prime(M), sol(M);

  auto boundary_values = [&](double tau_next) -> std::pair<double, double> {
    const double df_r = std::exp(-spec.r * tau_next);
    const double df_q = std::exp(-spec.q * tau_next);
    switch (spec.payoff) {
      case PayoffType::EuropeanCall:
        return {0.0, std::max(S_grid[N] * df_q - spec.K * df_r, 0.0)};
      case PayoffType::EuropeanPut:
        return {std::max(spec.K * df_r - S_grid[0] * df_q, 0.0), 0.0};
      case PayoffType::AmericanPut:
        return {std::max(spec.K - S_grid[0], 0.0), 0.0};
      case PayoffType::DigitalCall:
        return {0.0, df_r};
      case PayoffType::UpAndOutCall:
        return {0.0, 0.0};  // Absorbing barrier at x_max = log(H)
    }
    return {0.0, 0.0};
  };

  auto step_theta = [&](double dt, double theta, double tau_next) {
    const auto [bc_lo, bc_hi] = boundary_values(tau_next);
    const double alpha = theta * dt;
    const double beta  = (1.0 - theta) * dt;

    for (std::size_t k = 0; k < M; ++k) {
      const std::size_t i = k + 1;
      a[k] = -alpha * l_low;
      b[k] = 1.0 - alpha * l_mid;
      c[k] = -alpha * l_up;
      rhs[k] = V[i] + beta * (l_low * V[i - 1] + l_mid * V[i] + l_up * V[i + 1]);
    }
    rhs[0]     += alpha * l_low * bc_lo;
    rhs[M - 1] += alpha * l_up * bc_hi;

    if (spec.payoff == PayoffType::AmericanPut) {
      // Projected SOR (PSOR) for free-boundary linear complementarity problem
      for (std::size_t k = 0; k < M; ++k) sol[k] = V[k + 1];
      constexpr double omega = 1.25;
      for (int iter = 0; iter < 150; ++iter) {
        double max_diff = 0.0;
        for (std::size_t k = 0; k < M; ++k) {
          const double left  = (k > 0) ? (a[k] * sol[k - 1]) : 0.0;
          const double right = (k + 1 < M) ? (c[k] * sol[k + 1]) : 0.0;
          const double gs = (rhs[k] - left - right) / b[k];
          const double val = std::max(intrinsic[k + 1], sol[k] + omega * (gs - sol[k]));
          max_diff = std::max(max_diff, std::abs(val - sol[k]));
          sol[k] = val;
        }
        if (max_diff < 1e-10) break;
      }
    } else {
      solve_tridiagonal(a, b, c, rhs, c_prime, d_prime, sol);
    }

    V[0] = bc_lo;
    V[N] = bc_hi;
    for (std::size_t k = 0; k < M; ++k) {
      V[k + 1] = sol[k];
    }
  };

  const double dt = spec.T / static_cast<double>(spec.n_time);
  double tau = 0.0;
  std::size_t start_step = 0;

  if (spec.rannacher && spec.n_time >= 4) {
    // 4 half-steps of fully implicit Euler (theta = 1.0) covering 2 * dt
    for (int k = 0; k < 4; ++k) {
      tau += 0.5 * dt;
      step_theta(0.5 * dt, 1.0, tau);
    }
    start_step = 2;
  }

  // Remaining steps with second-order Crank-Nicolson (theta = 0.5)
  for (std::size_t s = start_step; s < spec.n_time; ++s) {
    tau += dt;
    step_theta(dt, 0.5, tau);
  }

  // Cubic/linear interpolation at x0 = log(S0) + finite-difference Delta & Gamma
  const double pos = (x_center - x_min) / dx;
  const std::size_t idx = std::clamp<std::size_t>(static_cast<std::size_t>(pos), 1, N - 2);
  const double frac = pos - static_cast<double>(idx);

  const double price = V[idx] * (1.0 - frac) + V[idx + 1] * frac;
  // Delta = (1/S) * dV/dx; Gamma = (1/S^2) * (d^2V/dx^2 - dV/dx)
  const double dv_dx   = (V[idx + 1] - V[idx - 1]) / (2.0 * dx);
  const double d2v_dx2 = (V[idx + 1] - 2.0 * V[idx] + V[idx - 1]) / (dx * dx);
  const double delta   = dv_dx / S_grid[idx];
  const double gamma   = (d2v_dx2 - dv_dx) / (S_grid[idx] * S_grid[idx]);

  return PdeResult{price, delta, gamma};
}

}  // namespace qp::pde
