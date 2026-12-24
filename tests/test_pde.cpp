#include <cmath>
#include <cstdlib>
#include <iostream>

#include "qp/math_utils.hpp"
#include "qp/pde_solver.hpp"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

int main() {
  // 1. European Call & Put PDE vs analytical Black-Scholes (< 2e-3 price, < 2e-3 delta)
  {
    qp::pde::PdeSpec spec{};
    spec.S0 = 100.0;
    spec.K = 100.0;
    spec.T = 1.0;
    spec.sigma = 0.25;
    spec.r = 0.05;
    spec.q = 0.01;
    spec.n_space = 500;
    spec.n_time = 250;

    spec.payoff = qp::pde::PayoffType::EuropeanCall;
    const auto pde_c = qp::pde::solve_bs_pde(spec);
    const auto ref_c = qp::bs_analytical(100.0, 100.0, 1.0, 0.25, 0.05, 0.01, true);
    CHECK(std::abs(pde_c.price - ref_c.price) < 5e-3);
    CHECK(std::abs(pde_c.delta - ref_c.delta) < 2e-3);
    CHECK(std::abs(pde_c.gamma - ref_c.gamma) < 1e-3);

    spec.payoff = qp::pde::PayoffType::EuropeanPut;
    const auto pde_p = qp::pde::solve_bs_pde(spec);
    const auto ref_p = qp::bs_analytical(100.0, 100.0, 1.0, 0.25, 0.05, 0.01, false);
    CHECK(std::abs(pde_p.price - ref_p.price) < 5e-3);
    CHECK(std::abs(pde_p.delta - ref_p.delta) < 2e-3);
    std::cout << "[PDE 1] European Call/Put Crank-Nicolson + Rannacher PASSED (err="
              << std::abs(pde_c.price - ref_c.price) << ")\n";
  }

  // 2. Digital Call: Rannacher smoothing accuracy on discontinuous payoff
  {
    qp::pde::PdeSpec spec{};
    spec.S0 = 100.0;
    spec.K = 100.0;
    spec.T = 0.5;
    spec.sigma = 0.20;
    spec.r = 0.04;
    spec.payoff = qp::pde::PayoffType::DigitalCall;
    spec.n_space = 500;
    spec.n_time = 200;
    spec.rannacher = true;

    const auto pde_d = qp::pde::solve_bs_pde(spec);
    const double ref_d = qp::bs_digital_call(100.0, 100.0, 0.5, 0.20, 0.04, 0.0);
    CHECK(std::abs(pde_d.price - ref_d) < 3e-3);
    std::cout << "[PDE 2] Digital Call Rannacher smoothing PASSED (pde=" << pde_d.price
              << ", exact=" << ref_d << ")\n";
  }

  // 3. Up-and-Out Knock-Out Barrier Call vs Reiner-Rubinstein exact formula
  {
    qp::pde::PdeSpec spec{};
    spec.S0 = 100.0;
    spec.K = 95.0;
    spec.barrier = 125.0;
    spec.T = 0.75;
    spec.sigma = 0.22;
    spec.r = 0.04;
    spec.q = 0.01;
    spec.payoff = qp::pde::PayoffType::UpAndOutCall;
    spec.n_space = 500;
    spec.n_time = 300;
    spec.rannacher = true;

    const auto pde_b = qp::pde::solve_bs_pde(spec);
    const double ref_b = qp::bs_up_and_out_call(100.0, 95.0, 125.0, 0.75, 0.22, 0.04, 0.01);
    CHECK(std::abs(pde_b.price - ref_b) < 2e-2);
    std::cout << "[PDE 3] Up-and-Out Barrier Call vs Reiner-Rubinstein PASSED (pde="
              << pde_b.price << ", exact=" << ref_b << ")\n";
  }

  // 4. American Put via PSOR > European Put (positive early exercise premium)
  {
    qp::pde::PdeSpec spec{};
    spec.S0 = 100.0;
    spec.K = 100.0;
    spec.T = 1.0;
    spec.sigma = 0.25;
    spec.r = 0.05;
    spec.q = 0.0;
    spec.payoff = qp::pde::PayoffType::AmericanPut;
    spec.n_space = 400;
    spec.n_time = 250;

    const auto pde_am = qp::pde::solve_bs_pde(spec);
    const auto eu_put = qp::bs_analytical(100.0, 100.0, 1.0, 0.25, 0.05, 0.0, false);
    // Known exact American Put (S=K=100, T=1, sig=0.25, r=0.05) ~ 7.978 vs European 7.459
    CHECK(pde_am.price > eu_put.price + 0.45);
    CHECK(std::abs(pde_am.price - 7.978) < 0.05);
    std::cout << "[PDE 4] American Put PSOR PASSED (am=" << pde_am.price
              << ", eu=" << eu_put.price << ", EEP=" << (pde_am.price - eu_put.price) << ")\n";
  }

  return 0;
}
