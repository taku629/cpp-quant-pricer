#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "qp/math_utils.hpp"

namespace qp::aad {

// Compact 32-byte operation node stored in a flat contiguous arena tape (0 per-op heap allocs).
struct Node {
  double        w0   = 0.0;  // Local partial d(out)/d(arg0)
  double        w1   = 0.0;  // Local partial d(out)/d(arg1)
  std::uint32_t arg0 = 0;
  std::uint32_t arg1 = 0;
  std::uint8_t  arity = 0;   // 0 = leaf, 1 = unary, 2 = binary
};

// Reverse-mode Adjoint Algorithmic Differentiation (AAD) Tape.
// Computes ALL sensitivities (dY/dX_1 .. dY/dX_N) in a single O(ops) backward sweep,
// independent of the number of inputs N (eliminates O(N) bump-and-revalue cost).
class Tape {
 public:
  explicit Tape(std::size_t reserve_nodes = 4096) {
    nodes_.reserve(reserve_nodes);
    adjoints_.reserve(reserve_nodes);
  }

  void clear() noexcept { nodes_.clear(); }
  [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }

  std::uint32_t push_leaf() noexcept {
    const std::uint32_t idx = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(Node{0.0, 0.0, 0, 0, 0});
    return idx;
  }

  std::uint32_t push_unary(std::uint32_t a0, double w0) noexcept {
    const std::uint32_t idx = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(Node{w0, 0.0, a0, 0, 1});
    return idx;
  }

  std::uint32_t push_binary(std::uint32_t a0, double w0, std::uint32_t a1, double w1) noexcept {
    const std::uint32_t idx = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(Node{w0, w1, a0, a1, 2});
    return idx;
  }

  // Reverse sweep from output_idx back to 0.
  void propagate(std::uint32_t output_idx) noexcept {
    const std::size_t n = nodes_.size();
    adjoints_.assign(n, 0.0);
    if (output_idx >= n) return;
    adjoints_[output_idx] = 1.0;

    for (std::size_t i = static_cast<std::size_t>(output_idx) + 1; i-- > 0;) {
      const double adj = adjoints_[i];
      if (adj == 0.0) continue;
      const Node& nd = nodes_[i];
      if (nd.arity == 1) {
        adjoints_[nd.arg0] += adj * nd.w0;
      } else if (nd.arity == 2) {
        adjoints_[nd.arg0] += adj * nd.w0;
        adjoints_[nd.arg1] += adj * nd.w1;
      }
    }
  }

  [[nodiscard]] double adjoint(std::uint32_t idx) const noexcept { return adjoints_[idx]; }

 private:
  std::vector<Node>   nodes_;
  std::vector<double> adjoints_;
};

// Lightweight active variable (16 bytes: double value + tape pointer/index).
class Var {
 public:
  Var() noexcept = default;
  Var(Tape* tape, double val) noexcept : val_(val), tape_(tape), idx_(tape->push_leaf()) {}
  Var(Tape* tape, double val, std::uint32_t idx) noexcept : val_(val), tape_(tape), idx_(idx) {}

  [[nodiscard]] double        val() const noexcept { return val_; }
  [[nodiscard]] Tape*         tape() const noexcept { return tape_; }
  [[nodiscard]] std::uint32_t idx() const noexcept { return idx_; }
  [[nodiscard]] double        grad() const noexcept { return tape_->adjoint(idx_); }

  void backward() const noexcept { tape_->propagate(idx_); }

  friend Var operator-(const Var& x) noexcept {
    return Var(x.tape_, -x.val_, x.tape_->push_unary(x.idx_, -1.0));
  }

  friend Var operator+(const Var& a, const Var& b) noexcept {
    return Var(a.tape_, a.val_ + b.val_, a.tape_->push_binary(a.idx_, 1.0, b.idx_, 1.0));
  }
  friend Var operator+(const Var& a, double c) noexcept {
    return Var(a.tape_, a.val_ + c, a.tape_->push_unary(a.idx_, 1.0));
  }
  friend Var operator+(double c, const Var& b) noexcept { return b + c; }

  friend Var operator-(const Var& a, const Var& b) noexcept {
    return Var(a.tape_, a.val_ - b.val_, a.tape_->push_binary(a.idx_, 1.0, b.idx_, -1.0));
  }
  friend Var operator-(const Var& a, double c) noexcept {
    return Var(a.tape_, a.val_ - c, a.tape_->push_unary(a.idx_, 1.0));
  }
  friend Var operator-(double c, const Var& b) noexcept {
    return Var(b.tape_, c - b.val_, b.tape_->push_unary(b.idx_, -1.0));
  }

  friend Var operator*(const Var& a, const Var& b) noexcept {
    return Var(a.tape_, a.val_ * b.val_, a.tape_->push_binary(a.idx_, b.val_, b.idx_, a.val_));
  }
  friend Var operator*(const Var& a, double c) noexcept {
    return Var(a.tape_, a.val_ * c, a.tape_->push_unary(a.idx_, c));
  }
  friend Var operator*(double c, const Var& b) noexcept { return b * c; }

  friend Var operator/(const Var& a, const Var& b) noexcept {
    const double inv_b = 1.0 / b.val_;
    return Var(a.tape_, a.val_ * inv_b,
               a.tape_->push_binary(a.idx_, inv_b, b.idx_, -a.val_ * inv_b * inv_b));
  }
  friend Var operator/(const Var& a, double c) noexcept { return a * (1.0 / c); }
  friend Var operator/(double c, const Var& b) noexcept {
    const double inv_b = 1.0 / b.val_;
    return Var(b.tape_, c * inv_b, b.tape_->push_unary(b.idx_, -c * inv_b * inv_b));
  }

  Var& operator+=(const Var& o) noexcept {
    *this = *this + o;
    return *this;
  }

 private:
  double        val_  = 0.0;
  Tape*         tape_ = nullptr;
  std::uint32_t idx_  = 0;
};

[[nodiscard]] inline Var exp(const Var& x) noexcept {
  const double e = std::exp(x.val());
  return Var(x.tape(), e, x.tape()->push_unary(x.idx(), e));
}

[[nodiscard]] inline Var log(const Var& x) noexcept {
  return Var(x.tape(), std::log(x.val()), x.tape()->push_unary(x.idx(), 1.0 / x.val()));
}

[[nodiscard]] inline Var sqrt(const Var& x) noexcept {
  const double s = std::sqrt(x.val());
  return Var(x.tape(), s, x.tape()->push_unary(x.idx(), 0.5 / s));
}

[[nodiscard]] inline Var norm_cdf(const Var& x) noexcept {
  const double cdf = qp::norm_cdf(x.val());
  const double pdf = qp::norm_pdf(x.val());
  return Var(x.tape(), cdf, x.tape()->push_unary(x.idx(), pdf));
}

[[nodiscard]] inline Var max_zero(const Var& x) noexcept {
  if (x.val() > 0.0) {
    return Var(x.tape(), x.val(), x.tape()->push_unary(x.idx(), 1.0));
  }
  return Var(x.tape(), 0.0, x.tape()->push_leaf());
}

// Analytical Black-Scholes priced through the AAD tape -> all 5 sensitivities in 1 reverse sweep!
struct AadBsGreeks {
  double price = 0.0;
  double delta = 0.0;
  double vega  = 0.0;
  double rho   = 0.0;
  double theta = 0.0;  // -dV/dT
  double dual_delta = 0.0;  // dV/dK
};

[[nodiscard]] inline AadBsGreeks bs_aad_greeks(double S0, double K0, double T0, double sigma0,
                                               double r0, double q0 = 0.0,
                                               bool is_call = true) noexcept {
  Tape tape(64);
  Var S(&tape, S0);
  Var K(&tape, K0);
  Var T(&tape, T0);
  Var sig(&tape, sigma0);
  Var r(&tape, r0);

  Var sqrt_T = sqrt(T);
  Var std_v  = sig * sqrt_T;
  Var df_r   = exp(-(r * T));
  Var df_q   = exp(T * (-q0));
  Var d1     = (log(S / K) + (r - q0 + 0.5 * sig * sig) * T) / std_v;
  Var d2     = d1 - std_v;

  Var price = is_call ? (S * df_q * norm_cdf(d1) - K * df_r * norm_cdf(d2))
                      : (K * df_r * norm_cdf(-d2) - S * df_q * norm_cdf(-d1));
  price.backward();

  return AadBsGreeks{price.val(), S.grad(), sig.grad(), r.grad(), -T.grad(), K.grad()};
}

}  // namespace qp::aad
