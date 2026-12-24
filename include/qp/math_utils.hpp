#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace qp {

inline constexpr double kInvSqrt2   = 0.70710678118654752440;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;

[[nodiscard]] inline double norm_pdf(double x) noexcept {
  return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

[[nodiscard]] inline double norm_cdf(double x) noexcept {
  return 0.5 * std::erfc(-x * kInvSqrt2);
}

// Acklam's rational approximation to the inverse standard normal CDF (max relative error < 1.15e-9).
[[nodiscard]] inline double norm_inv_cdf(double p) noexcept {
  constexpr double a1 = -3.969683028665376e+01;
  constexpr double a2 =  2.209460984245205e+02;
  constexpr double a3 = -2.759285104469687e+02;
  constexpr double a4 =  1.383577518672690e+02;
  constexpr double a5 = -3.066479806614716e+01;
  constexpr double a6 =  2.506628277459239e+00;

  constexpr double b1 = -5.447609879822406e+01;
  constexpr double b2 =  1.615858368580409e+02;
  constexpr double b3 = -1.556989798598866e+02;
  constexpr double b4 =  6.680131188771972e+01;
  constexpr double b5 = -1.328068155288572e+01;

  constexpr double c1 = -7.784894002430293e-03;
  constexpr double c2 = -3.223964580411365e-01;
  constexpr double c3 = -2.400758277161838e+00;
  constexpr double c4 = -2.549732539343734e+00;
  constexpr double c5 =  4.374664141464968e+00;
  constexpr double c6 =  2.938163982698783e+00;

  constexpr double d1 =  7.784695709041462e-03;
  constexpr double d2 =  3.224671290700398e-01;
  constexpr double d3 =  2.445134137142996e+00;
  constexpr double d4 =  3.754408661907416e+00;

  constexpr double p_low  = 0.02425;
  constexpr double p_high = 1.0 - p_low;

  p = std::clamp(p, 1e-15, 1.0 - 1e-15);
  if (p < p_low) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
           ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
  }
  if (p <= p_high) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
         ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

// Analytical Black-Scholes European price & closed-form Greeks.
struct BsResult {
  double price = 0.0;
  double delta = 0.0;
  double gamma = 0.0;
  double vega  = 0.0;
  double theta = 0.0;
  double rho   = 0.0;
};

[[nodiscard]] inline BsResult bs_analytical(double S, double K, double T, double sigma,
                                            double r = 0.0, double q = 0.0,
                                            bool is_call = true) noexcept {
  BsResult res{};
  const double sqrt_T = std::sqrt(T);
  const double std_v  = sigma * sqrt_T;
  const double df_r   = std::exp(-r * T);
  const double df_q   = std::exp(-q * T);
  const double d1     = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / std_v;
  const double d2     = d1 - std_v;
  const double pdf_d1 = norm_pdf(d1);

  if (is_call) {
    const double nd1 = norm_cdf(d1);
    const double nd2 = norm_cdf(d2);
    res.price = S * df_q * nd1 - K * df_r * nd2;
    res.delta = df_q * nd1;
    res.theta = -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * df_r * nd2 + q * S * df_q * nd1;
    res.rho   = K * T * df_r * nd2;
  } else {
    const double nmd1 = norm_cdf(-d1);
    const double nmd2 = norm_cdf(-d2);
    res.price = K * df_r * nmd2 - S * df_q * nmd1;
    res.delta = -df_q * nmd1;
    res.theta = -(S * df_q * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * df_r * nmd2 - q * S * df_q * nmd1;
    res.rho   = -K * T * df_r * nmd2;
  }
  res.gamma = df_q * pdf_d1 / (S * std_v);
  res.vega  = S * df_q * pdf_d1 * sqrt_T;
  return res;
}

// Analytical European Digital (Cash-or-Nothing) Call price.
[[nodiscard]] inline double bs_digital_call(double S, double K, double T, double sigma,
                                            double r = 0.0, double q = 0.0) noexcept {
  const double std_v = sigma * std::sqrt(T);
  const double d2 = (std::log(S / K) + (r - q - 0.5 * sigma * sigma) * T) / std_v;
  return std::exp(-r * T) * norm_cdf(d2);
}

// Analytical Up-and-Out Barrier Call (Reiner & Rubinstein, 1991; valid for H > K and S < H).
[[nodiscard]] inline double bs_up_and_out_call(double S, double K, double H, double T,
                                               double sigma, double r = 0.0,
                                               double q = 0.0) noexcept {
  if (S >= H || K >= H) return 0.0;
  const double v2 = sigma * sigma;
  const double sqrt_T = std::sqrt(T);
  const double std_v = sigma * sqrt_T;
  const double df_r = std::exp(-r * T);
  const double df_q = std::exp(-q * T);
  const double lambda = (r - q + 0.5 * v2) / v2;

  auto d_plus = [&](double x) { return (std::log(x) + (r - q + 0.5 * v2) * T) / std_v; };

  const double d1_K = d_plus(S / K);
  const double d2_K = d1_K - std_v;
  const double d1_H = d_plus(S / H);
  const double d2_H = d1_H - std_v;

  const double hs = H / S;
  const double pow_2l = std::pow(hs, 2.0 * lambda);
  const double pow_2l_2 = std::pow(hs, 2.0 * lambda - 2.0);

  const double d1_H2K = d_plus((H * H) / (S * K));
  const double d2_H2K = d1_H2K - std_v;
  const double d1_HS = d_plus(H / S);
  const double d2_HS = d1_HS - std_v;

  const double term1 = S * df_q * (norm_cdf(d1_K) - norm_cdf(d1_H)) -
                       K * df_r * (norm_cdf(d2_K) - norm_cdf(d2_H));
  const double term2 = S * df_q * pow_2l * (norm_cdf(d1_H2K) - norm_cdf(d1_HS)) -
                       K * df_r * pow_2l_2 * (norm_cdf(d2_H2K) - norm_cdf(d2_HS));
  return std::max(0.0, term1 - term2);
}

}  // namespace qp
