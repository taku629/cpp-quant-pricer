#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qp {

// Gray-code Sobol low-discrepancy Quasi-Monte Carlo generator (up to 16 dimensions).
// Uses Joe & Kuo (2008) primitive polynomials and initial direction numbers.
class SobolGenerator {
 public:
  static constexpr std::size_t kMaxDim = 16;
  static constexpr std::size_t kBits   = 32;
  static constexpr double      kScale  = 1.0 / 4294967296.0;  // 2^-32

  explicit SobolGenerator(std::size_t dim) : dim_(dim) {
    if (dim == 0 || dim > kMaxDim) {
      throw std::invalid_argument("SobolGenerator supports 1..16 dimensions");
    }
    init_direction_numbers();
    reset();
  }

  void reset() noexcept {
    index_ = 0;
    state_.fill(0U);
  }

  // Advances to next point (skips index 0 origin) and writes dim values in (0, 1) to out.
  void next(double* out) noexcept {
    const std::uint32_t c = static_cast<std::uint32_t>(std::countr_zero(~index_));
    ++index_;
    for (std::size_t d = 0; d < dim_; ++d) {
      state_[d] ^= dir_[d][c];
      // Clamp away from exact 0/1 for safe inverse normal CDF
      out[d] = (static_cast<double>(state_[d]) + 0.5) * kScale;
    }
  }

  [[nodiscard]] std::size_t dim() const noexcept { return dim_; }

 private:
  struct DimSpec {
    std::uint32_t s;     // Degree of primitive polynomial
    std::uint32_t a;     // Interior coefficients bitmask
    std::uint32_t m[6];  // Initial odd direction numbers m_1 .. m_s
  };

  void init_direction_numbers() noexcept {
    // Dimension 0: van der Corput base 2
    for (std::size_t i = 0; i < kBits; ++i) {
      dir_[0][i] = 1U << (31U - i);
    }

    // Joe & Kuo primitive polynomials & direction numbers for dimensions 1..15
    static constexpr DimSpec kSpecs[15] = {
        {1, 0,  {1}},
        {2, 1,  {1, 3}},
        {3, 1,  {1, 3, 1}},
        {3, 2,  {1, 1, 1}},
        {4, 1,  {1, 1, 3, 3}},
        {4, 4,  {1, 3, 5, 13}},
        {5, 2,  {1, 1, 5, 5, 17}},
        {5, 4,  {1, 1, 5, 5, 5}},
        {5, 7,  {1, 1, 7, 11, 19}},
        {5, 11, {1, 1, 5, 1, 1}},
        {5, 13, {1, 1, 1, 3, 11}},
        {5, 14, {1, 3, 5, 5, 31}},
        {6, 1,  {1, 3, 3, 9, 7, 49}},
        {6, 13, {1, 1, 1, 15, 21, 21}},
        {6, 16, {1, 3, 1, 13, 27, 49}},
    };

    for (std::size_t d = 1; d < dim_; ++d) {
      const DimSpec& sp = kSpecs[d - 1];
      std::array<std::uint32_t, kBits> m{};
      for (std::size_t i = 0; i < sp.s; ++i) {
        m[i] = sp.m[i];
      }
      for (std::size_t i = sp.s; i < kBits; ++i) {
        std::uint32_t val = m[i - sp.s] ^ (m[i - sp.s] << sp.s);
        for (std::size_t k = 1; k < sp.s; ++k) {
          if (((sp.a >> (sp.s - 1U - k)) & 1U) != 0U) {
            val ^= (m[i - k] << k);
          }
        }
        m[i] = val;
      }
      for (std::size_t i = 0; i < kBits; ++i) {
        dir_[d][i] = m[i] << (31U - i);
      }
    }
  }

  std::size_t dim_   = 1;
  std::uint32_t index_ = 0;
  std::array<std::uint32_t, kMaxDim> state_{};
  std::array<std::array<std::uint32_t, kBits>, kMaxDim> dir_{};
};

}  // namespace qp
