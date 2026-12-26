# cpp-quant-pricer

[![CI](https://github.com/taku629/cpp-quant-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/taku629/cpp-quant-pricer/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![AVX2+FMA](https://img.shields.io/badge/SIMD-AVX2%2BFMA-00599C)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A high-performance **C++20 Quantitative Pricing & Risk Engine** implementing **Reverse-Mode Adjoint Algorithmic Differentiation (AAD)**, **AVX2+FMA SIMD + OpenMP batch pricing**, **Sobol Quasi-Monte Carlo with Kemna-Vorst Control Variates**, and a **Crank-Nicolson + Rannacher / PSOR Finite-Difference PDE solver** — verified under ASan/UBSan and benchmarked directly against Python/NumPy.

## Highlights

- **167.6 M options/sec batch Black-Scholes (`simd_bs.hpp`)**: Structure-of-Arrays (SoA) 4-wide double AVX2+FMA intrinsics (`exp_avx2`, `log_avx2`, `norm_cdf_avx2`) + OpenMP 4-core scaling prices **1,000,000 options in 5.97 ms** (**19.2× faster than NumPy/SciPy**, **13.3× faster than scalar C++20**) with max error `< 2e-5`.
- **Reverse-Mode AAD (`aad.hpp`, `monte_carlo.hpp`)**: flat arena-backed tape computes analytical Black-Scholes 5-Greeks to `< 1e-12` in 1 sweep and scales to **101 sensitivities (50-asset correlated Basket MC)** in **50.4 ms vs 1,224.8 ms** for CRN Bump-and-Revalue (**24.3× speedup**).
- **Sobol QMC + Control Variates (`sobol.hpp`, `monte_carlo.hpp`)**: 16-dimensional Gray-code Sobol sequence (Joe & Kuo direction numbers) + Acklam inverse normal (`< 2e-9`) + exact Kemna-Vorst geometric-Asian control variate cuts standard error by **~20× (~400× variance reduction)** and achieves `0.0006` absolute error on a 12-step Arithmetic Asian Call.
- **Crank-Nicolson + Rannacher & PSOR PDE Solver (`pde_solver.hpp`)**: O($M$) Thomas tridiagonal solver with cell-averaged payoff smoothing and 4 half-step implicit Euler Rannacher startup prices European, Digital (`|err| = 4e-6`), Up-and-Out Barrier (`|err| = 2.3e-4` vs Reiner-Rubinstein in **2.04 ms**), and American Put (PSOR free boundary).

---

## Benchmark Results

Measured on Linux x86_64 (`Intel Xeon @ 2.30 GHz`, 4 cores, AVX2 + FMA), compiled with `g++ 13.3.0 -std=c++20 -O3 -march=native -fopenmp`.

### 1. Batch Black-Scholes Pricing (1,000,000 Options)

| Implementation | Runtime (ms) | Throughput (M opts/s) | Speedup vs NumPy | Speedup vs Scalar C++ |
|---|---:|---:|---:|---:|
| Python / NumPy + SciPy (`ndtr`) | 114.71 | 8.72 | 1.00× | 0.69× |
| C++20 Scalar (`std::erfc`) | 79.26 | 12.62 | 1.45× | 1.00× |
| **C++20 AVX2 + FMA (1 core)** | **16.25** | **61.52** | **7.06×** | **4.88×** |
| **C++20 AVX2 + FMA + OpenMP (4 cores)** | **5.97** | **167.57** | **19.22×** | **13.28×** |

![SIMD vs NumPy Throughput](docs/benchmarks/simd_vs_numpy.svg)

---

### 2. Reverse-Mode AAD vs CRN Bump-and-Revalue Scaling (Correlated Basket MC, 20,000 Antithetic Paths)

Computing price + all $2N + 1$ sensitivities ($\Delta_1 \dots \Delta_N$, $\mathcal{V}_1 \dots \mathcal{V}_N$, $\rho$) across $N$ correlated assets:

| Assets ($N$) | Total Greeks ($2N+1$) | Reverse-Mode AAD (ms) | CRN Bump-and-Revalue (ms) | AAD Speedup |
|---:|---:|---:|---:|---:|
| 1 | 3 | 2.87 | 2.22 | 0.77×* |
| 5 | 11 | 6.40 | 14.89 | **2.33×** |
| 10 | 21 | 8.59 | 58.10 | **6.76×** |
| 25 | 51 | 17.44 | 313.21 | **17.96×** |
| **50** | **101** | **50.35** | **1,224.82** | **24.33×** |

*\*Honest note*: For $N = 1$ (only 3 Greeks), tape recording overhead makes AAD slightly slower (`0.77×`) than 4 scalar passes; AAD crosses over immediately at $N \ge 2$ and grows linearly in speedup as risk-factor dimension increases.

![AAD vs Bump-and-Revalue Scaling](docs/benchmarks/aad_scaling.svg)

---

### 3. Variance Reduction & Sobol QMC Convergence (12-Step Arithmetic Asian Call, ref = `6.72289`)

| Paths ($N$) | Plain PRNG SE | PRNG + Control Variate SE | SE Reduction | Sobol QMC + CV \|Error\| |
|---:|---:|---:|---:|---:|
| 1,024 | 0.32936 | 0.01650 | **20.0×** | 0.006576 |
| 4,096 | 0.16647 | 0.00823 | **20.2×** | 0.002843 |
| 16,384 | 0.08340 | 0.00431 | **19.4×** | 0.001763 |
| 65,536 | 0.04186 | 0.00215 | **19.5×** | **0.000602** |

---

### 4. Crank-Nicolson + Rannacher / PSOR Finite-Difference PDE Verification

| Contract | Grid ($N_x \times N_t$) | PDE Price | Exact / Reference | Abs Error | Runtime |
|---|---:|---:|---:|---:|---:|
| European Call | 500 × 250 | 11.7975 | 11.7981 | `5.7e-4` | ~1.5 ms |
| Digital Call (cell-avg + Rannacher) | 500 × 200 | 0.517723 | 0.517727 | **`4.0e-6`** | ~1.2 ms |
| Up-and-Out Barrier Call ($H=125$) | 500 × 300 | 3.79902 | 3.79925 | **`2.3e-4`** | **2.04 ms** |
| American Put (PSOR, $r=5\%$) | 400 × 250 | 7.9731 | ~7.978 (EU = 7.4589) | EEP = `+0.5142` | ~4 ms |

---

## Build, Test, and Reproduce

```bash
# Release build + unit tests (AAD, AVX2/OpenMP SIMD, Sobol QMC, Rannacher/PSOR PDE)
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
ctest --test-dir build-release --output-on-failure -V

# AddressSanitizer + UndefinedBehaviorSanitizer
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQP_ENABLE_SANITIZERS=ON
cmake --build build-asan --target test_aad test_mc_qmc_simd test_pde
ctest --test-dir build-asan --output-on-failure

# Run full benchmark suite & regenerate SVG charts
./build-release/qp_bench docs/benchmarks/results.json
python3 scripts/bench_and_plot.py docs/benchmarks/results.json
```

## Project Layout

```text
include/qp/
  math_utils.hpp   # Acklam norm_inv_cdf (<2e-9), analytical BS, digital, Reiner-Rubinstein barrier
  aad.hpp          # Flat arena-backed Reverse-Mode AAD tape & Var operator overloading
  sobol.hpp        # 16D Gray-code Sobol QMC generator (Joe & Kuo direction numbers)
  simd_bs.hpp      # 4-wide double AVX2+FMA exp/log/norm_cdf & OpenMP batch BS pricer
  monte_carlo.hpp  # OpenMP Basket AAD vs CRN Bump-and-Revalue + Sobol/Control-Variate Asian MC
  pde_solver.hpp   # Crank-Nicolson + Rannacher startup + Thomas solver + PSOR American Put
benchmarks/
  bench_main.cpp   # Full SIMD, AAD scaling, QMC convergence, and PDE benchmark harness
tests/
  test_aad.cpp
  test_mc_qmc_simd.cpp
  test_pde.cpp
scripts/
  bench_and_plot.py # NumPy/SciPy comparison + zero-dependency SVG chart generator
```

## License

MIT
