#!/usr/bin/env python3
"""Compare C++20 AVX2+OpenMP batch BS against Python/NumPy+SciPy and generate SVG charts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def bench_numpy_bs(n: int = 1_000_000) -> dict | None:
    try:
        import numpy as np
        from scipy.special import ndtr
    except ImportError:
        return None

    rng = np.random.default_rng(42)
    S = rng.uniform(70.0, 130.0, n)
    K = rng.uniform(70.0, 130.0, n)
    T = rng.uniform(0.1, 2.5, n)
    sig = rng.uniform(0.10, 0.60, n)
    r, q = 0.04, 0.01

    def run_once():
        sqrt_t = np.sqrt(T)
        std = sig * sqrt_t
        d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * T) / std
        d2 = d1 - std
        return S * np.exp(-q * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)

    _ = run_once()  # warmup
    t0 = time.perf_counter()
    for _ in range(3):
        _ = run_once()
    dt = (time.perf_counter() - t0) / 3.0
    return {"numpy_ms": dt * 1e3, "numpy_mops": n / dt / 1e6}


def plot_simd_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 390
    ml, mr, mt, mb = 78, 32, 70, 62
    pw, ph = width - ml - mr, height - mt - mb

    bs = data["batch_bs_1m"]
    bars = []
    if "numpy_mops" in bs:
        bars.append(("Python / NumPy", bs["numpy_mops"], "#94a3b8"))
    bars.extend(
        [
            ("C++20 Scalar", bs["scalar_mops"], "#64748b"),
            ("C++20 AVX2+FMA", bs["avx2_mops"], "#2563eb"),
            ("C++20 AVX2 + OpenMP", bs["avx2_omp_mops"], "#059669"),
        ]
    )

    max_v = max(v for _, v, _ in bars) * 1.18
    n = len(bars)
    gw = pw / n
    bw = min(90.0, gw * 0.55)
    base_v = bars[0][1]

    def sy(v: float) -> float:
        return mt + ph * (1.0 - v / max_v)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}.v{font-size:12px;font-weight:700}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">Black-Scholes Batch Pricing Throughput (1,000,000 Options, Higher is Better)</text>',
        f'<text x="{ml}" y="47" class="s">Structure-of-Arrays (SoA) AVX2+FMA 4-wide double intrinsics + OpenMP 4-core scaling vs NumPy/SciPy</text>',
    ]
    for i in range(6):
        yv = max_v * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">{yv:.0f}</text>')

    for idx, (lbl, val, col) in enumerate(bars):
        cx = ml + gw * (idx + 0.5)
        y = sy(val)
        lines.append(f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(mt + ph - y, 2.0):.1f}" fill="{col}" rx="4"/>')
        lines.append(f'<text x="{cx:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="v" fill="{col}">{val:.1f} M/s ({val/base_v:.1f}x)</text>')
        lines.append(f'<text x="{cx:.1f}" y="{mt + ph + 22}" text-anchor="middle" class="a">{lbl}</text>')

    lines.append(f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Throughput (Million Options / sec)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_aad_svg(data: dict, out_path: Path) -> None:
    width, height = 820, 400
    ml, mr, mt, mb = 78, 32, 70, 62
    pw, ph = width - ml - mr, height - mt - mb

    rows = data["aad_scaling"]
    xs = [r["greeks"] for r in rows]
    aad_ms = [r["aad_ms"] for r in rows]
    bump_ms = [r["bump_ms"] for r in rows]

    x_min, x_max = 0.0, max(xs) * 1.06
    y_max = max(max(bump_ms), max(aad_ms)) * 1.14

    def sx(x: float) -> float:
        return ml + pw * (x - x_min) / (x_max - x_min)

    def sy(y: float) -> float:
        return mt + ph * (1.0 - y / y_max)

    def poly(xs_v, ys_v, col):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs_v, ys_v))
        return f'<polyline fill="none" stroke="{col}" stroke-width="2.8" points="{pts}"/>'

    top_sp = rows[-1]["speedup"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;fill:#1f2937}.t{font-size:16px;font-weight:700}.s{font-size:12px;fill:#4b5563}.a{font-size:11px;fill:#4b5563}.v{font-size:11px;font-weight:700}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="8"/>',
        f'<text x="{ml}" y="28" class="t">Reverse-Mode AAD vs Bump-and-Revalue Scaling (Correlated Basket MC, 20k Paths)</text>',
        f'<text x="{ml}" y="47" class="s">Computing all 2N+1 Greeks simultaneously: O(1) AAD tape reaches {top_sp:.1f}x speedup at 101 Greeks (N=50 assets)</text>',
    ]
    for i in range(6):
        yv = y_max * i / 5.0
        y = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="a">{yv:.0f} ms</text>')

    lines.append(poly(xs, bump_ms, "#dc2626"))
    lines.append(poly(xs, aad_ms, "#2563eb"))
    for r in rows:
        x = sx(r["greeks"])
        yb, ya = sy(r["bump_ms"]), sy(r["aad_ms"])
        lines.append(f'<circle cx="{x:.1f}" cy="{yb:.1f}" r="4.5" fill="#dc2626"/>')
        lines.append(f'<circle cx="{x:.1f}" cy="{ya:.1f}" r="4.5" fill="#2563eb"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="a">{r["greeks"]}</text>')
        lines.append(f'<text x="{x:.1f}" y="{yb - 8:.1f}" text-anchor="middle" class="v" fill="#dc2626">{r["bump_ms"]:.0f}ms</text>')
        if r["assets"] >= 10:
            lines.append(f'<text x="{x:.1f}" y="{ya - 9:.1f}" text-anchor="middle" class="v" fill="#2563eb">{r["aad_ms"]:.0f}ms ({r["speedup"]:.1f}x)</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 14}" text-anchor="middle" class="a">Number of Sensitivities Computed (2N + 1 Greeks: N Deltas + N Vegas + Rho)</text>')
    lines.append(f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" text-anchor="middle" class="a">Runtime (ms, Lower is Better)</text>')

    lx = ml + 14
    lines.append(f'<line x1="{lx}" y1="88" x2="{lx + 20}" y2="88" stroke="#dc2626" stroke-width="2.8"/><text x="{lx + 26}" y="92" class="a">Bump-and-Revalue O(N)</text>')
    lines.append(f'<line x1="{lx}" y1="108" x2="{lx + 20}" y2="108" stroke="#2563eb" stroke-width="2.8"/><text x="{lx + 26}" y="112" class="a">Reverse-Mode AAD O(1)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    res_path = Path(sys.argv[1])
    data = json.loads(res_path.read_text(encoding="utf-8"))
    np_res = bench_numpy_bs(1_000_000)
    if np_res is not None:
        data["batch_bs_1m"].update(np_res)
        res_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"NumPy/SciPy 1M BS: {np_res['numpy_ms']:.2f} ms ({np_res['numpy_mops']:.2f} M opts/s)")
    plot_simd_svg(data, res_path.parent / "simd_vs_numpy.svg")
    plot_aad_svg(data, res_path.parent / "aad_scaling.svg")
    print("Generated SVG charts in", res_path.parent)


if __name__ == "__main__":
    main()
