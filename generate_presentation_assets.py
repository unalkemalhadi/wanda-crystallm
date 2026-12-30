"""
Generate presentation-ready, 300-DPI, Wanda-paper-style (Sun et al., ICLR 2024)
figures and copy-pasteable Markdown/LaTeX tables from all saved experiment JSONs.

Outputs in presentation_assets/:
  - fig1_wanda_scaling_bars.png          (Scale-induced N:M resilience: 25M vs 200M)
  - fig2_sparsity_curves_v1.png          (0%-70% PPL cliff + In-Dist vs OOD fragility)
  - fig3_mp20_pareto_literature.png      (2D MR@1 vs RMSE@1 Pareto frontier vs CDVAE/DiffCSP/FlowMM)
  - fig4_double_regime_regularization.png (Data-Rich v1 vs Overparameterized MP-20 regularization)
  - fig5_calibration_and_mechanistic.png (Wanda Fig. 5 calibration stability + token-category loss)
  - SLIDE_TABLES_AND_FIGURES.md          (All Wanda-paper-style tables in Markdown & LaTeX)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model_utils import WANDA_ROOT

# Global publication/slide typography & styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.1,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

BLUE = "#1D4ED8"
RED = "#DC2626"
GREEN = "#059669"
AMBER = "#D97706"
PURPLE = "#7C3AED"
SLATE = "#475569"


def _by_tag(data: dict) -> Dict[str, dict]:
    return {r["tag"]: r for r in data["results"]}


def _unstruct_sorted(data: dict) -> List[dict]:
    u = [r for r in data["results"] if r["sparsity_type"] in ("dense", "unstructured")]
    return sorted(u, key=lambda r: float(r["target_sparsity"]))


def _err(vals: List[float], cis: List[List[float]]):
    return [[max(0.0, v - c[0]) for v, c in zip(vals, cis)],
            [max(0.0, c[1] - v) for v, c in zip(vals, cis)]]


# ---------------------------------------------------------------------------
# Figure 1: Wanda-Style Grouped Bar Chart — Scale-Induced Resilience (25M vs 200M)
# ---------------------------------------------------------------------------

def make_fig1(v1_s: dict, v1_l: dict, mp_s: dict, mp_l: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)
    tags = ["dense_0", "unstruct_40", "unstruct_50", "nm_4_8", "nm_2_4"]
    xlabels = ["Dense\n(%0)", "Unstruct\n%40", "Unstruct\n%50", "Struct 4:8\n(%50)", "Struct 2:4\n(%50)"]
    x = np.arange(len(tags))
    w = 0.36

    # Left: v1 Held-out Test Valid % (N=300)
    s1, l1 = _by_tag(v1_s), _by_tag(v1_l)
    sv1 = [s1[t]["test_csp"]["valid_rate"] for t in tags]
    lv1 = [l1[t]["test_csp"]["valid_rate"] for t in tags]
    se1 = _err(sv1, [s1[t]["test_csp"]["valid_ci95"] for t in tags])
    le1 = _err(lv1, [l1[t]["test_csp"]["valid_ci95"] for t in tags])

    b1 = ax1.bar(x - w / 2, sv1, w, yerr=se1, capsize=3.5, color=BLUE, alpha=0.90,
                 edgecolor="white", linewidth=0.8, label="CrystaLLM-Small (~25M)")
    b2 = ax1.bar(x + w / 2, lv1, w, yerr=le1, capsize=3.5, color=RED, alpha=0.90,
                 edgecolor="white", linewidth=0.8, label="CrystaLLM-Large (~200M)")
    for bars, errs in ((b1, se1[1]), (b2, le1[1])):
        for bar, ehi in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + ehi + 1.4, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    ax1.annotate("+37.0 puan\nölçek avantajı", xy=(4 + w / 2, 85.7), xytext=(3.15, 104.5),
                 ha="center", fontsize=9.5, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("CrystaLLM Test Valid CIF (%)")
    ax1.set_ylim(0, 118)
    ax1.set_title("A. CrystaLLM-v1 Geçerli CIF Oranı (N=300, %95 GA)")
    ax1.grid(axis="y", alpha=0.28, linestyle="--")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left")

    # Right: Official MP-20 CSP Match Rate @ 1 (N=500)
    s2, l2 = _by_tag(mp_s), _by_tag(mp_l)
    sv2 = [s2[t]["mp20_csp"]["csp_match_rate_official_at_1"] for t in tags]
    lv2 = [l2[t]["mp20_csp"]["csp_match_rate_official_at_1"] for t in tags]
    se2 = _err(sv2, [s2[t]["mp20_csp"]["csp_match_official_at_1_ci95"] for t in tags])
    le2 = _err(lv2, [l2[t]["mp20_csp"]["csp_match_official_at_1_ci95"] for t in tags])

    ax2.axhline(51.49, color=AMBER, ls="--", lw=1.7, zorder=1, label="DiffCSP (Dense: 51.5%)")
    ax2.axhline(33.90, color=SLATE, ls=":", lw=1.7, zorder=1, label="CDVAE (Dense: 33.9%)")
    b3 = ax2.bar(x - w / 2, sv2, w, yerr=se2, capsize=3.5, color=BLUE, alpha=0.90,
                 edgecolor="white", linewidth=0.8, zorder=3, label="MP20-Small (~25M)")
    b4 = ax2.bar(x + w / 2, lv2, w, yerr=le2, capsize=3.5, color=RED, alpha=0.90,
                 edgecolor="white", linewidth=0.8, zorder=3, label="MP20-Large (~200M)")
    for bars, errs in ((b3, se2[1]), (b4, le2[1])):
        for bar, ehi in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + ehi + 1.0, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    ax2.annotate("+17.4 puan\n(2:4 Tensor Core)", xy=(4 + w / 2, 49.2), xytext=(3.1, 68.5),
                 ha="center", fontsize=9.5, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Resmi MP-20 CSP Match Rate @ 1 (%)")
    ax2.set_ylim(0, 77)
    ax2.set_title("B. Resmi MP-20 CSP Match@1 (N=500, %95 GA)")
    ax2.grid(axis="y", alpha=0.28, linestyle="--")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, ncol=2, fontsize=8.8, loc="lower left")

    fig.suptitle("Ölçek Kaynaklı Budama Dayanıklılığı: CrystaLLM-Small (~25M) vs. Large (~200M)",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Wanda Paper Fig. 4 Style — Sparsity Sweep (0%-70%) + OOD Fragility
# ---------------------------------------------------------------------------

def make_fig2(pilot_s: dict, pilot_l: dict, v1_s: dict, v1_l: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Left: Full 0%-70% Test PPL (from pilot 10-point sweep, log scale)
    for label, data, col in (("Small (~25M)", pilot_s, BLUE), ("Large (~200M)", pilot_l, RED)):
        u = _unstruct_sorted(data)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["ppl"]["ppl"] for r in u]
        ax1.plot(xs, ys, "-o", color=col, lw=2.4, ms=6.5, label=f"{label} (Unstruct)")
        m = _by_tag(data)
        ax1.scatter([50], [m["nm_4_8"]["ppl"]["ppl"]], color=col, marker="s", s=95, edgecolor="black", zorder=6,
                    label=f"{label} 4:8")
        ax1.scatter([50], [m["nm_2_4"]["ppl"]["ppl"]], color=col, marker="^", s=105, edgecolor="black", zorder=6,
                    label=f"{label} 2:4")

    ax1.axvspan(60, 70, color="#FEE2E2", alpha=0.55, zorder=0, label="Faz Geçişi / Çöküş (%60–%70)")
    ax1.set_yscale("log")
    ax1.set_xticks(range(0, 75, 10))
    ax1.set_xlabel("Lineer Seyreklik (%)")
    ax1.set_ylabel("Held-Out Test Perplexity (log eksen, ↓)")
    ax1.set_title("A. %0–%70 Seyreklik Taraması: Perplexity Kırılma Eşiği")
    ax1.grid(True, alpha=0.28, linestyle="--")
    ax1.legend(ncol=2, fontsize=8.4, frameon=True, facecolor="white", loc="upper left")

    # Right: Large-Scale In-Distribution Test Valid (N=300) vs OOD Challenge Match@5 (N=70x5)
    for label, data, col in (("Small (~25M)", v1_s, BLUE), ("Large (~200M)", v1_l, RED)):
        u = _unstruct_sorted(data)
        xs = [100 * r["target_sparsity"] for r in u]
        # Test Valid (solid)
        y_t = [r["test_csp"]["valid_rate"] for r in u]
        ci_t = [r["test_csp"]["valid_ci95"] for r in u]
        ax2.plot(xs, y_t, "-o", color=col, lw=2.4, ms=6.5, label=f"{label} Test Valid (N=300)")
        ax2.fill_between(xs, [c[0] for c in ci_t], [c[1] for c in ci_t], color=col, alpha=0.10)
        # OOD Match@5 (dashed)
        y_o = [r["challenge_csp"]["csp_match_rate_at_k"] for r in u]
        ci_o = [r["challenge_csp"]["csp_match_at_k_ci95"] for r in u]
        ax2.plot(xs, y_o, "--s", color=col, lw=2.1, ms=6, label=f"{label} OOD Match@5 (N=70×5)")
        ax2.fill_between(xs, [c[0] for c in ci_o], [c[1] for c in ci_o], color=col, alpha=0.07)

    ax2.axvline(40, color=GREEN, ls=":", lw=1.6)
    ax2.text(39.0, 12, "Large %40:\nTest p=1.00\nOOD p=0.25", ha="right", fontsize=8.8, fontweight="bold", color=GREEN,
             bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=GREEN, alpha=0.9))
    ax2.axvline(50, color=AMBER, ls=":", lw=1.6)
    ax2.annotate("%50: Test korunur\nOOD düşer (p≤0.006)", xy=(50, 34.3), xytext=(28, 69),
                 fontsize=8.6, fontweight="bold", color="#B45309",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=AMBER, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3))
    ax2.set_xticks([0, 20, 30, 40, 50, 60])
    ax2.set_xlabel("Unstructured Seyreklik (%)")
    ax2.set_ylabel("Başarı Oranı (%, %95 Wilson GA bandı ↑)")
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Dağılım İçi Geçerlilik vs. OOD Genelleme Kırılganlığı")
    ax2.grid(True, alpha=0.28, linestyle="--")
    ax2.legend(fontsize=8.3, frameon=True, facecolor="white", loc="lower left")

    fig.suptitle("Seyreklik Duyarlılık Eğrileri: Kırılma Eşiği ve OOD Genelleme Analizi",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: MP-20 2D Pareto Frontier (MR@1 vs RMSE@1) & Literature Comparison
# ---------------------------------------------------------------------------

def make_fig3(mp_s: dict, mp_l: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=300)

    # Left: 2D Pareto Plot — X = RMSE@1 (lower is better), Y = MR@1 (higher is better)
    # Invert X-axis so UPPER-RIGHT = BEST (or keep X standard so UPPER-LEFT = BEST — standard is very clear with arrow!)
    lit_pts = [
        ("CDVAE\n(ICLR'22)", 0.1045, 33.90, SLATE, "P", 130, (-12, 8)),
        ("DiffCSP\n(NeurIPS'23)", 0.0631, 51.49, AMBER, "D", 120, (7, -14)),
        ("FlowMM\n(ICML'24)", 0.0566, 61.39, GREEN, "*", 230, (8, -5)),
    ]
    for lbl, rx, my, col, mk, sz, off in lit_pts:
        ax1.scatter([rx], [my], color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.9, zorder=6)
        ax1.annotate(lbl, (rx, my), xytext=off, textcoords="offset points",
                     fontsize=9.2, fontweight="bold", color=col)

    ml = _by_tag(mp_l)
    ms = _by_tag(mp_s)

    # Plot Large Wanda trajectory
    l_pts = [
        ("dense_0", "Large Dense", "o", (-64, -4)),
        ("unstruct_20", "Large W-%20", "o", (-24, 10)),
        ("unstruct_40", "Large W-%40", "o", (8, 5)),
        ("unstruct_50", "Large W-%50", "o", (-34, -18)),
        ("nm_4_8", "Large 4:8", "s", (-10, 10)),
        ("nm_2_4", "Large 2:4", "^", (-10, -17)),
    ]
    l_xs = [ml[t]["mp20_csp"]["csp_mean_rmsd_official_at_1"] for t, _, _, _ in l_pts[:4]]
    l_ys = [ml[t]["mp20_csp"]["csp_match_rate_official_at_1"] for t, _, _, _ in l_pts[:4]]
    ax1.plot(l_xs, l_ys, "-", color=RED, lw=2.0, alpha=0.65, zorder=4)
    for t, lbl, mk, off in l_pts:
        rx = ml[t]["mp20_csp"]["csp_mean_rmsd_official_at_1"]
        my = ml[t]["mp20_csp"]["csp_match_rate_official_at_1"]
        ax1.scatter([rx], [my], color=RED, marker=mk, s=110 if mk != "o" else 90, edgecolor="black", lw=0.9, zorder=7)
        ax1.annotate(lbl, (rx, my), xytext=off, textcoords="offset points", fontsize=8.5, fontweight="bold", color=RED)

    # Plot Small key points
    s_pts = [
        ("dense_0", "Small Dense", "o", (-60, -2)),
        ("unstruct_40", "Small W-%40", "o", (-36, -18)),
        ("nm_4_8", "Small 4:8", "s", (8, -5)),
        ("nm_2_4", "Small 2:4", "^", (8, -5)),
    ]
    for t, lbl, mk, off in s_pts:
        rx = ms[t]["mp20_csp"]["csp_mean_rmsd_official_at_1"]
        my = ms[t]["mp20_csp"]["csp_match_rate_official_at_1"]
        ax1.scatter([rx], [my], color=BLUE, marker=mk, s=95 if mk != "o" else 80, edgecolor="black", lw=0.9, zorder=7)
        ax1.annotate(lbl, (rx, my), xytext=off, textcoords="offset points", fontsize=8.4, fontweight="bold", color=BLUE)

    ax1.annotate("← Daha iyi\n(Yüksek MR, Düşük RMSE)", xy=(0.024, 63.2), fontsize=8.8, fontweight="bold",
                 color="#0F172A", bbox=dict(boxstyle="round,pad=0.3", fc="#F1F5F9", ec="#94A3B8"))
    ax1.set_xlim(0.020, 0.115)
    ax1.set_ylim(28, 67)
    ax1.set_xlabel("Geometrik Hata — MP-20 RMSE@1 (Å, ↓ daha iyi)")
    ax1.set_ylabel("Resmi MP-20 Match Rate @ 1 (%, ↑ daha iyi)")
    ax1.set_title("A. MP-20 Pareto Sınırı: Alternatif Kristal Modelleri vs. Wanda")
    ax1.grid(True, alpha=0.28, linestyle="--")

    # Right: MP-20 MR@1 and MR@3 curves across sparsity (0%-60% + 4:8, 2:4)
    ax2.axhline(61.39, color=GREEN, ls="--", lw=1.6, label="FlowMM (MR@1: 61.4%)")
    ax2.axhline(51.49, color=AMBER, ls="--", lw=1.6, label="DiffCSP (MR@1: 51.5%)")
    ax2.axhline(33.90, color=SLATE, ls=":", lw=1.6, label="CDVAE (MR@1: 33.9%)")

    for name, data, col in (("MP20-Small (~25M)", mp_s, BLUE), ("MP20-Large (~200M)", mp_l, RED)):
        u = _unstruct_sorted(data)
        xs = [100 * r["target_sparsity"] for r in u]
        y1 = [r["mp20_csp"]["csp_match_rate_official_at_1"] for r in u]
        ci1 = [r["mp20_csp"]["csp_match_official_at_1_ci95"] for r in u]
        yk = [r["mp20_csp"]["csp_match_rate_official_at_k"] for r in u]
        ax2.errorbar(xs, y1, yerr=_err(y1, ci1), fmt="-o", color=col, lw=2.3, ms=6, capsize=3, label=f"{name} MR@1")
        ax2.plot(xs, yk, ":o", color=col, lw=1.7, ms=4.5, alpha=0.75, label=f"{name} MR@3")
        m = _by_tag(data)
        ax2.scatter([50], [m["nm_4_8"]["mp20_csp"]["csp_match_rate_official_at_1"]],
                    color=col, marker="s", s=95, edgecolor="black", zorder=6)
        ax2.scatter([50], [m["nm_2_4"]["mp20_csp"]["csp_match_rate_official_at_1"]],
                    color=col, marker="^", s=105, edgecolor="black", zorder=6)

    ax2.set_xticks([0, 20, 30, 40, 50, 60])
    ax2.set_xlabel("Lineer Seyreklik (%)  [Kare = 4:8, Üçgen = 2:4]")
    ax2.set_ylabel("Resmi MP-20 CSP Match Rate (%)")
    ax2.set_ylim(14, 70)
    ax2.set_title("B. Resmi MP-20 MR@1 (%95 GA) & MR@3 Eğrileri (N=500×3)")
    ax2.grid(True, alpha=0.28, linestyle="--")
    ax2.legend(ncol=2, fontsize=8.0, frameon=True, facecolor="white", loc="lower left")

    fig.suptitle("Resmi Sıfır Sızıntılı MP-20 Benchmarkı: Literatür Kıyaslaması (24.000 Üretilen Kristal)",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Double-Regime Regularization Discovery (Data-Rich vs Overparameterized)
# ---------------------------------------------------------------------------

def make_fig4(v1_l: dict, mp_s: dict, mp_l: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Left: Normalized PPL (PPL / Dense PPL) across 0% - 60%
    ax1.axhline(1.0, color="#0F172A", ls="--", lw=1.4, label="Dense Referans (= 1.000)")
    ax1.axhspan(0.994, 1.000, color="#10B981", alpha=0.16, label="Regularization Bölgesi (PPL < Dense)")

    for lbl, data, col, mk in (
        ("v1-Large (2.05M eğitim — Veri Zengini)", v1_l, PURPLE, "s"),
        ("MP20-Small (27K eğitim / 25M)", mp_s, BLUE, "o"),
        ("MP20-Large (27K eğitim / 200M — Aşırı Parametreli)", mp_l, RED, "D"),
    ):
        u = _unstruct_sorted(data)
        d0 = u[0]["ppl"]["ppl"]
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["ppl"]["ppl"] / d0 for r in u]
        ax1.plot(xs, ys, f"-{mk}", color=col, lw=2.4, ms=6.8, label=lbl)

    ax1.annotate("En düşük PPL @ %40:\n1.846 vs 1.851 (-0.28%)\nDigit: 3.184 vs 3.203",
                 xy=(40, 1.8463 / 1.8514), xytext=(22, 1.028),
                 fontsize=9.0, fontweight="bold", color=RED,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=RED, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.5))
    ax1.set_xticks([0, 20, 30, 40, 50, 60])
    ax1.set_xlabel("Unstructured Seyreklik (%)")
    ax1.set_ylabel("Normalize Test PPL (PPL / Dense PPL, N=1,000)")
    ax1.set_ylim(0.994, 1.076)
    ax1.set_title("A. Çift-Rejim Keşfi: Veri-Zengini vs. Aşırı-Parametreli Rejim")
    ax1.grid(True, alpha=0.28, linestyle="--")
    ax1.legend(fontsize=8.3, frameon=True, facecolor="white", loc="upper left")

    # Right: MP20-Large Delta vs Dense (pp) across 5 crystal metrics at 20%, 30%, 40%, 50%, 4:8, 2:4
    ml = _by_tag(mp_l)
    d0 = ml["dense_0"]["mp20_csp"]
    cfg_tags = ["unstruct_20", "unstruct_30", "unstruct_40", "unstruct_50", "nm_4_8", "nm_2_4"]
    cfg_lbls = ["%20", "%30", "%40", "%50", "4:8", "2:4"]
    metrics = [
        ("struct_valid_cdvae_rate", "Struct Valid", BLUE),
        ("comp_valid_smact_rate", "SMACT", PURPLE),
        ("valid_rate", "CrystaLLM Valid", GREEN),
        ("csp_match_rate_official_at_1", "MP-20 MR@1", RED),
        ("csp_match_rate_official_at_k", "MP-20 MR@3", AMBER),
    ]
    x = np.arange(len(cfg_tags))
    w = 0.155
    ax2.axhline(0.0, color="#0F172A", lw=1.2)
    ax2.axvspan(-0.5, 2.5, color="#ECFDF5", alpha=0.65, zorder=0)
    ax2.text(1.0, 2.2, "Regularization & Kayıpsız Bölge (%20–%40)", ha="center",
             fontsize=9.2, fontweight="bold", color="#047857")
    for mi, (field, mlbl, col) in enumerate(metrics):
        deltas = [ml[t]["mp20_csp"][field] - d0[field] for t in cfg_tags]
        offset = (mi - 2) * w
        ax2.bar(x + offset, deltas, w, color=col, alpha=0.88, label=mlbl, zorder=3)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cfg_lbls)
    ax2.set_xlabel("CrystaLLM-MP20-Large Wanda Yapılandırması")
    ax2.set_ylabel("Dense Modele Göre Fark (Δ yüzde puan)")
    ax2.set_ylim(-15.5, 3.2)
    ax2.set_title("B. MP20-Large Tüm Metriklerde Dense'e Göre Değişim (Δ pp)")
    ax2.grid(axis="y", alpha=0.28, linestyle="--")
    ax2.legend(ncol=3, fontsize=8.3, frameon=True, facecolor="white", loc="lower left")

    fig.suptitle("Budama Ne Zaman Dense Modeli Geçer? Aşırı-Parametrelenme ve Regularization Etkisi",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Wanda Paper Fig. 5 Calibration Robustness + Token-Category Breakdown
# ---------------------------------------------------------------------------

def make_fig5(ablation: dict, pilot_l: dict, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Left: Small Calibration Sample Size & Mode Robustness (Wanda Fig. 5 counterpart)
    s_runs = ablation["models"]["small"]["runs"]
    ns = [128, 256, 512]
    for sp, ls, lbl_sp in (("unstructured", "-", "Unstruct %50"), ("2:4", "--", "Structured 2:4")):
        for mode, col, mk, lbl_m in (("individual", BLUE, "o", "Mod 1: Individual"), ("packed", RED, "s", "Mod 2: Packed")):
            sub = [r for r in s_runs if r["sparsity_type"] == sp and r["mode"] == mode]
            sub.sort(key=lambda r: r["n_cifs"])
            xs = [r["n_cifs"] for r in sub]
            ys = [r["val_ppl_mean"] for r in sub]
            es = [r["val_ppl_std"] for r in sub]
            ax1.errorbar(xs, ys, yerr=es, fmt=f"{ls}{mk}", color=col, lw=2.2, ms=7, capsize=4,
                         label=f"{lbl_sp} — {lbl_m}")

    ax1.axhline(ablation["models"]["small"]["dense_val"]["ppl"], color="#0F172A", ls=":", lw=1.4,
                label=f"Dense Val PPL ({ablation['models']['small']['dense_val']['ppl']:.4f})")
    ax1.set_xticks(ns)
    ax1.set_xlabel("Tabakalı Kalibrasyon Örnek Sayısı (CIF)")
    ax1.set_ylabel("Doğrulama Perplexity (3-Seed Ort ± Std, ↓)")
    ax1.set_ylim(1.16, 1.35)
    ax1.set_title("A. Kalibrasyon Kararlılığı (Wanda Fig. 5 Karşılığı)")
    ax1.grid(True, alpha=0.28, linestyle="--")
    ax1.legend(fontsize=8.4, frameon=True, facecolor="white", loc="center right")

    # Right: Mechanistic Token-Category Cross-Entropy Loss on Large (0% - 70%)
    u = _unstruct_sorted(pilot_l)
    xs = [100 * r["target_sparsity"] for r in u]
    cats = [
        ("keyword_loss", "CIF Anahtar Kelimeleri (Sözdizimi)", GREEN, "-d"),
        ("loss", "Tüm Token'lar (Ortalama)", "#0F172A", "-o"),
        ("digit_loss", "Rakamlar (3B Koordinat & Hücre)", RED, "-s"),
        ("atom_loss", "Element Sembolleri (Stokiyometri)", BLUE, "-^"),
        ("sg_loss", "Uzay Grupları (Simetri)", AMBER, "-v"),
    ]
    for fld, lbl, col, fmt in cats:
        ax2.plot(xs, [r["ppl"][fld] for r in u], fmt, color=col, lw=2.3, ms=6, label=lbl)

    ax2.annotate("Keyword kaybı %60'a kadar 0.000!\nİlk bozulan: Rakamlar (koordinatlar)",
                 xy=(50, u[5]["ppl"]["digit_loss"]), xytext=(10, 1.75),
                 fontsize=8.8, fontweight="bold", color="#0F172A",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8"),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
    ax2.set_xticks(range(0, 75, 10))
    ax2.set_xlabel("Unstructured Seyreklik (%)")
    ax2.set_ylabel("Cross-Entropy Kaybı (↓ daha iyi)")
    ax2.set_title("B. Mekanistik Kırılma Sırası (CrystaLLM-Large Token Kategorileri)")
    ax2.grid(True, alpha=0.28, linestyle="--")
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    fig.suptitle("Kalibrasyon Dayanıklılığı ve Kristalografik Token Bozulma Mekaniği",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide-Ready Tables Document (Markdown + LaTeX, Wanda Paper Style)
# ---------------------------------------------------------------------------

def build_slide_tables_md(ablation: dict, pilot_s: dict, pilot_l: dict,
                          v1_s: dict, v1_l: dict, mp_s: dict, mp_l: dict) -> str:
    s1, l1 = _by_tag(v1_s), _by_tag(v1_l)
    ms, ml = _by_tag(mp_s), _by_tag(mp_l)
    ps, pl = _by_tag(pilot_s), _by_tag(pilot_l)

    lines: List[str] = []
    lines.append("# Sunum Paketi: Wanda Makalesi Formatında Tablolar ve 300-DPI Grafikler\n")
    lines.append(
        "> Tüm grafikler 16:9 slayt formatında, **300 DPI** çözünürlükte `presentation_assets/` klasöründe üretilmiştir. "
        "Aşağıdaki tablolar doğrudan PowerPoint / Google Slides / Keynote veya LaTeX (Beamer) sunumuna kopyalanabilir.\n"
    )

    # Table 1 — Wanda Paper Table 1 style (Main Perplexity & Sparsity Table)
    lines.append("## Tablo 1 — Ana Dil Modeli Perplexity Sonuçları (Wanda Makalesi Tablo 1 Formatı)\n")
    lines.append(
        "| Yöntem / Seyreklik | Gerçek Lineer Sparsity | `v1-Small` PPL (`N=1000`) ↓ | `v1-Large` PPL (`N=1000`) ↓ | `MP20-Small` PPL (`N=1000`) ↓ | `MP20-Large` PPL (`N=1000`) ↓ |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for tag, lbl in (
        ("dense_0", "**Dense** (`%0`)"),
        ("unstruct_20", "Wanda Unstruct `%20`"),
        ("unstruct_30", "Wanda Unstruct `%30`"),
        ("unstruct_40", "Wanda Unstruct `%40`"),
        ("unstruct_50", "**Wanda Unstruct `%50`**"),
        ("unstruct_60", "Wanda Unstruct `%60`"),
        ("nm_4_8", "**Wanda 4:8** (`%50`)"),
        ("nm_2_4", "**Wanda 2:4** (`%50`)"),
    ):
        sp = f"{100*l1[tag]['prune_meta']['actual_linear_sparsity']:.2f}%"
        p_ml = ml[tag]["ppl"]["ppl"]
        p_ml_str = f"**{p_ml:.4f}**" if p_ml < ml["dense_0"]["ppl"]["ppl"] else f"{p_ml:.4f}"
        p_ms = ms[tag]["ppl"]["ppl"]
        p_ms_str = f"**{p_ms:.4f}**" if p_ms < ms["dense_0"]["ppl"]["ppl"] else f"{p_ms:.4f}"
        lines.append(
            f"| {lbl} | {sp} | {s1[tag]['ppl']['ppl']:.4f} | {l1[tag]['ppl']['ppl']:.4f} | {p_ms_str} | {p_ml_str} |"
        )
    lines.append(
        f"| Wanda Unstruct `%70` *(pilot)* | 69.95% | {ps['unstruct_70']['ppl']['ppl']:.4f} *(çöküş)* | {pl['unstruct_70']['ppl']['ppl']:.4f} *(çöküş)* | — | — |\n"
    )

    # Table 2 — Wanda Paper Table 2 style (Downstream Task Performance: v1 + OOD)
    lines.append("## Tablo 2 — Geniş Ölçekli Kristalografik Geçerlilik & OOD Genelleme (Wanda Tablo 2 Formatı, 10.400 Kristal)\n")
    lines.append(
        "| Yapılandırma | `Small` Test Valid (`N=300`) ↑ | `Large` Test Valid (`N=300`) ↑ | `Small` OOD `M@5` (`N=70×5`) ↑ | `Large` OOD `M@5` (`N=70×5`) ↑ | `Large` McNemar `p` (Test / OOD) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for tag, lbl in (
        ("dense_0", "**Dense** (`%0`)"),
        ("unstruct_20", "Wanda `%20`"),
        ("unstruct_30", "Wanda `%30`"),
        ("unstruct_40", "Wanda `%40`"),
        ("unstruct_50", "**Wanda `%50`**"),
        ("unstruct_60", "Wanda `%60`"),
        ("nm_4_8", "**Wanda `4:8`**"),
        ("nm_2_4", "**Wanda `2:4`**"),
    ):
        pt = l1[tag].get("mcnemar_test", {}).get("valid_at_1", {}).get("p_value")
        po = l1[tag].get("mcnemar_challenge", {}).get("match_at_k", {}).get("p_value")
        p_txt = "—" if pt is None else f"{pt:.3f} / {po:.3f}"
        lines.append(
            f"| {lbl} | {s1[tag]['test_csp']['valid_rate']:.1f}% | **{l1[tag]['test_csp']['valid_rate']:.1f}%** | "
            f"{s1[tag]['challenge_csp']['csp_match_rate_at_k']:.1f}% | **{l1[tag]['challenge_csp']['csp_match_rate_at_k']:.1f}%** | {p_txt} |"
        )
    lines.append("")

    # Table 3 — Official MP-20 Literature Comparison Table
    lines.append("## Tablo 3 — Resmi MP-20 Benchmarkı: Alternatif Kristal Modelleri vs. Budanmış CrystaLLM (24.000 Kristal)\n")
    lines.append("| Model | Parametre / Seyreklik | MP-20 `MR@1` ↑ | MP-20 `RMSE@1` (Å) ↓ | `MR@3` ↑ | `Struct Valid` ↑ |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    lines.append("| **CDVAE** *(ICLR 2022)* | Dense (VAE + Diffusion) | 33.90% | 0.1045 | — | ~100%* |")
    lines.append("| **DiffCSP** *(NeurIPS 2023)* | Dense (Equivariant Diff.) | 51.49% | 0.0631 | — | ~100%* |")
    lines.append("| **FlowMM** *(ICML 2024)* | Dense (Flow Matching) | **61.39%** | 0.0566 | — | ~99.8%* |")
    lines.append("| **CrystaLLM-Large** *(Nat. Commun. 2024)* | ~200M Dense (`N=9,046`) | 58.70% | 0.0408 | — | — |")
    for tag, lbl, sp_lbl in (
        ("dense_0", "CrystaLLM-MP20-Large (Bu çalışma)", "~200M Dense (`N=500`)"),
        ("unstruct_20", "**CrystaLLM-Large + Wanda `%20`**", "~200M (%20 seyrek, one-shot)"),
        ("unstruct_40", "**CrystaLLM-Large + Wanda `%40`**", "~200M (%40 seyrek, one-shot)"),
        ("unstruct_50", "**CrystaLLM-Large + Wanda `%50`**", "~200M (%50 seyrek, one-shot)"),
        ("nm_4_8", "**CrystaLLM-Large + Wanda `4:8`**", "~200M (4:8 yapısal %50)"),
        ("nm_2_4", "**CrystaLLM-Large + Wanda `2:4`**", "~200M (2:4 Tensor Core %50)"),
    ):
        c = ml[tag]["mp20_csp"]
        lines.append(
            f"| {lbl} | {sp_lbl} | **{c['csp_match_rate_official_at_1']:.1f}%** | **{c['csp_mean_rmsd_official_at_1']:.4f}** | "
            f"{c['csp_match_rate_official_at_k']:.1f}% | {c['struct_valid_cdvae_rate']:.1f}% |"
        )
    c40s = ms["unstruct_40"]["mp20_csp"]
    lines.append(
        f"| CrystaLLM-Small + Wanda `%40` | ~25M (%40 seyrek, ~15M aktif) | {c40s['csp_match_rate_official_at_1']:.1f}% | {c40s['csp_mean_rmsd_official_at_1']:.4f} | {c40s['csp_match_rate_official_at_k']:.1f}% | {c40s['struct_valid_cdvae_rate']:.1f}% |\n"
    )

    # Table 4 — Calibration Robustness (Wanda Table 3 / Fig. 5)
    lines.append("## Tablo 4 — Kalibrasyon Örnek Sayısı ve Mod Kararlılığı (Wanda Makalesi §4.2 Formatı)\n")
    lines.append("| Model | Seyreklik | Mod | `n=128` Val PPL | `n=256` Val PPL (3-seed) | `n=512` Val PPL |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    sr = ablation["models"]["small"]["runs"]
    for sp, sp_lbl in (("unstructured", "Unstruct `%50`"), ("2:4", "Structured `2:4`")):
        for mode, m_lbl in (("individual", "Mod 1 (`individual`)"), ("packed", "Mod 2 (`packed`)")):
            g = {r["n_cifs"]: r for r in sr if r["sparsity_type"] == sp and r["mode"] == mode}
            lines.append(
                f"| Small (~25M) | {sp_lbl} | {m_lbl} | `{g[128]['val_ppl_mean']:.4f} ± {g[128]['val_ppl_std']:.4f}` | "
                f"`{g[256]['val_ppl_mean']:.4f} ± {g[256]['val_ppl_std']:.4f}` | `{g[512]['val_ppl_mean']:.4f} ± {g[512]['val_ppl_std']:.4f}` |"
            )
    lr = ablation["models"]["large"]["runs"]
    for sp, sp_lbl in (("unstructured", "Unstruct `%50`"), ("2:4", "Structured `2:4`")):
        for mode, m_lbl in (("individual", "Mod 1 (`individual`)"), ("packed", "Mod 2 (`packed`)")):
            r = next(x for x in lr if x["sparsity_type"] == sp and x["mode"] == mode)
            lines.append(
                f"| Large (~200M) | {sp_lbl} | {m_lbl} | — | `{r['val_ppl_mean']:.4f}` | — |"
            )
    lines.append("")

    # Suggested 5-Slide Deck Order
    lines.append("## Önerilen Slayt Akışı ve Grafik Eşleştirmesi\n")
    lines.append("1. **Slayt 1 — Ölçek Kaynaklı Dayanıklılık (`fig1_wanda_scaling_bars.png` + Tablo 2):** `25M → 200M` ölçeklemesinin `2:4` Tensor Core budamada `v1` Valid'de **+37.0 puan**, MP-20 `MR@1`'de **+17.4 puan** kazandırdığı ana bulgu.")
    lines.append("2. **Slayt 2 — Seyreklik Kırılma Eşiği ve OOD Kırılganlığı (`fig2_sparsity_curves_v1.png` + Tablo 1):** `%0–%40` kayıpsız plato, `%50`'de OOD'nin önce kırılması (`p≤0.006`), `%60–%70` faz geçişi.")
    lines.append("3. **Slayt 3 — Alternatif Modellerle MP-20 Pareto Kıyaslaması (`fig3_mp20_pareto_literature.png` + Tablo 3):** Ağırlıklarının yarısı atılmış `CrystaLLM-Large` (`%50` ve `4:8`) modelinin `CDVAE` ve `DiffCSP`'yi geçmesi ve `FlowMM`'den ~%25 daha düşük RMSE vermesi.")
    lines.append("4. **Slayt 4 — Çift-Rejim Regularization Keşfi (`fig4_double_regime_regularization.png`):** Budamanın veri-zengini rejimde kayıpsız, aşırı-parametreli rejimde ise (`MP20-Large`) Test PPL'yi ve tüm kristal metriklerini Dense'in ötesine taşıması.")
    lines.append("5. **Slayt 5 — Kalibrasyon Kararlılığı & Mekanistik Token Analizi (`fig5_calibration_and_mechanistic.png` + Tablo 4):** `128–512` CIF arası `std ≤ 0.0003` kararlılık ve bozulmanın sözdiziminden (`Keyword=0`) önce rakam koordinatlarında (`Digit`) başlaması.\n")

    # Ready-to-paste LaTeX Table for Thesis/Beamer
    lines.append("## Tez / Beamer İçin Hazır LaTeX Tablosu (Tablo 3 — MP-20 Kıyaslama)\n")
    lines.append("```latex")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Official zero-leakage MP-20 CSP benchmark ($N=500 \times 3$) comparing one-shot output-based Wanda pruning on CrystaLLM against dense generative baselines.}")
    lines.append(r"\begin{tabular}{llccc}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Sparsity} & \textbf{MR@1 (\%)} $\uparrow$ & \textbf{RMSE@1 (\AA)} $\downarrow$ & \textbf{MR@3 (\%)} $\uparrow$ \\")
    lines.append(r"\midrule")
    lines.append(r"CDVAE (ICLR'22) & Dense & 33.90 & 0.1045 & -- \\")
    lines.append(r"DiffCSP (NeurIPS'23) & Dense & 51.49 & 0.0631 & -- \\")
    lines.append(r"FlowMM (ICML'24) & Dense & \textbf{61.39} & 0.0566 & -- \\")
    lines.append(r"\midrule")
    for tag, lbl, sp_tex in (
        ("dense_0", "CrystaLLM-Large", "Dense (0\\%)"),
        ("unstruct_20", "CrystaLLM-Large + Wanda", "20\\% Unstruct"),
        ("unstruct_40", "CrystaLLM-Large + Wanda", "40\\% Unstruct"),
        ("unstruct_50", "CrystaLLM-Large + Wanda", "50\\% Unstruct"),
        ("nm_4_8", "CrystaLLM-Large + Wanda", "4:8 (50\\%)"),
        ("nm_2_4", "CrystaLLM-Large + Wanda", "2:4 (50\\%)"),
    ):
        c = ml[tag]["mp20_csp"]
        lines.append(
            f"{lbl} & {sp_tex} & {c['csp_match_rate_official_at_1']:.1f} & {c['csp_mean_rmsd_official_at_1']:.4f} & {c['csp_match_rate_official_at_k']:.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("```\n")
    return "\n".join(lines)


def main() -> None:
    res = WANDA_ROOT / "results"
    out_dir = WANDA_ROOT / "presentation_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation = json.loads((res / "calibration_ablation.json").read_text(encoding="utf-8"))
    pilot_s = json.loads((res / "small_results.json").read_text(encoding="utf-8"))
    pilot_l = json.loads((res / "large_results.json").read_text(encoding="utf-8"))
    v1_s = json.loads((res / "large_scale_v1_small.json").read_text(encoding="utf-8"))
    v1_l = json.loads((res / "large_scale_v1_large.json").read_text(encoding="utf-8"))
    mp_s = json.loads((res / "mp20_small_results.json").read_text(encoding="utf-8"))
    mp_l = json.loads((res / "mp20_large_results.json").read_text(encoding="utf-8"))

    make_fig1(v1_s, v1_l, mp_s, mp_l, out_dir / "fig1_wanda_scaling_bars.png")
    make_fig2(pilot_s, pilot_l, v1_s, v1_l, out_dir / "fig2_sparsity_curves_v1.png")
    make_fig3(mp_s, mp_l, out_dir / "fig3_mp20_pareto_literature.png")
    make_fig4(v1_l, mp_s, mp_l, out_dir / "fig4_double_regime_regularization.png")
    make_fig5(ablation, pilot_l, out_dir / "fig5_calibration_and_mechanistic.png")

    md = build_slide_tables_md(ablation, pilot_s, pilot_l, v1_s, v1_l, mp_s, mp_l)
    (out_dir / "SLIDE_TABLES_AND_FIGURES.md").write_text(md, encoding="utf-8")
    print("Generated all 5 presentation figures + SLIDE_TABLES_AND_FIGURES.md in", out_dir, flush=True)


if __name__ == "__main__":
    main()
