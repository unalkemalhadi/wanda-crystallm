"""
Clean, publication-ready visualizations for the CrystaLLM Output-Based Wanda report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _split_unstructured_and_nm(records: List[Dict[str, object]]):
    unstruct = [r for r in records if r["sparsity_type"] in ("dense", "unstructured")]
    unstruct.sort(key=lambda r: float(r["target_sparsity"]))
    nm = [r for r in records if r["sparsity_type"] in ("4:8", "2:4")]
    return unstruct, nm


def plot_summary_dashboard(
    results_by_model: Dict[str, List[Dict[str, object]]],
    out_path: Path,
) -> Path:
    """
    Create a clean 2x2 executive dashboard comparing Small (~25M) and Large (~200M):
      (1) Test PPL vs Sparsity (with 4:8 and 2:4 markers)
      (2) CrystaLLM Overall Valid CIF % vs Sparsity (Test set)
      (3) CSP Match Rate % vs Sparsity (Test set)
      (4) OOD Challenge Set Valid CIF % vs Sparsity
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    colors = {"small": "#2563EB", "large": "#DC2626"}
    labels = {"small": "CrystaLLM-Small (~25M)", "large": "CrystaLLM-Large (~200M)"}

    # Panel 1: Test PPL (log scale if needed)
    ax = axes[0, 0]
    for mkey, recs in results_by_model.items():
        if not recs:
            continue
        unstruct, nm = _split_unstructured_and_nm(recs)
        xs = [100 * r["target_sparsity"] for r in unstruct]
        ys = [r["ppl"]["ppl"] for r in unstruct]
        ax.plot(xs, ys, "-o", color=colors[mkey], label=f"{labels[mkey]} (Unstruct)", linewidth=2.2, markersize=6)
        for r in nm:
            marker = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter(
                [50.0],
                [r["ppl"]["ppl"]],
                color=colors[mkey],
                marker=marker,
                s=95,
                edgecolor="black",
                zorder=5,
                label=f"{mkey.capitalize()} {r['sparsity_type']}",
            )
    ax.set_title("1. Held-Out Test Perplexity (↓ daha iyi)", fontweight="bold")
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("Perplexity (log eksen)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Panel 2: Test Set Valid CIF %
    ax = axes[0, 1]
    for mkey, recs in results_by_model.items():
        if not recs:
            continue
        unstruct, nm = _split_unstructured_and_nm(recs)
        xs = [100 * r["target_sparsity"] for r in unstruct if r.get("test_csp")]
        ys = [r["test_csp"]["valid_rate"] for r in unstruct if r.get("test_csp")]
        ax.plot(xs, ys, "-o", color=colors[mkey], label=f"{labels[mkey]} (Unstruct)", linewidth=2.2, markersize=6)
        for r in nm:
            if not r.get("test_csp"):
                continue
            marker = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter(
                [50.0],
                [r["test_csp"]["valid_rate"]],
                color=colors[mkey],
                marker=marker,
                s=95,
                edgecolor="black",
                zorder=5,
                label=f"{mkey.capitalize()} {r['sparsity_type']}",
            )
    ax.set_title("2. Test Seti Geçerli CIF Oranı — Valid % (↑ daha iyi)", fontweight="bold")
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("Valid CIF (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Panel 3: CSP Match Rate %
    ax = axes[1, 0]
    max_match_y = 20.0
    for mkey, recs in results_by_model.items():
        if not recs:
            continue
        unstruct, nm = _split_unstructured_and_nm(recs)
        xs = [100 * r["target_sparsity"] for r in unstruct if r.get("test_csp") and r["test_csp"].get("csp_match_rate") is not None]
        ys = [r["test_csp"]["csp_match_rate"] for r in unstruct if r.get("test_csp") and r["test_csp"].get("csp_match_rate") is not None]
        if ys:
            max_match_y = max(max_match_y, max(ys))
        ax.plot(xs, ys, "-o", color=colors[mkey], label=f"{labels[mkey]} (Unstruct)", linewidth=2.2, markersize=6)
        for r in nm:
            if not r.get("test_csp") or r["test_csp"].get("csp_match_rate") is None:
                continue
            max_match_y = max(max_match_y, float(r["test_csp"]["csp_match_rate"]))
            marker = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter(
                [50.0],
                [r["test_csp"]["csp_match_rate"]],
                color=colors[mkey],
                marker=marker,
                s=95,
                edgecolor="black",
                zorder=5,
                label=f"{mkey.capitalize()} {r['sparsity_type']}",
            )
    ax.set_title("3. Test Seti CSP Yapı Eşleşme Oranı — Match Rate % (↑ daha iyi)", fontweight="bold")
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("CSP Match Rate (%)")
    ax.set_ylim(-1.5, min(105.0, max(25.0, max_match_y * 1.45)))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    # Panel 4: Challenge Set (OOD) Valid CIF %
    ax = axes[1, 1]
    for mkey, recs in results_by_model.items():
        if not recs:
            continue
        unstruct, nm = _split_unstructured_and_nm(recs)
        xs = [100 * r["target_sparsity"] for r in unstruct if r.get("challenge_csp")]
        ys = [r["challenge_csp"]["valid_rate"] for r in unstruct if r.get("challenge_csp")]
        ax.plot(xs, ys, "-o", color=colors[mkey], label=f"{labels[mkey]} (Unstruct)", linewidth=2.2, markersize=6)
        for r in nm:
            if not r.get("challenge_csp"):
                continue
            marker = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter(
                [50.0],
                [r["challenge_csp"]["valid_rate"]],
                color=colors[mkey],
                marker=marker,
                s=95,
                edgecolor="black",
                zorder=5,
                label=f"{mkey.capitalize()} {r['sparsity_type']}",
            )
    ax.set_title("4. OOD Challenge Set Geçerli CIF Oranı — Valid % (↑ daha iyi)", fontweight="bold")
    ax.set_xlabel("Sparsity (%)")
    ax.set_ylabel("Valid CIF (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    fig.suptitle("CrystaLLM Output-Bazlı Wanda Budama: Small vs. Large Genel Bakış", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_token_category_losses(
    results_by_model: Dict[str, List[Dict[str, object]]],
    out_path: Path,
) -> Path:
    """Plot token-category loss breakdown (All, Digits, Atoms, Keywords, SpaceGroups)."""
    models = [m for m in ("small", "large") if results_by_model.get(m)]
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.8), dpi=160, squeeze=False)

    cat_specs = [
        ("loss", "Tüm Token'lar", "#111827", "-o"),
        ("digit_loss", "Rakamlar (Koordinat/Hücre)", "#DC2626", "-s"),
        ("atom_loss", "Element Sembolleri", "#2563EB", "-^"),
        ("keyword_loss", "CIF Anahtar Kelimeleri", "#059669", "-d"),
        ("sg_loss", "Uzay Grupları", "#D97706", "-v"),
    ]

    for idx, mkey in enumerate(models):
        ax = axes[0, idx]
        unstruct, _ = _split_unstructured_and_nm(results_by_model[mkey])
        xs = [100 * r["target_sparsity"] for r in unstruct]
        for field, lbl, col, fmt in cat_specs:
            ys = [r["ppl"][field] for r in unstruct]
            ax.plot(xs, ys, fmt, color=col, label=lbl, linewidth=2.0, markersize=5)
        ax.set_title(f"CrystaLLM-{mkey.capitalize()}: Token Kategorisine Göre Kayıp", fontweight="bold")
        ax.set_xlabel("Unstructured Sparsity (%)")
        ax.set_ylabel("Cross-Entropy Loss (↓ daha iyi)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
