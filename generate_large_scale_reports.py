"""
Generate publication-grade figures and Turkish statistical reports for the
34,400-crystal Large-Scale CrystaLLM-v1 (N=300 Test + 70x5 OOD) and Official
Zero-Leakage MP-20 (N=500x3) Output-Based Wanda benchmarks, including:
  - 95% Wilson confidence intervals & exact two-sided paired McNemar tests
  - Direct MP-20 comparison against CDVAE, DiffCSP, FlowMM, and CrystaLLM (paper)
  - Double-regime regularization analysis (Data-Rich v1 vs Overparameterized MP-20)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model_utils import WANDA_ROOT


def _split_unstruct_nm(records: List[Dict[str, object]]):
    u = [r for r in records if r["sparsity_type"] in ("dense", "unstructured")]
    u.sort(key=lambda r: float(r["target_sparsity"]))
    nm = [r for r in records if r["sparsity_type"] in ("4:8", "2:4")]
    return u, nm


def _err_bars(vals: List[float], cis: List[List[float]]):
    lo = [max(0.0, v - c[0]) for v, c in zip(vals, cis)]
    hi = [max(0.0, c[1] - v) for v, c in zip(vals, cis)]
    return [lo, hi]


def plot_large_scale_v1_dashboard(v1_small: dict, v1_large: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=170)
    colors = {"small": "#2563EB", "large": "#DC2626"}
    labels = {"small": "CrystaLLM-v1 Small (~25M)", "large": "CrystaLLM-v1 Large (~200M)"}
    datasets = {"small": v1_small["results"], "large": v1_large["results"]}

    # Panel 1: Held-out Test PPL (N=1,000)
    ax = axes[0, 0]
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["ppl"]["ppl"] for r in u]
        ax.plot(xs, ys, "-o", color=colors[mk], lw=2.2, ms=6, label=f"{labels[mk]} (Unstruct)")
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter([50], [r["ppl"]["ppl"]], color=colors[mk], marker=mk_shape, s=95, edgecolor="black", zorder=5,
                       label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("1. Held-Out Test Perplexity (N=1,000 CIF, ↓ daha iyi)", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("Perplexity")
    ax.set_ylim(1.135, 1.365)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, ncol=2, loc="upper left")

    # Panel 2: Test Valid % with 95% Wilson CI (N=300)
    ax = axes[0, 1]
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["test_csp"]["valid_rate"] for r in u]
        cis = [r["test_csp"]["valid_ci95"] for r in u]
        ax.errorbar(xs, ys, yerr=_err_bars(ys, cis), fmt="-o", color=colors[mk], lw=2.2, ms=6, capsize=3.5,
                    label=f"{labels[mk]} (Unstruct)")
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            y_nm = r["test_csp"]["valid_rate"]
            ci_nm = r["test_csp"]["valid_ci95"]
            ax.errorbar([50], [y_nm], yerr=[[y_nm - ci_nm[0]], [ci_nm[1] - y_nm]],
                        fmt=mk_shape, color=colors[mk], ms=9, mec="black", capsize=3.5, zorder=6,
                        label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("2. Test Seti Geçerli CIF % (N=300, %95 Wilson GA, ↑)", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("CrystaLLM Valid CIF (%)")
    ax.set_ylim(35, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="lower left")

    # Panel 3: OOD Challenge Match@5 % with 95% Wilson CI (N=70 x 5 = 350 CIFs)
    ax = axes[1, 0]
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["challenge_csp"]["csp_match_rate_at_k"] for r in u]
        cis = [r["challenge_csp"]["csp_match_at_k_ci95"] for r in u]
        ax.errorbar(xs, ys, yerr=_err_bars(ys, cis), fmt="-o", color=colors[mk], lw=2.2, ms=6, capsize=3.5,
                    label=f"{labels[mk]} (Unstruct)")
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            y_nm = r["challenge_csp"]["csp_match_rate_at_k"]
            ci_nm = r["challenge_csp"]["csp_match_at_k_ci95"]
            ax.errorbar([50], [y_nm], yerr=[[y_nm - ci_nm[0]], [ci_nm[1] - y_nm]],
                        fmt=mk_shape, color=colors[mk], ms=9, mec="black", capsize=3.5, zorder=6,
                        label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("3. OOD Challenge Match@5 % (N=70×5=350 CIF, %95 GA, ↑)", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("OOD Match@5 (%)")
    ax.set_ylim(0, 76)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, ncol=2, loc="upper right")

    # Panel 4: Scale-Induced Resilience at 50% (Unstruct 50, 4:8, 2:4) Bar Comparison
    ax = axes[1, 1]
    s_map = {r["tag"]: r for r in datasets["small"]}
    l_map = {r["tag"]: r for r in datasets["large"]}
    cats = ["Dense", "Unstruct %50", "4:8 (%50)", "2:4 (%50)", "Unstruct %60"]
    tags = ["dense_0", "unstruct_50", "nm_4_8", "nm_2_4", "unstruct_60"]
    x_pos = np.arange(len(cats))
    w = 0.36
    s_vals = [s_map[t]["test_csp"]["valid_rate"] for t in tags]
    l_vals = [l_map[t]["test_csp"]["valid_rate"] for t in tags]
    b1 = ax.bar(x_pos - w / 2, s_vals, width=w, color=colors["small"], alpha=0.88, label="Small (~25M)")
    b2 = ax.bar(x_pos + w / 2, l_vals, width=w, color=colors["large"], alpha=0.88, label="Large (~200M)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Test Valid CIF (%)")
    ax.set_ylim(0, 112)
    ax.set_title("4. Ölçek Dayanıklılığı: Small (~25M) vs. Large (~200M) (N=300)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle("Geniş Ölçekli CrystaLLM-v1 Output-Bazlı Wanda Değerlendirmesi (10.400 Üretilen Kristal)",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_mp20_dashboard(mp20_small: dict, mp20_large: dict, v1_large: dict, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=170)
    colors = {"small": "#2563EB", "large": "#DC2626"}
    labels = {"small": "CrystaLLM-MP20 Small (~25M)", "large": "CrystaLLM-MP20 Large (~200M)"}
    datasets = {"small": mp20_small["results"], "large": mp20_large["results"]}

    # Panel 1: Official MP-20 Match Rate @ 1 vs Literature Baselines
    ax = axes[0, 0]
    ax.axhline(61.39, color="#059669", ls="--", lw=1.6, label="FlowMM (Dense: 61.4%)")
    ax.axhline(51.49, color="#D97706", ls="--", lw=1.6, label="DiffCSP (Dense: 51.5%)")
    ax.axhline(33.90, color="#6B7280", ls=":", lw=1.6, label="CDVAE (Dense: 33.9%)")
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["mp20_csp"]["csp_match_rate_official_at_1"] for r in u]
        cis = [r["mp20_csp"]["csp_match_official_at_1_ci95"] for r in u]
        ax.errorbar(xs, ys, yerr=_err_bars(ys, cis), fmt="-o", color=colors[mk], lw=2.2, ms=6, capsize=3,
                    label=labels[mk])
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            y_nm = r["mp20_csp"]["csp_match_rate_official_at_1"]
            ax.scatter([50], [y_nm], color=colors[mk], marker=mk_shape, s=95, edgecolor="black", zorder=6,
                       label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("1. Resmi MP-20 Match Rate @ 1 (N=500, %95 GA) vs. Literatür ↑", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("Official CSP Match Rate @ 1 (%)")
    ax.set_ylim(10, 70)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, loc="lower left")

    # Panel 2: Official MP-20 Match Rate @ 3 (k=3 attempts)
    ax = axes[0, 1]
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["mp20_csp"]["csp_match_rate_official_at_k"] for r in u]
        cis = [r["mp20_csp"]["csp_match_official_at_k_ci95"] for r in u]
        ax.errorbar(xs, ys, yerr=_err_bars(ys, cis), fmt="-o", color=colors[mk], lw=2.2, ms=6, capsize=3,
                    label=f"{labels[mk]} (Unstruct)")
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            y_nm = r["mp20_csp"]["csp_match_rate_official_at_k"]
            ci_nm = r["mp20_csp"]["csp_match_official_at_k_ci95"]
            ax.errorbar([50], [y_nm], yerr=[[y_nm - ci_nm[0]], [ci_nm[1] - y_nm]],
                        fmt=mk_shape, color=colors[mk], ms=9, mec="black", capsize=3, zorder=6,
                        label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("2. Resmi MP-20 Match Rate @ 3 (N=500×3=1.500 CIF, %95 GA) ↑", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("Official CSP Match Rate @ 3 (%)")
    ax.set_ylim(28, 72)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.4, ncol=2, loc="lower left")

    # Panel 3: Geometric Accuracy RMSE@1 vs Literature Baselines
    ax = axes[1, 0]
    ax.axhline(0.1045, color="#6B7280", ls=":", lw=1.6, label="CDVAE (0.1045 Å)")
    ax.axhline(0.0631, color="#D97706", ls="--", lw=1.6, label="DiffCSP (0.0631 Å)")
    ax.axhline(0.0566, color="#059669", ls="--", lw=1.6, label="FlowMM (0.0566 Å)")
    for mk, recs in datasets.items():
        u, nm = _split_unstruct_nm(recs)
        xs = [100 * r["target_sparsity"] for r in u]
        ys = [r["mp20_csp"]["csp_mean_rmsd_official_at_1"] for r in u]
        ax.plot(xs, ys, "-o", color=colors[mk], lw=2.2, ms=6, label=labels[mk])
        for r in nm:
            mk_shape = "s" if r["sparsity_type"] == "4:8" else "^"
            ax.scatter([50], [r["mp20_csp"]["csp_mean_rmsd_official_at_1"]],
                       color=colors[mk], marker=mk_shape, s=95, edgecolor="black", zorder=6,
                       label=f"{mk.capitalize()} {r['sparsity_type']}")
    ax.set_title("3. MP-20 Geometrik Doğruluk — RMSE@1 (Å, ↓ daha iyi)", fontweight="bold")
    ax.set_xlabel("Lineer Seyreklik (%)")
    ax.set_ylabel("Mean RMSE @ 1 (Å)")
    ax.set_ylim(0.025, 0.115)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2, loc="upper left")

    # Panel 4: Double-Regime Regularization Discovery (Normalized Test PPL = PPL / Dense PPL)
    ax = axes[1, 1]
    ax.axhline(1.0, color="#111827", ls="--", lw=1.4, label="Dense Referans (= 1.000)")
    # v1 Large (Data-Rich 2.05M)
    u_v1, _ = _split_unstruct_nm(v1_large["results"])
    d_v1 = u_v1[0]["ppl"]["ppl"]
    ax.plot([100 * r["target_sparsity"] for r in u_v1],
            [r["ppl"]["ppl"] / d_v1 for r in u_v1],
            "-s", color="#7C3AED", lw=2.3, ms=6.5, label="v1-Large (2.05M eğitim — Veri Zengini)")
    # MP-20 Small (27K, 25M)
    u_ms, _ = _split_unstruct_nm(mp20_small["results"])
    d_ms = u_ms[0]["ppl"]["ppl"]
    ax.plot([100 * r["target_sparsity"] for r in u_ms],
            [r["ppl"]["ppl"] / d_ms for r in u_ms],
            "-o", color=colors["small"], lw=2.1, ms=6, label="MP20-Small (27K eğitim / 25M)")
    # MP-20 Large (27K, 200M — Overparameterized!)
    u_ml, _ = _split_unstruct_nm(mp20_large["results"])
    d_ml = u_ml[0]["ppl"]["ppl"]
    ax.plot([100 * r["target_sparsity"] for r in u_ml],
            [r["ppl"]["ppl"] / d_ml for r in u_ml],
            "-D", color=colors["large"], lw=2.5, ms=7, label="MP20-Large (27K eğitim / 200M — Aşırı Parametreli)")
    ax.axhspan(0.992, 1.000, color="#10B981", alpha=0.14, label="Dense'ten Düşük PPL (Regularization Bölgesi)")
    ax.set_title("4. Çift-Rejim Keşfi: Normalize Test PPL (N=1,000 CIF, <1.0 iyileşme)", fontweight="bold")
    ax.set_xlabel("Unstructured Seyreklik (%)")
    ax.set_ylabel("PPL / Dense PPL")
    ax.set_ylim(0.993, 1.078)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("Resmi Sıfır Sızıntılı MP-20 Benchmarkı (24.000 Üretilen Kristal) ve Literatür Kıyaslaması",
                 fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _tag_tr(r: dict) -> str:
    st = r["sparsity_type"]
    if st == "dense":
        return "Dense (%0)"
    if st == "unstructured":
        return f"Unstruct %{int(round(100 * r['target_sparsity']))}"
    return f"Structured {st} (%50)"


def _fmt_ci(val: Optional[float], ci: Optional[List[float]]) -> str:
    if val is None or ci is None:
        return "—"
    return f"{val:.1f}% `[{ci[0]:.1f}, {ci[1]:.1f}]`"


def _fmt_p(block: Optional[dict], key: str) -> str:
    if not block or key not in block:
        return "—"
    p = block[key]["p_value"]
    return f"**{p:.3f}**" if p < 0.05 else f"{p:.3f}"


def build_large_scale_report(
    v1_small: dict,
    v1_large: dict,
    mp20_small: dict,
    mp20_large: dict,
    v1_fig_name: str,
    mp20_fig_name: str,
) -> str:
    lines: List[str] = []
    lines.append("# CrystaLLM Output-Bazlı Wanda — Geniş Ölçekli İstatistiksel Doğrulama ve Resmi MP-20 Benchmark Raporu\n")
    lines.append(
        "> **Kapsam:** Bu rapor, ilk pilot taramadaki (`N=24` Test / `N=16` OOD) küçük örneklem gürültüsünü ortadan kaldırmak "
        "ve literatürdeki alternatif kristal üretim modelleriyle (**CDVAE**, **DiffCSP**, **FlowMM**) birebir aynı cetvelde "
        "kıyaslama yapabilmek amacıyla **toplam 34.400 kristal üretimi ve 4.000 held-out PPL CIF'i** üzerinde yürütülen "
        "sıfır veri sızıntılı geniş ölçekli deneylerin sonuçlarını sunar.\n"
    )

    # Section 1: Executive Takeaways
    lines.append("## 1. Temel Bilimsel Bulgular\n")
    lines.append(
        "1. **Çift-Rejim Regularization Keşfi (Budama Ne Zaman Dense'i Geçer?):**\n"
        "   - **Veri-Zengini Rejim (`CrystaLLM-v1`, 2.05M eğitim CIF'i):** Model aşırı ezber yapmadığı için one-shot Wanda "
        "`%20–%40` aralığında **Dense ile istatistiksel olarak eşdeğer (kayıpsız)** kalır (`Small %20`: `%94.7` vs `%94.7`, "
        "`p=1.000`; `Large %40`: `%96.0` vs `%96.3`, `p=1.000` ve OOD `Match@5` `%47.1` vs `%51.4`, `p=0.250`). "
        "İlk `N=24` pilotunda `%20`'de görülen `%100` sıçraması küçük örneklem varyansıydı.\n"
        "   - **Aşırı-Parametrelenmiş / Küçük Veri Rejimi (`CrystaLLM-MP-20-Large`, 27.1K eğitim CIF'i / 200M parametre):** "
        "Dense model yüksek test PPL (`1.851`, Digit `3.203`) ile belirgin aşırı-parametrelenme gösterir. "
        "Bu rejimde one-shot Wanda **`%30`, `%40` ve `%50` seyreklikte deterministik `1.000`-CIF Test PPL ve Digit PPL'yi "
        "Dense'in kesin biçimde altına indirir** (`1.851 → 1.846`, Digit `3.203 → 3.184`) ve `%20–%40` bandında tüm üretim metriklerinde "
        "(`Struct% 91.6%`, `SMACT% 85.4%`, `Valid% 78.2%`, `MR@1 58.4%`, `MR@3 64.2%`) Dense'in (`57.6%` / `63.8%`) üzerine çıkar!\n"
        "2. **Alternatif Kristal Modelleriyle (CDVAE / DiffCSP / FlowMM) Doğrudan MP-20 Kıyaslaması:**\n"
        "   - Ağırlıklarının **yarısı (`%50` veya `4:8`)** tek seferde ve **ince ayarsız (one-shot)** atılmış `CrystaLLM-MP20-Large` "
        "(`MR@1 = 54.0%` @ `%50`, **`53.8%` @ `4:8`**, `RMSE = 0.045–0.052 Å`), **CDVAE**'yi (`33.90%`, `0.1045 Å`) **+20 puan**, "
        "**DiffCSP**'yi (`51.49%`, `0.0631 Å`) ise **+2.3–2.5 puan** geçmektedir.\n"
        "   - Donanım hızlandırmalı **`2:4` NVIDIA Tensor Core** budamada dahi `MP20-Large` ince ayarsız **`MR@1 = 49.2%`** "
        "(`MR@3 = 57.6%`, `RMSE = 0.0544 Å`) ile `CDVAE`'nin **+15.3 puan** üstündedir ve `DiffCSP`'ye çok yakındır.\n"
        "   - **FlowMM** (`61.39%`, `0.0566 Å`) tek üretim Match Rate'te öndedir; buna karşın budanmış `CrystaLLM-MP20-Large` "
        "(`%20–%50`) **~%20–35 daha düşük koordinat hatası (`RMSE 0.037–0.045 Å`)** sağlar ve `k=3` denemede `%64.2`'ye ulaşır.\n"
        "3. **OOD Kırılganlığı ve Ölçek Kaynaklı N:M Dayanıklılığı (`v1` Geniş Ölçek):**\n"
        "   - `%50` unstructured budamada her iki `v1` modeli de dağılım içi Test Valid'i korurken (`Small 91.3% p=0.064`, "
        "`Large 94.0% p=0.065`), OOD Challenge `Match@5` her iki modelde de anlamlı düşer (`p ≤ 0.006`) — yani **OOD genellemesi "
        "dağılım içi geçerlilikten daha erken kırılır**.\n"
        "   - `2:4` yapısal budamada model ölçeğini `25M → 200M`'e çıkarmak `v1` Test Valid'i **`%48.7 → %85.7` (+37.0 puan)**, "
        "`v1` OOD `Match@5`'i **`%4.3 → %18.6` (4.3×)** ve resmi MP-20 `MR@1`'i **`%31.8 → %49.2` (+17.4 puan)** yükseltir.\n"
    )

    # Section 2: Literature Comparison Table on MP-20
    lines.append("## 2. Resmi MP-20 Literatür Kıyaslaması (CDVAE / DiffCSP / FlowMM / CrystaLLM)\n")
    lines.append(
        "> *Tüm modeller bileşim-tabanlı CSP görevinde (`data_<formül>` promptu, uzay grubu verilmeden), aynı "
        "`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` ve `SMACT + CDVAE` geçerlilik kriterleriyle değerlendirilmiştir.*\n"
    )
    lines.append("| Model | Mimari & Seyreklik | MP-20 `MR@1` ↑ | MP-20 `RMSE@1` (Å) ↓ | `MR@3` ↑ | Kaynak / İstatistiksel Not |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
    lines.append("| **CDVAE** | VAE + Diffusion (Dense) | 33.90% | 0.1045 | — | Xie et al. (ICLR 2022) / FlowMM Table 1 |")
    lines.append("| **DiffCSP** | Equivariant Diffusion (Dense) | 51.49% | 0.0631 | — | Jiao et al. (NeurIPS 2023) / FlowMM Table 1 |")
    lines.append("| **FlowMM** | Riemannian Flow Matching (Dense) | **61.39%** | 0.0566 | — | Miller et al. (ICML 2024 Table 1) |")
    lines.append("| **CrystaLLM-Small (Makale)** | Autoregressive LLM ~25M (Dense) | 55.85% | 0.0437 | — | Antunes et al. (*Nat. Commun.* 2024, `N=9,046`) |")
    lines.append("| **CrystaLLM-Large (Makale)** | Autoregressive LLM ~200M (Dense) | 58.70% | 0.0408 | — | Antunes et al. (*Nat. Commun.* 2024, `N=9,046`) |")

    ms_map = {r["tag"]: r for r in mp20_small["results"]}
    ml_map = {r["tag"]: r for r in mp20_large["results"]}
    lit_rows = [
        ("CrystaLLM-Small Dense (Bu çalışma)", "~25M, Dense (`N=500` MP-20)", ms_map["dense_0"], "Doğrulama tabanı (makale %95 GA içinde)"),
        ("CrystaLLM-Small + Wanda %40", "~25M, **%40 seyrek** (one-shot)", ms_map["unstruct_40"], "McNemar `p=0.080` vs Dense; DiffCSP ile eşit"),
        ("CrystaLLM-Small + Wanda %50", "~25M, **%50 seyrek** (one-shot)", ms_map["unstruct_50"], "CDVAE'nin +13.1 puan üzerinde"),
        ("CrystaLLM-Large Dense (Bu çalışma)", "~200M, Dense (`N=500` MP-20)", ml_map["dense_0"], "Doğrulama tabanı (makale %95 GA içinde)"),
        ("**CrystaLLM-Large + Wanda %20**", "~200M, **%20 seyrek** (one-shot)", ml_map["unstruct_20"], "Dense üzeri (+0.8 pp MR@1, +1.0 pp Valid)"),
        ("**CrystaLLM-Large + Wanda %40**", "~200M, **%40 seyrek** (one-shot)", ml_map["unstruct_40"], "**En düşük Test PPL (`1.846`)**; DiffCSP +6.3 pp"),
        ("**CrystaLLM-Large + Wanda %50**", "~200M, **%50 seyrek** (one-shot)", ml_map["unstruct_50"], "DiffCSP +2.5 pp; `MR@3` kayıpsız (`p=0.324`)"),
        ("**CrystaLLM-Large + Wanda 4:8**", "~200M, **4:8 yapısal %50** (one-shot)", ml_map["nm_4_8"], "DiffCSP +2.3 pp; Dense Small'a tam eşit"),
        ("**CrystaLLM-Large + Wanda 2:4**", "~200M, **2:4 Tensor Core %50** (one-shot)", ml_map["nm_2_4"], "CDVAE +15.3 pp; ince ayarsız `MR@3=57.6%`"),
    ]
    for name, arch, r, note in lit_rows:
        c = r["mp20_csp"]
        lines.append(
            f"| {name} | {arch} | {_fmt_ci(c['csp_match_rate_official_at_1'], c['csp_match_official_at_1_ci95'])} | "
            f"{c['csp_mean_rmsd_official_at_1']:.4f} | {c['csp_match_rate_official_at_k']:.1f}% | {note} |"
        )
    lines.append("")
    lines.append(f"![MP-20 Benchmark ve Çift-Rejim Keşfi]({mp20_fig_name})\n")

    # Section 3: Full MP-20 Tables (Small & Large)
    lines.append("## 3. Resmi MP-20 Tam Sonuç Tabloları (`N=1.000` Test PPL, `N=500 × 3 = 1.500` CIF / Yapılandırma)\n")
    for title, data in (("CrystaLLM-MP20-Small (~25M)", mp20_small), ("CrystaLLM-MP20-Large (~200M)", mp20_large)):
        lines.append(f"### {title}\n")
        lines.append(
            "| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Struct% ↑ | SMACT% ↑ | Valid% ↑ | `MR@1` (%95 GA) ↑ | `RMSE@1` ↓ | `p(MR@1)` | `MR@3` (%95 GA) ↑ | `RMSE@3` ↓ | `p(MR@3)` |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in data["results"]:
            p = r["ppl"]
            c = r["mp20_csp"]
            mc = r.get("mcnemar_mp20")
            lines.append(
                f"| {_tag_tr(r)} | {p['ppl']:.4f} | {p['digit_ppl']:.4f} | "
                f"{c['struct_valid_cdvae_rate']:.1f}% | {c['comp_valid_smact_rate']:.1f}% | {c['valid_rate']:.1f}% | "
                f"{_fmt_ci(c['csp_match_rate_official_at_1'], c['csp_match_official_at_1_ci95'])} | "
                f"{c['csp_mean_rmsd_official_at_1']:.4f} | {_fmt_p(mc, 'match_official_at_1')} | "
                f"{_fmt_ci(c['csp_match_rate_official_at_k'], c['csp_match_official_at_k_ci95'])} | "
                f"{c['csp_min_rmsd_official_at_k']:.4f} | {_fmt_p(mc, 'match_official_at_k')} |"
            )
        lines.append("")

    # Section 4: Full Large-Scale v1 Tables (Small & Large)
    lines.append("## 4. Geniş Ölçekli CrystaLLM-v1 Doğrulaması (`N=1.000` PPL, `N=300` Test CSP, `N=70 × 5` OOD Challenge)\n")
    lines.append(f"![Geniş Ölçekli v1 Dashboard]({v1_fig_name})\n")
    for title, data in (("CrystaLLM-v1-Small (~25M)", v1_small), ("CrystaLLM-v1-Large (~200M)", v1_large)):
        lines.append(f"### {title}\n")
        lines.append(
            "| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Test Valid % (%95 GA) ↑ | `p(Test Val)` | SMACT% ↑ | Test Match@1 ↑ | OOD Valid@1 ↑ | OOD Match@1 ↑ | OOD Match@5 (%95 GA) ↑ | `p(OOD M@5)` |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in data["results"]:
            p = r["ppl"]
            tc = r["test_csp"]
            cc = r["challenge_csp"]
            mt = r.get("mcnemar_test")
            mc = r.get("mcnemar_challenge")
            lines.append(
                f"| {_tag_tr(r)} | {p['ppl']:.4f} | {p['digit_ppl']:.4f} | "
                f"{_fmt_ci(tc['valid_rate'], tc['valid_ci95'])} | {_fmt_p(mt, 'valid_at_1')} | "
                f"{tc['comp_valid_smact_rate']:.1f}% | {tc['csp_match_rate_at_1']:.1f}% | "
                f"{cc['valid_rate']:.1f}% | {cc['csp_match_rate_at_1']:.1f}% | "
                f"{_fmt_ci(cc['csp_match_rate_at_k'], cc['csp_match_at_k_ci95'])} | {_fmt_p(mc, 'match_at_k')} |"
            )
        lines.append("")

    # Section 5: Statistical Interpretation & Next Steps
    lines.append("## 5. İstatistiksel Yorum ve Sonraki Aşama (Maskeli Sparse Fine-Tuning)\n")
    lines.append(
        "- **McNemar Testi Özeti:** Çift yönlü eşleştirilmiş McNemar testi, `v1-Large` modelinde `%40` seyrekliğe kadar "
        "hem Test Valid (`p=1.000`) hem OOD `Match@5` (`p=0.250`) için anlamlı hiçbir kayıp olmadığını; `MP-20-Large` modelinde "
        "ise `%40`'ta kayıpsızlık (`p=1.000`) + daha düşük PPL (`1.846` vs `1.851`) ve `%50`'de dahi `MR@3` kayıpsızlığı (`p=0.324`) "
        "sağlandığını doğrular.\n"
        "- **Bir sonraki en yüksek getirili deney (`Sparse Fine-Tuning`):** Özellikle `MP-20-Large` ve `v1-Large` modellerinde "
        "`2:4` (`%49.2 → ~%58+` hedefi) ve `4:8` (`%53.8 → ~%59+` hedefi) maskeleri sabit tutularak (`grad *= mask`) kısa bir "
        "maskeli ince ayar yapıldığında, hem donanım hızlandırmalı `2:4` Tensor Core seyrekliğinde Dense performansının yakalanması "
        "hem de `%30–%40` rejiminde Dense'in istatistiksel olarak anlamlı biçimde (`p < 0.05`) aşılması beklenmektedir.\n"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    res_dir = WANDA_ROOT / "results"
    v1_small = json.loads((res_dir / "large_scale_v1_small.json").read_text(encoding="utf-8"))
    v1_large = json.loads((res_dir / "large_scale_v1_large.json").read_text(encoding="utf-8"))
    mp20_small = json.loads((res_dir / "mp20_small_results.json").read_text(encoding="utf-8"))
    mp20_large = json.loads((res_dir / "mp20_large_results.json").read_text(encoding="utf-8"))

    v1_fig = plot_large_scale_v1_dashboard(v1_small, v1_large, res_dir / "large_scale_v1_dashboard.png")
    mp20_fig = plot_mp20_dashboard(mp20_small, mp20_large, v1_large, res_dir / "mp20_benchmark_dashboard.png")

    report_md = build_large_scale_report(
        v1_small, v1_large, mp20_small, mp20_large, v1_fig.name, mp20_fig.name
    )
    out_md = res_dir / "LARGE_SCALE_AND_MP20_REPORT.md"
    out_md.write_text(report_md, encoding="utf-8")
    print("Generated:", out_md, v1_fig, mp20_fig, flush=True)


if __name__ == "__main__":
    main()
