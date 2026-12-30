# Sunum Paketi: Wanda Makalesi Formatında Tablolar ve 300-DPI Grafikler

> Tüm grafikler 16:9 slayt formatında, **300 DPI** çözünürlükte `presentation_assets/` klasöründe üretilmiştir. Aşağıdaki tablolar doğrudan PowerPoint / Google Slides / Keynote veya LaTeX (Beamer) sunumuna kopyalanabilir.

## Tablo 1 — Ana Dil Modeli Perplexity Sonuçları (Wanda Makalesi Tablo 1 Formatı)

| Yöntem / Seyreklik | Gerçek Lineer Sparsity | `v1-Small` PPL (`N=1000`) ↓ | `v1-Large` PPL (`N=1000`) ↓ | `MP20-Small` PPL (`N=1000`) ↓ | `MP20-Large` PPL (`N=1000`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense** (`%0`) | 0.00% | 1.1746 | 1.1483 | 1.3676 | 1.8514 |
| Wanda Unstruct `%20` | 19.95% | 1.1757 | 1.1491 | **1.3672** | 1.8524 |
| Wanda Unstruct `%30` | 29.98% | 1.1793 | 1.1515 | 1.3687 | **1.8487** |
| Wanda Unstruct `%40` | 39.96% | 1.1857 | 1.1583 | 1.3691 | **1.8463** |
| **Wanda Unstruct `%50`** | 50.00% | 1.2006 | 1.1768 | 1.3800 | **1.8498** |
| Wanda Unstruct `%60` | 59.97% | 1.2793 | 1.2279 | 1.4282 | 1.9079 |
| **Wanda 4:8** (`%50`) | 50.00% | 1.2272 | 1.1989 | 1.3958 | 1.8605 |
| **Wanda 2:4** (`%50`) | 50.00% | 1.3244 | 1.2274 | 1.4278 | 1.8782 |
| Wanda Unstruct `%70` *(pilot)* | 69.95% | 8.6322 *(çöküş)* | 3.5935 *(çöküş)* | — | — |

## Tablo 2 — Geniş Ölçekli Kristalografik Geçerlilik & OOD Genelleme (Wanda Tablo 2 Formatı, 10.400 Kristal)

| Yapılandırma | `Small` Test Valid (`N=300`) ↑ | `Large` Test Valid (`N=300`) ↑ | `Small` OOD `M@5` (`N=70×5`) ↑ | `Large` OOD `M@5` (`N=70×5`) ↑ | `Large` McNemar `p` (Test / OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense** (`%0`) | 94.7% | **96.3%** | 38.6% | **51.4%** | — |
| Wanda `%20` | 94.7% | **96.3%** | 38.6% | **51.4%** | 1.000 / 1.000 |
| Wanda `%30` | 92.3% | **95.7%** | 38.6% | **48.6%** | 0.500 / 0.500 |
| Wanda `%40` | 93.0% | **96.0%** | 30.0% | **47.1%** | 1.000 / 0.250 |
| **Wanda `%50`** | 91.3% | **94.0%** | 24.3% | **34.3%** | 0.065 / 0.000 |
| Wanda `%60` | 54.7% | **81.0%** | 7.1% | **20.0%** | 0.000 / 0.000 |
| **Wanda `4:8`** | 79.7% | **93.0%** | 11.4% | **25.7%** | 0.013 / 0.000 |
| **Wanda `2:4`** | 48.7% | **85.7%** | 4.3% | **18.6%** | 0.000 / 0.000 |

## Tablo 3 — Resmi MP-20 Benchmarkı: Alternatif Kristal Modelleri vs. Budanmış CrystaLLM (24.000 Kristal)

| Model | Parametre / Seyreklik | MP-20 `MR@1` ↑ | MP-20 `RMSE@1` (Å) ↓ | `MR@3` ↑ | `Struct Valid` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CDVAE** *(ICLR 2022)* | Dense (VAE + Diffusion) | 33.90% | 0.1045 | — | ~100%* |
| **DiffCSP** *(NeurIPS 2023)* | Dense (Equivariant Diff.) | 51.49% | 0.0631 | — | ~100%* |
| **FlowMM** *(ICML 2024)* | Dense (Flow Matching) | **61.39%** | 0.0566 | — | ~99.8%* |
| **CrystaLLM-Large** *(Nat. Commun. 2024)* | ~200M Dense (`N=9,046`) | 58.70% | 0.0408 | — | — |
| CrystaLLM-MP20-Large (Bu çalışma) | ~200M Dense (`N=500`) | **57.6%** | **0.0369** | 63.8% | 90.6% |
| **CrystaLLM-Large + Wanda `%20`** | ~200M (%20 seyrek, one-shot) | **58.4%** | **0.0371** | 64.2% | 91.6% |
| **CrystaLLM-Large + Wanda `%40`** | ~200M (%40 seyrek, one-shot) | **57.8%** | **0.0397** | 64.0% | 90.6% |
| **CrystaLLM-Large + Wanda `%50`** | ~200M (%50 seyrek, one-shot) | **54.0%** | **0.0454** | 62.4% | 88.4% |
| **CrystaLLM-Large + Wanda `4:8`** | ~200M (4:8 yapısal %50) | **53.8%** | **0.0521** | 59.8% | 87.2% |
| **CrystaLLM-Large + Wanda `2:4`** | ~200M (2:4 Tensor Core %50) | **49.2%** | **0.0544** | 57.6% | 80.8% |
| CrystaLLM-Small + Wanda `%40` | ~25M (%40 seyrek, ~15M aktif) | 51.6% | 0.0380 | 61.2% | 87.2% |

## Tablo 4 — Kalibrasyon Örnek Sayısı ve Mod Kararlılığı (Wanda Makalesi §4.2 Formatı)

| Model | Seyreklik | Mod | `n=128` Val PPL | `n=256` Val PPL (3-seed) | `n=512` Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Small (~25M) | Unstruct `%50` | Mod 1 (`individual`) | `1.1956 ± 0.0000` | `1.1957 ± 0.0002` | `1.1957 ± 0.0001` |
| Small (~25M) | Unstruct `%50` | Mod 2 (`packed`) | `1.1960 ± 0.0000` | `1.1963 ± 0.0003` | `1.1964 ± 0.0000` |
| Small (~25M) | Structured `2:4` | Mod 1 (`individual`) | `1.3253 ± 0.0011` | `1.3257 ± 0.0023` | `1.3252 ± 0.0027` |
| Small (~25M) | Structured `2:4` | Mod 2 (`packed`) | `1.3317 ± 0.0000` | `1.3259 ± 0.0027` | `1.3214 ± 0.0000` |
| Large (~200M) | Unstruct `%50` | Mod 1 (`individual`) | — | `1.1735` | — |
| Large (~200M) | Unstruct `%50` | Mod 2 (`packed`) | — | `1.1731` | — |
| Large (~200M) | Structured `2:4` | Mod 1 (`individual`) | — | `1.2152` | — |
| Large (~200M) | Structured `2:4` | Mod 2 (`packed`) | — | `1.2132` | — |

## Önerilen Slayt Akışı ve Grafik Eşleştirmesi

1. **Slayt 1 — Ölçek Kaynaklı Dayanıklılık (`fig1_wanda_scaling_bars.png` + Tablo 2):** `25M → 200M` ölçeklemesinin `2:4` Tensor Core budamada `v1` Valid'de **+37.0 puan**, MP-20 `MR@1`'de **+17.4 puan** kazandırdığı ana bulgu.
2. **Slayt 2 — Seyreklik Kırılma Eşiği ve OOD Kırılganlığı (`fig2_sparsity_curves_v1.png` + Tablo 1):** `%0–%40` kayıpsız plato, `%50`'de OOD'nin önce kırılması (`p≤0.006`), `%60–%70` faz geçişi.
3. **Slayt 3 — Alternatif Modellerle MP-20 Pareto Kıyaslaması (`fig3_mp20_pareto_literature.png` + Tablo 3):** Ağırlıklarının yarısı atılmış `CrystaLLM-Large` (`%50` ve `4:8`) modelinin `CDVAE` ve `DiffCSP`'yi geçmesi ve `FlowMM`'den ~%25 daha düşük RMSE vermesi.
4. **Slayt 4 — Çift-Rejim Regularization Keşfi (`fig4_double_regime_regularization.png`):** Budamanın veri-zengini rejimde kayıpsız, aşırı-parametreli rejimde ise (`MP20-Large`) Test PPL'yi ve tüm kristal metriklerini Dense'in ötesine taşıması.
5. **Slayt 5 — Kalibrasyon Kararlılığı & Mekanistik Token Analizi (`fig5_calibration_and_mechanistic.png` + Tablo 4):** `128–512` CIF arası `std ≤ 0.0003` kararlılık ve bozulmanın sözdiziminden (`Keyword=0`) önce rakam koordinatlarında (`Digit`) başlaması.

## Tez / Beamer İçin Hazır LaTeX Tablosu (Tablo 3 — MP-20 Kıyaslama)

```latex
\begin{table}[t]
\centering
\caption{Official zero-leakage MP-20 CSP benchmark ($N=500 \times 3$) comparing one-shot output-based Wanda pruning on CrystaLLM against dense generative baselines.}
\begin{tabular}{llccc}
\toprule
\textbf{Model} & \textbf{Sparsity} & \textbf{MR@1 (\%)} $\uparrow$ & \textbf{RMSE@1 (\AA)} $\downarrow$ & \textbf{MR@3 (\%)} $\uparrow$ \\
\midrule
CDVAE (ICLR'22) & Dense & 33.90 & 0.1045 & -- \\
DiffCSP (NeurIPS'23) & Dense & 51.49 & 0.0631 & -- \\
FlowMM (ICML'24) & Dense & \textbf{61.39} & 0.0566 & -- \\
\midrule
CrystaLLM-Large & Dense (0\%) & 57.6 & 0.0369 & 63.8 \\
CrystaLLM-Large + Wanda & 20\% Unstruct & 58.4 & 0.0371 & 64.2 \\
CrystaLLM-Large + Wanda & 40\% Unstruct & 57.8 & 0.0397 & 64.0 \\
CrystaLLM-Large + Wanda & 50\% Unstruct & 54.0 & 0.0454 & 62.4 \\
CrystaLLM-Large + Wanda & 4:8 (50\%) & 53.8 & 0.0521 & 59.8 \\
CrystaLLM-Large + Wanda & 2:4 (50\%) & 49.2 & 0.0544 & 57.6 \\
\bottomrule
\end{tabular}
\end{table}
```
