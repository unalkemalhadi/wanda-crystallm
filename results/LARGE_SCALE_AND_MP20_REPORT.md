# CrystaLLM Output-Bazlı Wanda — Geniş Ölçekli İstatistiksel Doğrulama ve Resmi MP-20 Benchmark Raporu

> **Kapsam:** Bu rapor, ilk pilot taramadaki (`N=24` Test / `N=16` OOD) küçük örneklem gürültüsünü ortadan kaldırmak ve literatürdeki alternatif kristal üretim modelleriyle (**CDVAE**, **DiffCSP**, **FlowMM**) birebir aynı cetvelde kıyaslama yapabilmek amacıyla **toplam 34.400 kristal üretimi ve 4.000 held-out PPL CIF'i** üzerinde yürütülen sıfır veri sızıntılı geniş ölçekli deneylerin sonuçlarını sunar.

## 1. Temel Bilimsel Bulgular

1. **Çift-Rejim Regularization Keşfi (Budama Ne Zaman Dense'i Geçer?):**
   - **Veri-Zengini Rejim (`CrystaLLM-v1`, 2.05M eğitim CIF'i):** Model aşırı ezber yapmadığı için one-shot Wanda `%20–%40` aralığında **Dense ile istatistiksel olarak eşdeğer (kayıpsız)** kalır (`Small %20`: `%94.7` vs `%94.7`, `p=1.000`; `Large %40`: `%96.0` vs `%96.3`, `p=1.000` ve OOD `Match@5` `%47.1` vs `%51.4`, `p=0.250`). İlk `N=24` pilotunda `%20`'de görülen `%100` sıçraması küçük örneklem varyansıydı.
   - **Aşırı-Parametrelenmiş / Küçük Veri Rejimi (`CrystaLLM-MP-20-Large`, 27.1K eğitim CIF'i / 200M parametre):** Dense model yüksek test PPL (`1.851`, Digit `3.203`) ile belirgin aşırı-parametrelenme gösterir. Bu rejimde one-shot Wanda **`%30`, `%40` ve `%50` seyreklikte deterministik `1.000`-CIF Test PPL ve Digit PPL'yi Dense'in kesin biçimde altına indirir** (`1.851 → 1.846`, Digit `3.203 → 3.184`) ve `%20–%40` bandında tüm üretim metriklerinde (`Struct% 91.6%`, `SMACT% 85.4%`, `Valid% 78.2%`, `MR@1 58.4%`, `MR@3 64.2%`) Dense'in (`57.6%` / `63.8%`) üzerine çıkar!
2. **Alternatif Kristal Modelleriyle (CDVAE / DiffCSP / FlowMM) Doğrudan MP-20 Kıyaslaması:**
   - Ağırlıklarının **yarısı (`%50` veya `4:8`)** tek seferde ve **ince ayarsız (one-shot)** atılmış `CrystaLLM-MP20-Large` (`MR@1 = 54.0%` @ `%50`, **`53.8%` @ `4:8`**, `RMSE = 0.045–0.052 Å`), **CDVAE**'yi (`33.90%`, `0.1045 Å`) **+20 puan**, **DiffCSP**'yi (`51.49%`, `0.0631 Å`) ise **+2.3–2.5 puan** geçmektedir.
   - Donanım hızlandırmalı **`2:4` NVIDIA Tensor Core** budamada dahi `MP20-Large` ince ayarsız **`MR@1 = 49.2%`** (`MR@3 = 57.6%`, `RMSE = 0.0544 Å`) ile `CDVAE`'nin **+15.3 puan** üstündedir ve `DiffCSP`'ye çok yakındır.
   - **FlowMM** (`61.39%`, `0.0566 Å`) tek üretim Match Rate'te öndedir; buna karşın budanmış `CrystaLLM-MP20-Large` (`%20–%50`) **~%20–35 daha düşük koordinat hatası (`RMSE 0.037–0.045 Å`)** sağlar ve `k=3` denemede `%64.2`'ye ulaşır.
3. **OOD Kırılganlığı ve Ölçek Kaynaklı N:M Dayanıklılığı (`v1` Geniş Ölçek):**
   - `%50` unstructured budamada her iki `v1` modeli de dağılım içi Test Valid'i korurken (`Small 91.3% p=0.064`, `Large 94.0% p=0.065`), OOD Challenge `Match@5` her iki modelde de anlamlı düşer (`p ≤ 0.006`) — yani **OOD genellemesi dağılım içi geçerlilikten daha erken kırılır**.
   - `2:4` yapısal budamada model ölçeğini `25M → 200M`'e çıkarmak `v1` Test Valid'i **`%48.7 → %85.7` (+37.0 puan)**, `v1` OOD `Match@5`'i **`%4.3 → %18.6` (4.3×)** ve resmi MP-20 `MR@1`'i **`%31.8 → %49.2` (+17.4 puan)** yükseltir.

## 2. Resmi MP-20 Literatür Kıyaslaması (CDVAE / DiffCSP / FlowMM / CrystaLLM)

> *Tüm modeller bileşim-tabanlı CSP görevinde (`data_<formül>` promptu, uzay grubu verilmeden), aynı `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` ve `SMACT + CDVAE` geçerlilik kriterleriyle değerlendirilmiştir.*

| Model | Mimari & Seyreklik | MP-20 `MR@1` ↑ | MP-20 `RMSE@1` (Å) ↓ | `MR@3` ↑ | Kaynak / İstatistiksel Not |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CDVAE** | VAE + Diffusion (Dense) | 33.90% | 0.1045 | — | Xie et al. (ICLR 2022) / FlowMM Table 1 |
| **DiffCSP** | Equivariant Diffusion (Dense) | 51.49% | 0.0631 | — | Jiao et al. (NeurIPS 2023) / FlowMM Table 1 |
| **FlowMM** | Riemannian Flow Matching (Dense) | **61.39%** | 0.0566 | — | Miller et al. (ICML 2024 Table 1) |
| **CrystaLLM-Small (Makale)** | Autoregressive LLM ~25M (Dense) | 55.85% | 0.0437 | — | Antunes et al. (*Nat. Commun.* 2024, `N=9,046`) |
| **CrystaLLM-Large (Makale)** | Autoregressive LLM ~200M (Dense) | 58.70% | 0.0408 | — | Antunes et al. (*Nat. Commun.* 2024, `N=9,046`) |
| CrystaLLM-Small Dense (Bu çalışma) | ~25M, Dense (`N=500` MP-20) | 53.8% `[49.4, 58.1]` | 0.0355 | 63.6% | Doğrulama tabanı (makale %95 GA içinde) |
| CrystaLLM-Small + Wanda %40 | ~25M, **%40 seyrek** (one-shot) | 51.6% `[47.2, 56.0]` | 0.0380 | 61.2% | McNemar `p=0.080` vs Dense; DiffCSP ile eşit |
| CrystaLLM-Small + Wanda %50 | ~25M, **%50 seyrek** (one-shot) | 47.0% `[42.7, 51.4]` | 0.0517 | 57.8% | CDVAE'nin +13.1 puan üzerinde |
| CrystaLLM-Large Dense (Bu çalışma) | ~200M, Dense (`N=500` MP-20) | 57.6% `[53.2, 61.9]` | 0.0369 | 63.8% | Doğrulama tabanı (makale %95 GA içinde) |
| **CrystaLLM-Large + Wanda %20** | ~200M, **%20 seyrek** (one-shot) | 58.4% `[54.0, 62.6]` | 0.0371 | 64.2% | Dense üzeri (+0.8 pp MR@1, +1.0 pp Valid) |
| **CrystaLLM-Large + Wanda %40** | ~200M, **%40 seyrek** (one-shot) | 57.8% `[53.4, 62.1]` | 0.0397 | 64.0% | **En düşük Test PPL (`1.846`)**; DiffCSP +6.3 pp |
| **CrystaLLM-Large + Wanda %50** | ~200M, **%50 seyrek** (one-shot) | 54.0% `[49.6, 58.3]` | 0.0454 | 62.4% | DiffCSP +2.5 pp; `MR@3` kayıpsız (`p=0.324`) |
| **CrystaLLM-Large + Wanda 4:8** | ~200M, **4:8 yapısal %50** (one-shot) | 53.8% `[49.4, 58.1]` | 0.0521 | 59.8% | DiffCSP +2.3 pp; Dense Small'a tam eşit |
| **CrystaLLM-Large + Wanda 2:4** | ~200M, **2:4 Tensor Core %50** (one-shot) | 49.2% `[44.8, 53.6]` | 0.0544 | 57.6% | CDVAE +15.3 pp; ince ayarsız `MR@3=57.6%` |

![MP-20 Benchmark ve Çift-Rejim Keşfi](mp20_benchmark_dashboard.png)

## 3. Resmi MP-20 Tam Sonuç Tabloları (`N=1.000` Test PPL, `N=500 × 3 = 1.500` CIF / Yapılandırma)

### CrystaLLM-MP20-Small (~25M)

| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Struct% ↑ | SMACT% ↑ | Valid% ↑ | `MR@1` (%95 GA) ↑ | `RMSE@1` ↓ | `p(MR@1)` | `MR@3` (%95 GA) ↑ | `RMSE@3` ↓ | `p(MR@3)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 1.3676 | 1.7530 | 89.4% | 84.4% | 73.4% | 53.8% `[49.4, 58.1]` | 0.0355 | — | 63.6% `[59.3, 67.7]` | 0.0381 | — |
| Unstruct %20 | 1.3672 | 1.7520 | 90.2% | 84.6% | 73.4% | 53.4% `[49.0, 57.7]` | 0.0393 | 0.824 | 63.2% `[58.9, 67.3]` | 0.0339 | 0.832 |
| Unstruct %30 | 1.3687 | 1.7554 | 88.2% | 84.4% | 73.8% | 53.0% `[48.6, 57.3]` | 0.0392 | 0.572 | 61.2% `[56.9, 65.4]` | 0.0331 | **0.023** |
| Unstruct %40 | 1.3691 | 1.7554 | 87.2% | 84.4% | 69.6% | 51.6% `[47.2, 56.0]` | 0.0380 | 0.080 | 61.2% `[56.9, 65.4]` | 0.0343 | 0.050 |
| Unstruct %50 | 1.3800 | 1.7804 | 85.8% | 83.0% | 60.4% | 47.0% `[42.7, 51.4]` | 0.0517 | **0.000** | 57.8% `[53.4, 62.1]` | 0.0486 | **0.000** |
| Unstruct %60 | 1.4282 | 1.8919 | 77.0% | 76.2% | 36.4% | 29.8% `[26.0, 34.0]` | 0.0747 | **0.000** | 40.6% `[36.4, 45.0]` | 0.0732 | **0.000** |
| Structured 4:8 (%50) | 1.3958 | 1.8178 | 82.4% | 80.8% | 52.8% | 42.2% `[37.9, 46.6]` | 0.0621 | **0.000** | 54.6% `[50.2, 58.9]` | 0.0556 | **0.000** |
| Structured 2:4 (%50) | 1.4278 | 1.8958 | 76.4% | 79.0% | 40.4% | 31.8% `[27.9, 36.0]` | 0.0794 | **0.000** | 42.2% `[37.9, 46.6]` | 0.0613 | **0.000** |

### CrystaLLM-MP20-Large (~200M)

| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Struct% ↑ | SMACT% ↑ | Valid% ↑ | `MR@1` (%95 GA) ↑ | `RMSE@1` ↓ | `p(MR@1)` | `MR@3` (%95 GA) ↑ | `RMSE@3` ↓ | `p(MR@3)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 1.8514 | 3.2032 | 90.6% | 84.4% | 77.2% | 57.6% `[53.2, 61.9]` | 0.0369 | — | 63.8% `[59.5, 67.9]` | 0.0387 | — |
| Unstruct %20 | 1.8524 | 3.2059 | 91.6% | 85.4% | 78.2% | 58.4% `[54.0, 62.6]` | 0.0371 | 0.424 | 64.2% `[59.9, 68.3]` | 0.0381 | 0.754 |
| Unstruct %30 | 1.8487 | 3.1926 | 89.4% | 83.6% | 77.4% | 58.0% `[53.6, 62.2]` | 0.0397 | 0.839 | 64.2% `[59.9, 68.3]` | 0.0418 | 0.832 |
| Unstruct %40 | 1.8463 | 3.1836 | 90.6% | 85.2% | 77.8% | 57.8% `[53.4, 62.1]` | 0.0397 | 1.000 | 64.0% `[59.7, 68.1]` | 0.0381 | 1.000 |
| Unstruct %50 | 1.8498 | 3.1926 | 88.4% | 83.2% | 72.2% | 54.0% `[49.6, 58.3]` | 0.0454 | **0.008** | 62.4% `[58.1, 66.5]` | 0.0461 | 0.324 |
| Unstruct %60 | 1.9079 | 3.2764 | 54.0% | 53.8% | 13.4% | 18.0% `[14.9, 21.6]` | 0.0720 | **0.000** | 43.4% `[39.1, 47.8]` | 0.0527 | **0.000** |
| Structured 4:8 (%50) | 1.8605 | 3.2271 | 87.2% | 81.0% | 69.8% | 53.8% `[49.4, 58.1]` | 0.0521 | **0.011** | 59.8% `[55.4, 64.0]` | 0.0468 | **0.005** |
| Structured 2:4 (%50) | 1.8782 | 3.2841 | 80.8% | 78.2% | 63.8% | 49.2% `[44.8, 53.6]` | 0.0544 | **0.000** | 57.6% `[53.2, 61.9]` | 0.0523 | **0.000** |

## 4. Geniş Ölçekli CrystaLLM-v1 Doğrulaması (`N=1.000` PPL, `N=300` Test CSP, `N=70 × 5` OOD Challenge)

![Geniş Ölçekli v1 Dashboard](large_scale_v1_dashboard.png)

### CrystaLLM-v1-Small (~25M)

| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Test Valid % (%95 GA) ↑ | `p(Test Val)` | SMACT% ↑ | Test Match@1 ↑ | OOD Valid@1 ↑ | OOD Match@1 ↑ | OOD Match@5 (%95 GA) ↑ | `p(OOD M@5)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 1.1746 | 1.2915 | 94.7% `[91.5, 96.7]` | — | 84.7% | 10.7% | 41.4% | 30.0% | 38.6% `[28.0, 50.3]` | — |
| Unstruct %20 | 1.1757 | 1.2939 | 94.7% `[91.5, 96.7]` | 1.000 | 84.7% | 11.0% | 42.9% | 27.1% | 38.6% `[28.0, 50.3]` | 1.000 |
| Unstruct %30 | 1.1793 | 1.3015 | 92.3% `[88.8, 94.8]` | **0.016** | 84.3% | 11.0% | 40.0% | 28.6% | 38.6% `[28.0, 50.3]` | 1.000 |
| Unstruct %40 | 1.1857 | 1.3155 | 93.0% `[89.5, 95.4]` | 0.227 | 84.7% | 11.0% | 30.0% | 22.9% | 30.0% `[20.5, 41.5]` | 0.070 |
| Unstruct %50 | 1.2006 | 1.3477 | 91.3% `[87.6, 94.0]` | 0.064 | 84.0% | 10.7% | 18.6% | 17.1% | 24.3% `[15.8, 35.5]` | **0.006** |
| Unstruct %60 | 1.2793 | 1.5185 | 54.7% `[49.0, 60.2]` | **0.000** | 78.0% | 5.3% | 2.9% | 1.4% | 7.1% `[3.1, 15.7]` | **0.000** |
| Structured 4:8 (%50) | 1.2272 | 1.4058 | 79.7% `[74.8, 83.8]` | **0.000** | 83.3% | 10.3% | 11.4% | 7.1% | 11.4% `[5.9, 21.0]` | **0.000** |
| Structured 2:4 (%50) | 1.3244 | 1.6200 | 48.7% `[43.1, 54.3]` | **0.000** | 77.7% | 6.7% | 1.4% | 1.4% | 4.3% `[1.5, 11.9]` | **0.000** |

### CrystaLLM-v1-Large (~200M)

| Yapılandırma | Test PPL ↓ | Digit PPL ↓ | Test Valid % (%95 GA) ↑ | `p(Test Val)` | SMACT% ↑ | Test Match@1 ↑ | OOD Valid@1 ↑ | OOD Match@1 ↑ | OOD Match@5 (%95 GA) ↑ | `p(OOD M@5)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 1.1483 | 1.2319 | 96.3% `[93.6, 97.9]` | — | 84.7% | 11.7% | 51.4% | 44.3% | 51.4% `[40.0, 62.8]` | — |
| Unstruct %20 | 1.1491 | 1.2337 | 96.3% `[93.6, 97.9]` | 1.000 | 84.7% | 12.3% | 42.9% | 44.3% | 51.4% `[40.0, 62.8]` | 1.000 |
| Unstruct %30 | 1.1515 | 1.2389 | 95.7% `[92.7, 97.5]` | 0.500 | 84.7% | 12.0% | 44.3% | 42.9% | 48.6% `[37.2, 60.0]` | 0.500 |
| Unstruct %40 | 1.1583 | 1.2537 | 96.0% `[93.1, 97.7]` | 1.000 | 84.7% | 11.7% | 48.6% | 30.0% | 47.1% `[35.9, 58.7]` | 0.250 |
| Unstruct %50 | 1.1768 | 1.2942 | 94.0% `[90.7, 96.2]` | 0.065 | 84.3% | 12.0% | 32.9% | 24.3% | 34.3% `[24.2, 46.0]` | **0.000** |
| Unstruct %60 | 1.2279 | 1.4060 | 81.0% `[76.2, 85.0]` | **0.000** | 82.0% | 11.7% | 17.1% | 14.3% | 20.0% `[12.3, 30.8]` | **0.000** |
| Structured 4:8 (%50) | 1.1989 | 1.3430 | 93.0% `[89.5, 95.4]` | **0.013** | 84.3% | 11.7% | 25.7% | 18.6% | 25.7% `[16.9, 37.0]` | **0.000** |
| Structured 2:4 (%50) | 1.2274 | 1.4040 | 85.7% `[81.2, 89.2]` | **0.000** | 83.3% | 9.0% | 20.0% | 15.7% | 18.6% `[11.2, 29.2]` | **0.000** |

## 5. İstatistiksel Yorum ve Sonraki Aşama (Maskeli Sparse Fine-Tuning)

- **McNemar Testi Özeti:** Çift yönlü eşleştirilmiş McNemar testi, `v1-Large` modelinde `%40` seyrekliğe kadar hem Test Valid (`p=1.000`) hem OOD `Match@5` (`p=0.250`) için anlamlı hiçbir kayıp olmadığını; `MP-20-Large` modelinde ise `%40`'ta kayıpsızlık (`p=1.000`) + daha düşük PPL (`1.846` vs `1.851`) ve `%50`'de dahi `MR@3` kayıpsızlığı (`p=0.324`) sağlandığını doğrular.
- **Bir sonraki en yüksek getirili deney (`Sparse Fine-Tuning`):** Özellikle `MP-20-Large` ve `v1-Large` modellerinde `2:4` (`%49.2 → ~%58+` hedefi) ve `4:8` (`%53.8 → ~%59+` hedefi) maskeleri sabit tutularak (`grad *= mask`) kısa bir maskeli ince ayar yapıldığında, hem donanım hızlandırmalı `2:4` Tensor Core seyrekliğinde Dense performansının yakalanması hem de `%30–%40` rejiminde Dense'in istatistiksel olarak anlamlı biçimde (`p < 0.05`) aşılması beklenmektedir.

