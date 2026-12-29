# CrystaLLM — Output-Bazlı Wanda Budama Detaylı Teknik Raporu

## 1. Deney Düzeneği ve Yöntem

- **Budama algoritması:** `locuslab/wanda` birebir uyarlaması (`S_{i,j} = |W_{i,j}| · √scaler_row_j`, satır/output-bazlı sıralama, ağırlık güncellemesiz, katman katman ileri aktivasyon yayılımlı).
- **Budanan katmanlar:** Yalnızca `transformer.h[l]` içindeki `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj` (`wte`, `wpe`, `ln_*` ve weight-tied `lm_head` korundu).
- **Sıfır veri sızıntısı:** Kalibrasyon `cifs_v1_train.tar.gz`, kalibrasyon mod seçimi `cifs_v1_val.tar.gz`, nihai değerlendirme `cifs_v1_test.tar.gz` ve `challenge_set_v1` (OOD) üzerinden yürütüldü.

## 2. Kalibrasyon Modu, Örnek Sayısı ve Seed Ablasyonu

- **Seçilen mod:** `packed` (kompozit skorlar [mean+std]: `{'individual': 1.2281937337982847, 'packed': 1.2278440328790947}`)

### CrystaLLM-Small (Dense Val PPL = `1.1724`, Digit PPL = `1.2871`)

| Seyreklik | Mod | CIF Sayısı | Seed Sayısı | Val PPL (ort ± std) | Digit PPL (ort ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| unstructured (%50) | `individual` | 128 | 3 | `1.1956 ± 0.0000` | `1.3381 ± 0.0001` |
| unstructured (%50) | `individual` | 256 | 3 | `1.1957 ± 0.0002` | `1.3383 ± 0.0004` |
| unstructured (%50) | `individual` | 512 | 3 | `1.1957 ± 0.0001` | `1.3384 ± 0.0001` |
| 2:4 (%50) | `individual` | 128 | 3 | `1.3253 ± 0.0011` | `1.6209 ± 0.0007` |
| 2:4 (%50) | `individual` | 256 | 3 | `1.3257 ± 0.0023` | `1.6217 ± 0.0079` |
| 2:4 (%50) | `individual` | 512 | 3 | `1.3252 ± 0.0027` | `1.6211 ± 0.0071` |
| unstructured (%50) | `packed` | 128 | 1 | `1.1960 ± 0.0000` | `1.3388 ± 0.0000` |
| unstructured (%50) | `packed` | 256 | 3 | `1.1963 ± 0.0003` | `1.3393 ± 0.0006` |
| unstructured (%50) | `packed` | 512 | 1 | `1.1964 ± 0.0000` | `1.3394 ± 0.0000` |
| 2:4 (%50) | `packed` | 128 | 1 | `1.3317 ± 0.0000` | `1.6407 ± 0.0000` |
| 2:4 (%50) | `packed` | 256 | 3 | `1.3259 ± 0.0027` | `1.6244 ± 0.0069` |
| 2:4 (%50) | `packed` | 512 | 1 | `1.3214 ± 0.0000` | `1.6138 ± 0.0000` |

### CrystaLLM-Large (Dense Val PPL = `1.1520`, Digit PPL = `1.2409`)

| Seyreklik | Mod | CIF Sayısı | Seed Sayısı | Val PPL (ort ± std) | Digit PPL (ort ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| unstructured (%50) | `individual` | 256 | 1 | `1.1735 ± 0.0000` | `1.2881 ± 0.0000` |
| 2:4 (%50) | `individual` | 256 | 1 | `1.2152 ± 0.0000` | `1.3755 ± 0.0000` |
| unstructured (%50) | `packed` | 256 | 1 | `1.1731 ± 0.0000` | `1.2871 ± 0.0000` |
| 2:4 (%50) | `packed` | 256 | 1 | `1.2132 ± 0.0000` | `1.3722 ± 0.0000` |

## 3. Görsel Karşılaştırmalar

![Genel Dashboard](summary_dashboard.png)

![Token Kategori Kayıpları](token_category_losses.png)

## 4. CrystaLLM-Small (~25M) — Tam Sonuçlar

- **Mimari:** `n_layer=8`, `n_head=8`, `n_embd=512`, `block_size=1024`, toplam parametre: `25,888,768`.
- **Kalibrasyon:** Mod=`packed`, `512` tabakalı CIF (`174,491` token; element dağılımı: `{'2_binary': 61, '3_ternary': 378, '4+_quaternary': 73}`, uzunluk dilimleri: `{'long(>=450)': 19, 'medium(240-449)': 493}`).

### A. Held-Out Test Dil Modeli ve Token-Kategori Analizi

| Yapılandırma | Gerçek Lineer Sparsity | Genel Sparsity | Test PPL | Digit PPL | Atom PPL | Keyword PPL | SpaceGroup PPL | Budama (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 0.00% | 0.00% | 1.1799 | 1.3038 | 1.7085 | 1.0000 | 2.6828 | 0.0 |
| Unstruct %10 | 9.96% | 9.68% | 1.1801 | 1.3041 | 1.7090 | 1.0000 | 2.6806 | 0.2 |
| Unstruct %20 | 19.94% | 19.38% | 1.1811 | 1.3065 | 1.7092 | 1.0000 | 2.6762 | 0.2 |
| Unstruct %30 | 29.92% | 29.08% | 1.1846 | 1.3140 | 1.7130 | 1.0000 | 2.6634 | 0.2 |
| Unstruct %40 | 39.89% | 38.78% | 1.1910 | 1.3277 | 1.7173 | 1.0000 | 2.7354 | 0.2 |
| Unstruct %50 | 50.00% | 48.60% | 1.2047 | 1.3566 | 1.7319 | 1.0000 | 2.9168 | 0.2 |
| Unstruct %60 | 59.96% | 58.29% | 1.2874 | 1.5332 | 1.8389 | 1.0074 | 3.4294 | 0.2 |
| Unstruct %70 | 69.94% | 67.99% | 8.6322 | 9.1318 | 488.1120 | 5.6238 | 650.8687 | 0.2 |
| Structured 4:8 (%50) | 50.00% | 48.60% | 1.2302 | 1.4115 | 1.7594 | 1.0000 | 3.2057 | 0.1 |
| Structured 2:4 (%50) | 50.00% | 48.60% | 1.3290 | 1.6280 | 1.8567 | 1.0025 | 4.1702 | 0.1 |

### B. Held-Out Test Seti Kristalografik Geçerlilik & CSP Benchmarkları

| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | Bond Reas. | **Valid %** | CDVAE Struct | CSP Match | RMSD | Density W-Dist | Vol Err | Unique% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.995 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.043 | 4.482 | 0.001 | 100.0% |
| Unstruct %10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.995 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.053 | 4.487 | 0.001 | 100.0% |
| Unstruct %20 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | **100.0%** | 100.0% | 12.5% | 0.045 | 4.494 | 0.001 | 100.0% |
| Unstruct %30 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.982 | 87.5% | **87.5%** | 100.0% | 12.5% | 0.050 | 4.492 | 0.002 | 100.0% |
| Unstruct %40 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 0.958 | 95.8% | **95.8%** | 95.8% | 12.5% | 0.049 | 4.530 | 0.002 | 100.0% |
| Unstruct %50 | 100.0% | 100.0% | 100.0% | 100.0% | 95.8% | 0.915 | 87.5% | **87.5%** | 91.7% | 12.5% | 0.068 | 4.655 | 0.003 | 100.0% |
| Unstruct %60 | 100.0% | 95.8% | 79.2% | 79.2% | 83.3% | 0.833 | 83.3% | **70.8%** | 83.3% | 8.3% | 0.096 | 4.908 | 0.012 | 100.0% |
| Unstruct %70 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.0% | **0.0%** | 0.0% | 0.0% | — | — | — | 0.0% |
| Structured 4:8 (%50) | 100.0% | 100.0% | 95.8% | 83.3% | 95.8% | 0.827 | 79.2% | **70.8%** | 87.5% | 12.5% | 0.191 | 4.725 | 0.004 | 100.0% |
| Structured 2:4 (%50) | 100.0% | 91.7% | 70.8% | 62.5% | 70.8% | 0.722 | 70.8% | **50.0%** | 75.0% | 4.2% | 0.092 | 4.414 | 0.011 | 100.0% |

### C. OOD Challenge Set Benchmarkları

| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | **Valid %** | CDVAE Struct | CSP Match | RMSD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 100.0% | 87.5% | 81.2% | 87.5% | 87.5% | 0.695 | **25.0%** | 75.0% | 25.0% | 0.264 |
| Unstruct %10 | 100.0% | 87.5% | 81.2% | 81.2% | 87.5% | 0.766 | **25.0%** | 87.5% | 25.0% | 0.265 |
| Unstruct %20 | 100.0% | 75.0% | 75.0% | 75.0% | 75.0% | 0.709 | **37.5%** | 75.0% | 18.8% | 0.210 |
| Unstruct %30 | 100.0% | 81.2% | 75.0% | 81.2% | 81.2% | 0.742 | **43.8%** | 81.2% | 25.0% | 0.216 |
| Unstruct %40 | 100.0% | 75.0% | 68.8% | 68.8% | 75.0% | 0.628 | **31.2%** | 68.8% | 31.2% | 0.309 |
| Unstruct %50 | 100.0% | 75.0% | 68.8% | 68.8% | 75.0% | 0.604 | **18.8%** | 75.0% | 12.5% | 0.074 |
| Unstruct %60 | 93.8% | 62.5% | 37.5% | 12.5% | 56.2% | 0.268 | **0.0%** | 37.5% | 0.0% | — |
| Unstruct %70 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | **0.0%** | 0.0% | 0.0% | — |
| Structured 4:8 (%50) | 100.0% | 75.0% | 18.8% | 12.5% | 68.8% | 0.541 | **0.0%** | 62.5% | 0.0% | — |
| Structured 2:4 (%50) | 100.0% | 68.8% | 6.2% | 6.2% | 43.8% | 0.222 | **0.0%** | 43.8% | 0.0% | — |

### D. Katman ve Alt-Modül Bazlı Seyreklik Doğrulaması (`%50 Unstruct` & `2:4`)

- Budanabilir Transformer lineer ağırlık payı: **`97.21%`** (`25,165,824` / `25,888,768` parametre). Korunan katmanlar (`wte`, `wpe`, `ln_*`, weight-tied `lm_head`): **`0.00%` seyreklik (tam yoğun)**.
- Tüm bloklarda (`h[0]..h[7]`) homojen satır-bazlı budama doğrulandı: `%50 Unstruct` alt-modül seyreklikleri `c_attn=50.00%`, `c_proj=50.00%`, `c_fc=50.00%`, `mlp.c_proj=50.00%`; `2:4` alt-modül seyreklikleri tüm bloklarda tam **`50.00%`** (genel model seyrekliği: **`48.60%`**).

### E. Hata Modu Evrimi ve Örnek Kristal (OOD Challenge CIF) Analizi

| Yapılandırma | OOD Eşleşen Kristaller (`StructureMatcher` RMSD Å) | Baskın Geçersizlik / Hata Nedenleri |
| :--- | :--- | :--- |
| Dense (%0) | `Ba2AuIO6` (0.202), `Ba2HfF8` (0.420), `Ba2MnCr` (0.023), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (9), `AssertionError` (2), `formül_uyumsuzluğu` (1) |
| Unstruct %40 | `Ba2AuIO6` (0.358), `Ba2MnCr` (0.025), `Ba3GeTeS4` (0.378), `Ba9Yb2(SiO4)6` (0.376), `Ca2Bi2O7` (0.407) | `bağ_uzunluğu_tolerans_dışı` (6), `AssertionError` (4), `formül_uyumsuzluğu` (1) |
| Unstruct %50 | `Ba2MnCr` (0.025), `Ca2Bi2O7` (0.123) | `bağ_uzunluğu_tolerans_dışı` (7), `AssertionError` (4), `formül_uyumsuzluğu` (1), `wyckoff_çokluk_hatası` (1) |
| Unstruct %60 | — | `wyckoff_çokluk_hatası` (5), `AssertionError` (4), `formül_uyumsuzluğu` (3), `not_sensible` (1), `bağ_uzunluğu_tolerans_dışı` (1), `abnormal_num_sites_1248` (1), `ValueError` (1) |
| Unstruct %70 | — | `not_sensible` (16) |
| Structured 4:8 (%50) | — | `formül_uyumsuzluğu` (9), `AssertionError` (3), `wyckoff_çokluk_hatası` (1), `uzay_grubu_sapması` (1), `bağ_uzunluğu_tolerans_dışı` (1), `abnormal_num_sites_408` (1) |
| Structured 2:4 (%50) | — | `formül_uyumsuzluğu` (8), `AssertionError` (4), `bağ_uzunluğu_tolerans_dışı` (1), `ValueError` (1), `abnormal_num_sites_1632` (1), `TypeError` (1) |

## 5. CrystaLLM-Large (~200M) — Tam Sonuçlar

- **Mimari:** `n_layer=16`, `n_head=16`, `n_embd=1024`, `block_size=2048`, toplam parametre: `203,837,440`.
- **Kalibrasyon:** Mod=`packed`, `256` tabakalı CIF (`88,544` token; element dağılımı: `{'2_binary': 30, '3_ternary': 189, '4+_quaternary': 37}`, uzunluk dilimleri: `{'long(>=450)': 11, 'medium(240-449)': 245}`).

### A. Held-Out Test Dil Modeli ve Token-Kategori Analizi

| Yapılandırma | Gerçek Lineer Sparsity | Genel Sparsity | Test PPL | Digit PPL | Atom PPL | Keyword PPL | SpaceGroup PPL | Budama (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 0.00% | 0.00% | 1.1347 | 1.2035 | 1.7089 | 1.0000 | 2.6947 | 0.0 |
| Unstruct %10 | 9.97% | 9.85% | 1.1347 | 1.2036 | 1.7089 | 1.0000 | 2.6879 | 1.2 |
| Unstruct %20 | 19.95% | 19.70% | 1.1354 | 1.2050 | 1.7094 | 1.0000 | 2.6905 | 1.2 |
| Unstruct %30 | 29.98% | 29.61% | 1.1379 | 1.2104 | 1.7108 | 1.0000 | 2.6880 | 1.2 |
| Unstruct %40 | 39.96% | 39.47% | 1.1461 | 1.2280 | 1.7109 | 1.0000 | 2.7190 | 1.3 |
| Unstruct %50 | 50.00% | 49.38% | 1.1744 | 1.2896 | 1.7130 | 1.0000 | 2.8528 | 1.3 |
| Unstruct %60 | 59.97% | 59.23% | 1.2572 | 1.4730 | 1.7536 | 1.0000 | 3.3218 | 1.3 |
| Unstruct %70 | 69.95% | 69.08% | 3.5935 | 3.6344 | 55.6571 | 4.6376 | 14.1104 | 1.3 |
| Structured 4:8 (%50) | 50.00% | 49.38% | 1.2063 | 1.3596 | 1.7263 | 1.0000 | 2.8892 | 0.5 |
| Structured 2:4 (%50) | 50.00% | 49.38% | 1.2525 | 1.4619 | 1.7442 | 1.0000 | 3.2086 | 0.5 |

### B. Held-Out Test Seti Kristalografik Geçerlilik & CSP Benchmarkları

| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | Bond Reas. | **Valid %** | CDVAE Struct | CSP Match | RMSD | Density W-Dist | Vol Err | Unique% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.988 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.060 | 4.496 | 0.002 | 100.0% |
| Unstruct %10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.995 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.062 | 4.407 | 0.001 | 100.0% |
| Unstruct %20 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 100.0% | **100.0%** | 100.0% | 12.5% | 0.131 | 4.410 | 0.001 | 100.0% |
| Unstruct %30 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.993 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.138 | 4.440 | 0.002 | 100.0% |
| Unstruct %40 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.995 | 95.8% | **95.8%** | 100.0% | 12.5% | 0.142 | 4.489 | 0.002 | 100.0% |
| Unstruct %50 | 100.0% | 95.8% | 95.8% | 95.8% | 95.8% | 0.946 | 91.7% | **91.7%** | 95.8% | 12.5% | 0.141 | 4.213 | 0.002 | 100.0% |
| Unstruct %60 | 100.0% | 95.8% | 95.8% | 91.7% | 91.7% | 0.896 | 79.2% | **79.2%** | 95.8% | 12.5% | 0.136 | 4.103 | 0.005 | 100.0% |
| Unstruct %70 | 16.7% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.0% | **0.0%** | 0.0% | 0.0% | — | — | — | 0.0% |
| Structured 4:8 (%50) | 100.0% | 100.0% | 95.8% | 100.0% | 95.8% | 0.955 | 91.7% | **91.7%** | 95.8% | 12.5% | 0.106 | 4.636 | 0.004 | 100.0% |
| Structured 2:4 (%50) | 100.0% | 95.8% | 87.5% | 87.5% | 87.5% | 0.873 | 83.3% | **79.2%** | 91.7% | 12.5% | 0.135 | 5.065 | 0.008 | 100.0% |

### C. OOD Challenge Set Benchmarkları

| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | **Valid %** | CDVAE Struct | CSP Match | RMSD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 100.0% | 87.5% | 81.2% | 87.5% | 87.5% | 0.757 | **43.8%** | 81.2% | 43.8% | 0.161 |
| Unstruct %10 | 100.0% | 87.5% | 81.2% | 87.5% | 87.5% | 0.715 | **43.8%** | 81.2% | 43.8% | 0.201 |
| Unstruct %20 | 100.0% | 87.5% | 81.2% | 87.5% | 87.5% | 0.752 | **43.8%** | 81.2% | 37.5% | 0.227 |
| Unstruct %30 | 100.0% | 81.2% | 81.2% | 81.2% | 81.2% | 0.759 | **37.5%** | 81.2% | 43.8% | 0.221 |
| Unstruct %40 | 100.0% | 81.2% | 81.2% | 81.2% | 75.0% | 0.640 | **25.0%** | 68.8% | 25.0% | 0.256 |
| Unstruct %50 | 100.0% | 81.2% | 81.2% | 75.0% | 81.2% | 0.629 | **18.8%** | 68.8% | 12.5% | 0.238 |
| Unstruct %60 | 100.0% | 81.2% | 68.8% | 62.5% | 81.2% | 0.581 | **18.8%** | 68.8% | 12.5% | 0.222 |
| Unstruct %70 | 56.2% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000 | **0.0%** | 0.0% | 0.0% | — |
| Structured 4:8 (%50) | 100.0% | 75.0% | 75.0% | 75.0% | 75.0% | 0.546 | **25.0%** | 62.5% | 18.8% | 0.257 |
| Structured 2:4 (%50) | 100.0% | 68.8% | 56.2% | 50.0% | 68.8% | 0.482 | **12.5%** | 56.2% | 12.5% | 0.207 |

### D. Katman ve Alt-Modül Bazlı Seyreklik Doğrulaması (`%50 Unstruct` & `2:4`)

- Budanabilir Transformer lineer ağırlık payı: **`98.77%`** (`201,326,592` / `203,837,440` parametre). Korunan katmanlar (`wte`, `wpe`, `ln_*`, weight-tied `lm_head`): **`0.00%` seyreklik (tam yoğun)**.
- Tüm bloklarda (`h[0]..h[15]`) homojen satır-bazlı budama doğrulandı: `%50 Unstruct` alt-modül seyreklikleri `c_attn=50.00%`, `c_proj=50.00%`, `c_fc=50.00%`, `mlp.c_proj=50.00%`; `2:4` alt-modül seyreklikleri tüm bloklarda tam **`50.00%`** (genel model seyrekliği: **`49.38%`**).

### E. Hata Modu Evrimi ve Örnek Kristal (OOD Challenge CIF) Analizi

| Yapılandırma | OOD Eşleşen Kristaller (`StructureMatcher` RMSD Å) | Baskın Geçersizlik / Hata Nedenleri |
| :--- | :--- | :--- |
| Dense (%0) | `Ba2AuIO6` (0.193), `Ba2MnCr` (0.021), `Ba3GeTeS4` (0.070), `Ba4GeSb2Se11` (0.025), `Ba9Yb2(SiO4)6` (0.406), `CH3NH3PbI3` (0.000), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (6), `AssertionError` (2), `formül_uyumsuzluğu` (1) |
| Unstruct %40 | `Ba2MnCr` (0.023), `Ba3GeTeS4` (0.107), `Ba4GeSb2Se11` (0.487), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (8), `AssertionError` (3), `TypeError` (1) |
| Unstruct %50 | `Ba2MnCr` (0.067), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (9), `AssertionError` (3), `wyckoff_çokluk_hatası` (1) |
| Unstruct %60 | `Ba2MnCr` (0.036), `Ca2Bi2O7` (0.407) | `bağ_uzunluğu_tolerans_dışı` (6), `AssertionError` (3), `formül_uyumsuzluğu` (2), `wyckoff_çokluk_hatası` (2) |
| Unstruct %70 | — | `not_sensible` (7), `ZeroDivisionError` (7), `ValueError` (2) |
| Structured 4:8 (%50) | `Ba2MnCr` (0.004), `Ba3GeTeS4` (0.357), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (8), `AssertionError` (4) |
| Structured 2:4 (%50) | `Ba2MnCr` (0.004), `Ca2Bi2O7` (0.409) | `bağ_uzunluğu_tolerans_dışı` (6), `AssertionError` (5), `formül_uyumsuzluğu` (2), `wyckoff_çokluk_hatası` (1) |

