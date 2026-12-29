# CrystaLLM — Output-Bazlı Wanda Budama Özet Raporu

> **Tek bakışta özet:** Bu rapor, `locuslab/wanda` yöntemiyle (ağırlık güncellemesiz, satır/output-bazlı `|W| · ||X||₂` skoru) **CrystaLLM-Small (~25M)** ve **CrystaLLM-Large (~200M)** modellerinin `%0–%70` unstructured ve `4:8` / `2:4` structured budama sonuçlarını özetler. Tüm ayrıntılar ve ablasyon tabloları [DETAILED_REPORT.md](DETAILED_REPORT.md) dosyasındadır.

## 1. Temel Bulgular

- **Kalibrasyon seçimi:** Eğitim (`cifs_v1_train`) splitinden tabakalı (element sayısı × kristal sistemi × uzunluk) seçilen CIF'lerle yapılan ablasyonda **Mod 2 (Paketli blok)** daha kararlı/başarılı bulunarak tüm ana deneylerde sabitlendi.
- **CrystaLLM-Small (~25M):** Dense Test Valid `95.8%` (PPL `1.180`). ≤5 puan kayıpla güvenli unstructured sınır **%40**; `%50 Unstruct` → Valid 87.5%, PPL 1.205; `4:8` → Valid 70.8%, PPL 1.230; `2:4` → Valid 50.0%, PPL 1.329.
- **CrystaLLM-Large (~200M):** Dense Test Valid `95.8%` (PPL `1.135`). ≤5 puan kayıpla güvenli unstructured sınır **%50**; `%50 Unstruct` → Valid 91.7%, PPL 1.174; `4:8` → Valid 91.7%, PPL 1.206; `2:4` → Valid 79.2%, PPL 1.253.

![Small vs Large Genel Bakış](summary_dashboard.png)

## 2. Small (~25M) vs. Large (~200M) Karşılaştırma Tablosu

| Yapılandırma | Small PPL ↓ | Large PPL ↓ | Small Test Valid ↑ | Large Test Valid ↑ | Small CSP Match ↑ | Large CSP Match ↑ | Small OOD Valid ↑ | Large OOD Valid ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (%0) | 1.180 | 1.135 | 95.8% | 95.8% | 12.5% | 12.5% | 25.0% | 43.8% |
| Unstruct %10 | 1.180 | 1.135 | 95.8% | 95.8% | 12.5% | 12.5% | 25.0% | 43.8% |
| Unstruct %20 | 1.181 | 1.135 | 100.0% | 100.0% | 12.5% | 12.5% | 37.5% | 43.8% |
| Unstruct %30 | 1.185 | 1.138 | 87.5% | 95.8% | 12.5% | 12.5% | 43.8% | 37.5% |
| Unstruct %40 | 1.191 | 1.146 | 95.8% | 95.8% | 12.5% | 12.5% | 31.2% | 25.0% |
| Unstruct %50 | 1.205 | 1.174 | 87.5% | 91.7% | 12.5% | 12.5% | 18.8% | 18.8% |
| Unstruct %60 | 1.287 | 1.257 | 70.8% | 79.2% | 8.3% | 12.5% | 0.0% | 18.8% |
| Unstruct %70 | 8.632 | 3.594 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Structured 4:8 (%50) | 1.230 | 1.206 | 70.8% | 91.7% | 12.5% | 12.5% | 0.0% | 25.0% |
| Structured 2:4 (%50) | 1.329 | 1.253 | 50.0% | 79.2% | 4.2% | 12.5% | 0.0% | 12.5% |

## 3. Kırılma Noktası Özeti ve Net Uygulama Önerisi

- **Unstructured kırılma eşiği:** Her iki modelde de **`%0–%40`** aralığı neredeyse kayıpsızdır (`%95.8–%100` Test Valid); **`%50`** güvenli çalışma sınırıdır (Small `%87.5`, Large `%91.7` Test Valid; her ikisinde `%12.5` CSP Match korunur). **`%60`** belirgin bozulma başlangıcı, **`%70`** ise tam faz geçişi / çöküş noktasıdır (`%0` Valid).
- **Ölçek etkisi ve donanım dostu N:M (`4:8`, `2:4`) önerisi:** `25M` parametreli **Small** model tek atışta (fine-tuning olmadan) `2:4` structured budamada ciddi stokiyometri/koordinat kaybı yaşarken (`%50.0` Valid, OOD `%0`), `200M` parametreli **Large** model **`4:8` budamada `%91.7` Test Valid (`%25.0` OOD Valid)** ve **`2:4` Tensor Core budamada `%79.2` Test Valid (`%12.5` CSP Match)** korur. **Öneri:** İnce ayarsız (one-shot) üretimde Small için en fazla `%40–%50` unstructured, Large için ise doğrudan donanım hızlandırmalı **`4:8` (veya kısa sparse fine-tuning ile `2:4`)** kullanılmalıdır.

## 4. Sonraya Bırakılan Takip Çalışmaları (Hatırlatma)

1. **Yöntem kıyaslamaları:** Output-bazlı Wanda ile `per-layer` Wanda ve `Magnitude` (per-layer / per-output) budamanın aynı gridde kıyaslanması.
2. **Structured fine-tuning:** `4:8` ve `2:4` structured budama sonrası gradyan maskeli (`SparseTrainer`) kısa ince ayar ile geçerlilik/match-rate toparlanmasının ölçülmesi.
