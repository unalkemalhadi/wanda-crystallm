# wanda-crystallm

**CrystaLLM-Small (~25M)** ve **CrystaLLM-Large (~200M)** kristal yapı üretim modelleri üzerinde ağırlık güncellemesiz, satır/çıktı-bazlı (**output-based / row-wise**) **Wanda** ([Sun et al., 2023](https://arxiv.org/abs/2306.11695); `locuslab/wanda`) budama ve kristalografik benchmark paketi.

## Öne Çıkan Özellikler
- **Birebir `locuslab/wanda` Uyarlaması (`src/wanda.py`):** Yalnızca Transformer bloklarındaki `nn.Linear` katmanlarını (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`) satır bazında (`dim=-1`) budar; `wte`, `wpe`, `ln_*` ve weight-tied `lm_head` katmanlarını yoğun bırakır. `PAD` token'ları `float64` aktivasyon biriktiricisinden kesin olarak dışlanır.
- **Sıfır Veri Sızıntılı Tabakalı Kalibrasyon (`src/calibration.py`):** `cifs_v1_train` üzerinden *(element sayısı × kristal sistemi × token uzunluğu)* tabakalı örnekleme ve Mod 1 (`individual`) vs. Mod 2 (`packed`) ablasyonu.
- **Kapsamlı Kristalografik Değerlendirme (`src/benchmarks.py`):**
  - Held-out Test Perplexity + token kategorisi kırılımı (`Rakam`, `Atom`, `CIF Anahtar Kelime`, `Uzay Grubu`).
  - CrystaLLM makale geçerlilik kriterleri (`sensible`, `parseable`, formül, Wyckoff çokluğu, uzay grubu, `CrystalNN` bağ uzunluğu makullüğü).
  - Modern CSP metrikleri (`CDVAE` yapısal geçerlilik, `StructureMatcher` CSP Match Rate & RMSD, hücre hacmi tutarlılığı, yoğunluk Wasserstein mesafesi) — hem held-out Test CSP hem OOD `challenge_set_v1` üzerinde.

## Raporlar ve Sonuçlar
Deney sonuçları ve görseller `results/` dizinindedir:
- [`results/SUMMARY_REPORT.md`](results/SUMMARY_REPORT.md) — Tek bakışta yönetici özeti, Small vs. Large yan yana tablo ve uygulama önerisi.
- [`results/DETAILED_REPORT.md`](results/DETAILED_REPORT.md) — Kalibrasyon ablasyonu, katman bazlı seyreklik doğrulaması, tüm alt metrikler ve hata modu analizleri.
- `results/summary_dashboard.png` & `results/token_category_losses.png` — Karşılaştırma grafikleri.

## Yeniden Çalıştırma
```bash
# 1. Kalibrasyon Modu & Seed Ablasyonu (Small + Large)
python run_calibration_ablation.py --models small large --threads 10

# 2. 10 Noktalı Ana Wanda Taraması (%0, %10-%70 Unstructured, 4:8, 2:4)
python run_experiments.py --model small --cal-mode packed --n-cal 512 --threads 10 --resume
python run_experiments.py --model large --cal-mode packed --n-cal 256 --threads 10 --resume

# 3. Rapor ve Grafik Üretimi
python generate_reports.py
```
