# wanda-crystallm

**CrystaLLM-Small (~25M)** ve **CrystaLLM-Large (~200M)** kristal yapı üretim modelleri üzerinde ağırlık güncellemesiz, satır/çıktı-bazlı (**output-based / row-wise**) **Wanda** ([Sun et al., 2023](https://arxiv.org/abs/2306.11695); `locuslab/wanda`) budama, geniş ölçekli istatistiksel doğrulama ve resmi **MP-20** benchmark paketi (**toplam 34.400 üretilen ve doğrulanan kristal + 4.000 held-out PPL CIF'i**).

## Öne Çıkan Özellikler
- **Birebir `locuslab/wanda` Uyarlaması (`src/wanda.py`):** Yalnızca Transformer bloklarındaki `nn.Linear` katmanlarını (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`) satır bazında (`dim=-1`) budar; `wte`, `wpe`, `ln_*` ve weight-tied `lm_head` katmanlarını yoğun bırakır. `PAD` token'ları `float64` aktivasyon biriktiricisinden kesin olarak dışlanır.
- **Sıfır Veri Sızıntılı İki Ayrı Rejim (4 Tam Model):**
  1. **Veri-Zengini Rejim (`crystallm_v1_small` & `crystallm_v1_large`, 2.05M eğitim CIF'i):** `cifs_v1_test` (`N=1,000` PPL + `N=300` Test CSP) ve **tüm `challenge_set_v1` (`N=70 × 5 = 350` OOD CIF / yapılandırma)** üzerinde değerlendirme (**10.400 kristal**).
  2. **Resmi MP-20 Benchmarkı (`crystallm_mp_20_small` & `crystallm_mp_20_large`, 27.1K eğitim CIF'i):** `CDVAE`, `DiffCSP`, `FlowMM` ve `CrystaLLM` makalesiyle birebir aynı bileşim-tabanlı CSP protokolü (`N=1,000` PPL + `N=500 × 3 = 1,500` MP-20 CIF / yapılandırma; **24.000 kristal**).
- **Tam İstatistiksel & Kristalografik Doğrulama (`src/large_scale_eval.py`):** `SMACT` bileşim geçerliliği, `CDVAE` yapısal geçerliliği, `CrystaLLM` makale geçerliliği (`CrystalNN` bağ uzunluğu, uzay grubu, Wyckoff çokluğu, formül), `StructureMatcher` `MR@1` & `MR@k` + `RMSE`, **%95 Wilson güven aralıkları** ve **çift yönlü eşleştirilmiş McNemar testi**.
- **Apple Silicon `MPS` + Statik KV-Cache + Paralel Doğrulama:** Sıfır tahsisli statik KV-cache, aktif batch sıkıştırma (`src/model_utils.py`) ve 8 çekirdekli paralel doğrulama ile `Small`'da `0.070 sn/CIF` (`5,574 tok/s`).

## Raporlar ve Görseller (`results/`)
- **[`results/LARGE_SCALE_AND_MP20_REPORT.md`](results/LARGE_SCALE_AND_MP20_REPORT.md)** — **Ana Geniş Ölçekli & Resmi MP-20 Raporu** (34.400 kristal, `CDVAE / DiffCSP / FlowMM` kıyaslaması, McNemar testleri, Çift-Rejim Regularization keşfi).
- [`results/SUMMARY_REPORT.md`](results/SUMMARY_REPORT.md) & [`results/DETAILED_REPORT.md`](results/DETAILED_REPORT.md) — İlk 10 noktalı (`%0–%70` + `4:8`/`2:4`) pilot tarama, kalibrasyon ablasyonu ve katman bazlı seyreklik doğrulaması.
- `results/mp20_benchmark_dashboard.png` — Resmi MP-20 `MR@1`, `MR@3`, `RMSE@1` ve Çift-Rejim PPL grafiği.
- `results/large_scale_v1_dashboard.png` — Geniş ölçekli `v1` (`N=300` Test + `70×5` OOD) %95 Wilson GA grafiği.

## Yeniden Çalıştırma
```bash
# 1. Kalibrasyon Modu & Seed Ablasyonu
python run_calibration_ablation.py --models small large --threads 10

# 2. Geniş Ölçekli v1 Doğrulaması (N=1000 PPL, N=300 Test CSP, 70x5 OOD)
python run_large_scale_v1.py --model small --device mps --batch-size 128 --workers 8 --resume
python run_large_scale_v1.py --model large --device mps --batch-size 32 --workers 8 --resume

# 3. Resmi MP-20 Varlıklarını İndirme ve Benchmark (N=1000 PPL, N=500x3 CSP)
python download_assets.py --suite mp20
python download_assets.py --suite mp20_large --data-dir data/mp_20/large
python run_mp20_benchmark.py --model small --device mps --batch-size 128 --n-csp 500 --num-gens 3 --workers 8 --resume
python run_mp20_benchmark.py --model large --device mps --batch-size 48 --n-csp 500 --num-gens 3 --workers 8 --resume

# 4. Rapor ve Grafik Üretimi
python generate_reports.py
python generate_large_scale_reports.py
```
