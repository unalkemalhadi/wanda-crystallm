# CrystaLLM — Output-Bazlı Wanda Budama Deney Planı

## 1. Kapsam ve Kurallar
- **Çalışma dizini kuralı:** Mevcut hiçbir dosyayı/çalışmayı değiştirme; tüm yeni kod, çıktı ve raporlar yalnızca `Mechinterp/wanda_crystallm/` altında oluşturulacak.
- **Mevcut kurulum kontrolü:** Önce bilgisayarda (özellikle `Mechinterp` ve Python ortamlarında) CrystaLLM reposu, checkpoint'ler ve CIF veri setleri halihazırda mevcut mu kontrol et; yoksa `lantunes/CrystaLLM` + Zenodo (`10642388`) üzerinden `small` ve `large` checkpoint'lerini ve gerekli verileri indirip kur.
- **Modeller:** Hem **small** (`crystallm_v1_small`, ~25M) hem **large** (`crystallm_v1_large`, ~200M) CrystaLLM.

## 2. Budama Yöntemi (Output-Bazlı / Row-Wise Wanda)
- **Referans algoritma:** `locuslab/wanda` (`lib/layerwrapper.py`, `lib/prune.py`), makale [arXiv:2306.11695v3](https://arxiv.org/html/2306.11695v3).
- **Önem skoru:** Her `nn.Linear` katmanı için $S_{i,j} = |W_{i,j}| \cdot \sqrt{\text{scaler\_row}_j}$, burada $\text{scaler\_row}_j$ giriş kanalı $j$'nin kalibrasyon token'ları üzerindeki kareli $\ell_2$ aktivasyon normunun ortalamasıdır.
- **Karşılaştırma granülaritesi:** Her çıkış nöronu (satır, `dim=-1`) bazında sıralama (per-output).
- **Ağırlık güncellemesi:** Yok (one-shot, sıfırlama sonrası katmandan ileri yayılım ile sonraki katmana geçiş).
- **Budanacak katmanlar:** Yalnızca Transformer bloklarındaki doğrusal katmanlar (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`).
- **Korunacak katmanlar:** `wte`, `wpe`, `ln_*` ve `lm_head` (weight-tied).

## 3. Kalibrasyon Verisi Stratejisi
- **Kaynak:** Kesinlikle **train** splitinden (test/benchmark sızıntısı yok).
- **Örnekleme:** **Tabakalı (stratified)** örnekleme (element sayısı / kristal sistemi / CIF uzunluğu dengeli), **256–512 CIF** dosyası.
- **Padding kuralı:** `PAD` token'ları aktivasyon normuna kesinlikle dahil edilmeyecek (`batch_size=1` pad'siz veya maskeli toplama; tekil CIF `> block_size=1024` ise 1024'te kırpılır).
- **Mod karşılaştırması (otomatik seçim):**
  - **Mod 1:** Tekil, pad'siz CIF dosyaları (`0.` pozisyondan başlayarak).
  - **Mod 2:** Paketli `block_size=1024` blokları.
  - Doğrulama (val) PPL ve seed kararlılığı karşılaştırılarak daha kararlı olan mod seçilip tüm ana deneylerde sabitlenecek.

## 4. Seyreklik (Sparsity) Tarama Gridi
Her iki modelde (`small` ve `large`) şu **10 nokta** test edilecek:
- **Referans:** `%0` (Dense)
- **Unstructured (kademeli):** `%10`, `%20`, `%30`, `%40`, `%50`, `%60`, `%70`
- **Structured N:M:** `4:8` (%50), `2:4` (%50)

## 5. Değerlendirme ve Benchmark Planı
1. **Hızlı tarama — Test Perplexity (PPL):** Held-out test CIF'leri üzerinde tüm 10 seyreklik noktasında (`small` + `large`) PPL / Cross-Entropy Loss eğrisi.
2. **Kristalografik Geçerlilik (`evaluate_cifs.py` & standart metrikler):**
   - Parse edilebilirlik / sözdizimi geçerliliği
   - Formül / bileşim tutarlılığı (+ SMACT bileşim geçerliliği)
   - Uzay grubu tutarlılığı (`spglib`)
   - Atom sitesi çokluk (Wyckoff) tutarlılığı
   - Bağ uzunluğu makullüğü (ortalama skor ve makul oran)
   - Genel yapısal geçerlilik oranı
   - Uniqueness & Novelty
3. **CSP / Standart Benchmarklar (mevcut veri ve donanıma göre):**
   - `MP-20` / `Perov-5` / `Carbon-24` / `MPTS-52` (veya mevcut CrystaLLM test promptları) üzerinde `StructureMatcher` Match Rate & RMSE ve uygunsa güncel MLIP/enerji-kararlılık doğrulaması.

## 6. Raporlama Formatı
1. **Özet Rapor (`SUMMARY_REPORT.md`):** Tek bakışta okunabilir, sade karşılaştırma tabloları (`small` ve `large` yan yana), kırılma noktası özeti ve net öneri.
2. **Detaylı Rapor (`DETAILED_REPORT.md`):** Kalibrasyon Mod 1 vs. Mod 2 ve seed ablasyonları, katman bazlı seyreklik doğrulaması, tüm metrik dağılımları ve örnek CIF analizleri.

## 7. Sonraya Bırakılanlar (Kullanıcıya Hatırlatılacak!)
Ana deneyler ve rapor tamamlandığında kullanıcıya şu iki takip çalışmasını hatırlat:
1. **Kıyaslama deneyleri:** `per-layer` Wanda ve `Magnitude` (per-layer / per-output) budama karşılaştırmaları.
2. **Structured fine-tuning:** `4:8` ve `2:4` structured budama sonrasında gradyan maskeli ince ayar (`SparseTrainer` yaklaşımı) ile performans toparlanması.
