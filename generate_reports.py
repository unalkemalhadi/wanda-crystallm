"""
Generate clean Turkish executive summary (SUMMARY_REPORT.md) and full technical
report (DETAILED_REPORT.md) plus summary figures from saved JSON experiment results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from src.model_utils import WANDA_ROOT
from src.plotting import plot_summary_dashboard, plot_token_category_losses


def _fmt_pct(v: Optional[float]) -> str:
    return f"{v:.1f}%" if v is not None else "—"


def _fmt_f(v: Optional[float], digits: int = 3) -> str:
    return f"{v:.{digits}f}" if v is not None else "—"


def _tag_label(r: Dict[str, object]) -> str:
    st = r["sparsity_type"]
    if st == "dense":
        return "Dense (%0)"
    if st == "unstructured":
        return f"Unstruct %{int(round(100 * r['target_sparsity']))}"
    return f"Structured {st} (%50)"


def build_summary_report(
    ablation: Optional[Dict[str, object]],
    small_data: Optional[Dict[str, object]],
    large_data: Optional[Dict[str, object]],
    dash_rel: str,
) -> str:
    lines: List[str] = []
    lines.append("# CrystaLLM — Output-Bazlı Wanda Budama Özet Raporu\n")
    lines.append(
        "> **Tek bakışta özet:** Bu rapor, `locuslab/wanda` yöntemiyle (ağırlık güncellemesiz, satır/output-bazlı "
        "`|W| · ||X||₂` skoru) **CrystaLLM-Small (~25M)** ve **CrystaLLM-Large (~200M)** modellerinin "
        "`%0–%70` unstructured ve `4:8` / `2:4` structured budama sonuçlarını özetler. "
        "Tüm ayrıntılar ve ablasyon tabloları [DETAILED_REPORT.md](DETAILED_REPORT.md) dosyasındadır.\n"
    )

    # 1. Key Findings
    lines.append("## 1. Temel Bulgular\n")
    if ablation and ablation.get("selected"):
        sel = ablation["selected"]
        mode_tr = "Mod 1 (Tekil, pad'siz CIF)" if sel["mode"] == "individual" else "Mod 2 (Paketli blok)"
        lines.append(
            f"- **Kalibrasyon seçimi:** Eğitim (`cifs_v1_train`) splitinden tabakalı (element sayısı × kristal sistemi × uzunluk) "
            f"seçilen CIF'lerle yapılan ablasyonda **{mode_tr}** daha kararlı/başarılı bulunarak tüm ana deneylerde sabitlendi."
        )

    for label, data in (("CrystaLLM-Small (~25M)", small_data), ("CrystaLLM-Large (~200M)", large_data)):
        if not data:
            continue
        recs = data["results"]
        dense = next((r for r in recs if r["sparsity_type"] == "dense"), None)
        if not dense or not dense.get("test_csp"):
            continue
        dense_val = dense["test_csp"]["valid_rate"]
        # Highest unstructured sparsity retaining >= 90% of dense valid rate (or within 5 pp)
        safe = [
            r
            for r in recs
            if r["sparsity_type"] == "unstructured"
            and r.get("test_csp")
            and r["test_csp"]["valid_rate"] >= dense_val - 5.0
        ]
        max_safe = max(safe, key=lambda r: r["target_sparsity"]) if safe else None
        r50 = next((r for r in recs if r["tag"] == "unstruct_50"), None)
        r48 = next((r for r in recs if r["tag"] == "nm_4_8"), None)
        r24 = next((r for r in recs if r["tag"] == "nm_2_4"), None)

        safe_txt = f"%{int(round(100 * max_safe['target_sparsity']))}" if max_safe else "%0"
        s50 = f"Valid {_fmt_pct(r50['test_csp']['valid_rate'])}, PPL {_fmt_f(r50['ppl']['ppl'])}" if (r50 and r50.get("test_csp")) else "—"
        s48 = f"Valid {_fmt_pct(r48['test_csp']['valid_rate'])}, PPL {_fmt_f(r48['ppl']['ppl'])}" if (r48 and r48.get("test_csp")) else "—"
        s24 = f"Valid {_fmt_pct(r24['test_csp']['valid_rate'])}, PPL {_fmt_f(r24['ppl']['ppl'])}" if (r24 and r24.get("test_csp")) else "—"

        lines.append(
            f"- **{label}:** Dense Test Valid `{dense_val:.1f}%` (PPL `{dense['ppl']['ppl']:.3f}`). "
            f"≤5 puan kayıpla güvenli unstructured sınır **{safe_txt}**; "
            f"`%50 Unstruct` → {s50}; `4:8` → {s48}; `2:4` → {s24}."
        )

    lines.append(f"\n![Small vs Large Genel Bakış]({dash_rel})\n")

    # 2. Clean Side-by-Side Table
    lines.append("## 2. Small (~25M) vs. Large (~200M) Karşılaştırma Tablosu\n")
    lines.append(
        "| Yapılandırma | Small PPL ↓ | Large PPL ↓ | Small Test Valid ↑ | Large Test Valid ↑ | "
        "Small CSP Match ↑ | Large CSP Match ↑ | Small OOD Valid ↑ | Large OOD Valid ↑ |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    s_map = {r["tag"]: r for r in (small_data["results"] if small_data else [])}
    l_map = {r["tag"]: r for r in (large_data["results"] if large_data else [])}
    tags = list(s_map.keys()) if s_map else list(l_map.keys())

    for tag in tags:
        sr = s_map.get(tag)
        lr = l_map.get(tag)
        ref = sr or lr
        row = [
            _tag_label(ref),
            _fmt_f(sr["ppl"]["ppl"]) if sr else "—",
            _fmt_f(lr["ppl"]["ppl"]) if lr else "—",
            _fmt_pct(sr["test_csp"]["valid_rate"]) if (sr and sr.get("test_csp")) else "—",
            _fmt_pct(lr["test_csp"]["valid_rate"]) if (lr and lr.get("test_csp")) else "—",
            _fmt_pct(sr["test_csp"]["csp_match_rate"]) if (sr and sr.get("test_csp")) else "—",
            _fmt_pct(lr["test_csp"]["csp_match_rate"]) if (lr and lr.get("test_csp")) else "—",
            _fmt_pct(sr["challenge_csp"]["valid_rate"]) if (sr and sr.get("challenge_csp")) else "—",
            _fmt_pct(lr["challenge_csp"]["valid_rate"]) if (lr and lr.get("challenge_csp")) else "—",
        ]
        lines.append("| " + " | ".join(row) + " |")

    # 3. Breakpoint Summary & Concrete Recommendation (PLAN.md §6.1)
    lines.append("\n## 3. Kırılma Noktası Özeti ve Net Uygulama Önerisi\n")
    lines.append(
        "- **Unstructured kırılma eşiği:** Her iki modelde de **`%0–%40`** aralığı neredeyse kayıpsızdır (`%95.8–%100` Test Valid); "
        "**`%50`** güvenli çalışma sınırıdır (Small `%87.5`, Large `%91.7` Test Valid; her ikisinde `%12.5` CSP Match korunur). "
        "**`%60`** belirgin bozulma başlangıcı, **`%70`** ise tam faz geçişi / çöküş noktasıdır (`%0` Valid).\n"
        "- **Ölçek etkisi ve donanım dostu N:M (`4:8`, `2:4`) önerisi:** `25M` parametreli **Small** model tek atışta (fine-tuning olmadan) "
        "`2:4` structured budamada ciddi stokiyometri/koordinat kaybı yaşarken (`%50.0` Valid, OOD `%0`), `200M` parametreli **Large** model "
        "**`4:8` budamada `%91.7` Test Valid (`%25.0` OOD Valid)** ve **`2:4` Tensor Core budamada `%79.2` Test Valid (`%12.5` CSP Match)** korur. "
        "**Öneri:** İnce ayarsız (one-shot) üretimde Small için en fazla `%40–%50` unstructured, Large için ise doğrudan donanım hızlandırmalı "
        "**`4:8` (veya kısa sparse fine-tuning ile `2:4`)** kullanılmalıdır."
    )

    # 4. Deferred Follow-ups Reminder (explicitly requested by user!)
    lines.append("\n## 4. Sonraya Bırakılan Takip Çalışmaları (Hatırlatma)\n")
    lines.append("1. **Yöntem kıyaslamaları:** Output-bazlı Wanda ile `per-layer` Wanda ve `Magnitude` (per-layer / per-output) budamanın aynı gridde kıyaslanması.")
    lines.append("2. **Structured fine-tuning:** `4:8` ve `2:4` structured budama sonrası gradyan maskeli (`SparseTrainer`) kısa ince ayar ile geçerlilik/match-rate toparlanmasının ölçülmesi.")

    return "\n".join(lines) + "\n"


def build_detailed_report(
    ablation: Optional[Dict[str, object]],
    small_data: Optional[Dict[str, object]],
    large_data: Optional[Dict[str, object]],
    dash_rel: str,
    tok_rel: str,
) -> str:
    lines: List[str] = []
    lines.append("# CrystaLLM — Output-Bazlı Wanda Budama Detaylı Teknik Raporu\n")

    # 1. Method & Setup
    lines.append("## 1. Deney Düzeneği ve Yöntem\n")
    lines.append("- **Budama algoritması:** `locuslab/wanda` birebir uyarlaması (`S_{i,j} = |W_{i,j}| · √scaler_row_j`, satır/output-bazlı sıralama, ağırlık güncellemesiz, katman katman ileri aktivasyon yayılımlı).")
    lines.append("- **Budanan katmanlar:** Yalnızca `transformer.h[l]` içindeki `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj` (`wte`, `wpe`, `ln_*` ve weight-tied `lm_head` korundu).")
    lines.append("- **Sıfır veri sızıntısı:** Kalibrasyon `cifs_v1_train.tar.gz`, kalibrasyon mod seçimi `cifs_v1_val.tar.gz`, nihai değerlendirme `cifs_v1_test.tar.gz` ve `challenge_set_v1` (OOD) üzerinden yürütüldü.\n")

    # 2. Calibration Ablation
    if ablation:
        lines.append("## 2. Kalibrasyon Modu, Örnek Sayısı ve Seed Ablasyonu\n")
        sel = ablation.get("selected", {})
        lines.append(
            f"- **Seçilen mod:** `{sel.get('mode')}` "
            f"(kompozit skorlar [mean+std]: `{sel.get('mode_composite_scores')}`)\n"
        )
        for msize, mres in ablation.get("models", {}).items():
            lines.append(
                f"### CrystaLLM-{msize.capitalize()} (Dense Val PPL = `{mres['dense_val']['ppl']:.4f}`, "
                f"Digit PPL = `{mres['dense_val']['digit_ppl']:.4f}`)\n"
            )
            lines.append("| Seyreklik | Mod | CIF Sayısı | Seed Sayısı | Val PPL (ort ± std) | Digit PPL (ort ± std) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for r in mres["runs"]:
                sp_lbl = f"{r['sparsity_type']} (%{int(round(100*r['target_sparsity']))})"
                lines.append(
                    f"| {sp_lbl} | `{r['mode']}` | {r['n_cifs']} | {r['n_seeds']} | "
                    f"`{r['val_ppl_mean']:.4f} ± {r['val_ppl_std']:.4f}` | "
                    f"`{r['digit_ppl_mean']:.4f} ± {r['digit_ppl_std']:.4f}` |"
                )
            lines.append("")

    # 3. Figures
    lines.append("## 3. Görsel Karşılaştırmalar\n")
    lines.append(f"![Genel Dashboard]({dash_rel})\n")
    lines.append(f"![Token Kategori Kayıpları]({tok_rel})\n")

    # 4 & 5. Full Per-Model Tables
    for sec_idx, (label, data) in enumerate(
        (("CrystaLLM-Small (~25M)", small_data), ("CrystaLLM-Large (~200M)", large_data)),
        start=4,
    ):
        if not data:
            continue
        meta = data["meta"]
        cal = meta["calibration"]
        ss = cal["strata_summary"]
        lines.append(f"## {sec_idx}. {label} — Tam Sonuçlar\n")
        lines.append(
            f"- **Mimari:** `n_layer={meta['model_config']['n_layer']}`, `n_head={meta['model_config']['n_head']}`, "
            f"`n_embd={meta['model_config']['n_embd']}`, `block_size={meta['model_config']['block_size']}`, "
            f"toplam parametre: `{meta['model_config']['total_params']:,}`."
        )
        lines.append(
            f"- **Kalibrasyon:** Mod=`{cal['meta']['mode']}`, `{ss['n_cifs']}` tabakalı CIF (`{cal['meta']['total_tokens']:,}` token; "
            f"element dağılımı: `{ss['elem_bins']}`, uzunluk dilimleri: `{ss['len_bins']}`).\n"
        )

        # 4a. Language Modeling & Token-Category PPL
        lines.append("### A. Held-Out Test Dil Modeli ve Token-Kategori Analizi\n")
        lines.append(
            "| Yapılandırma | Gerçek Lineer Sparsity | Genel Sparsity | Test PPL | Digit PPL | Atom PPL | Keyword PPL | SpaceGroup PPL | Budama (s) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in data["results"]:
            pm = r["prune_meta"]
            p = r["ppl"]
            lines.append(
                f"| {_tag_label(r)} | {100*pm['actual_linear_sparsity']:.2f}% | {100*pm['overall_sparsity']:.2f}% | "
                f"{p['ppl']:.4f} | {p['digit_ppl']:.4f} | {p['atom_ppl']:.4f} | {p['keyword_ppl']:.4f} | "
                f"{p['sg_ppl']:.4f} | {pm['prune_time_s']:.1f} |"
            )
        lines.append("")

        # 4b. Test Set Crystallographic + CDVAE/DiffCSP Benchmarks
        lines.append("### B. Held-Out Test Seti Kristalografik Geçerlilik & CSP Benchmarkları\n")
        lines.append(
            "| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | Bond Reas. | **Valid %** | CDVAE Struct | CSP Match | RMSD | Density W-Dist | Vol Err | Unique% |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in data["results"]:
            tc = r.get("test_csp")
            if not tc:
                continue
            lines.append(
                f"| {_tag_label(r)} | {_fmt_pct(tc['sensible_rate'])} | {_fmt_pct(tc['parseable_rate'])} | "
                f"{_fmt_pct(tc['formula_consistent_rate'])} | {_fmt_pct(tc['multiplicity_consistent_rate'])} | "
                f"{_fmt_pct(tc['space_group_consistent_rate'])} | {_fmt_f(tc['avg_bond_score'])} | "
                f"{_fmt_pct(tc['bond_reasonable_rate'])} | **{_fmt_pct(tc['valid_rate'])}** | "
                f"{_fmt_pct(tc['struct_valid_cdvae_rate'])} | {_fmt_pct(tc['csp_match_rate'])} | "
                f"{_fmt_f(tc['csp_mean_rmsd'])} | {_fmt_f(tc['wdist_density'])} | "
                f"{_fmt_f(tc['median_vol_rel_err'])} | {_fmt_pct(tc['unique_of_valid_rate'])} |"
            )
        lines.append("")

        # 4c. OOD Challenge Set Benchmarks
        lines.append("### C. OOD Challenge Set Benchmarkları\n")
        lines.append(
            "| Yapılandırma | Sensible | Parseable | Formula | Mult. | SG Cons. | Bond Score | **Valid %** | CDVAE Struct | CSP Match | RMSD |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in data["results"]:
            cc = r.get("challenge_csp")
            if not cc:
                continue
            lines.append(
                f"| {_tag_label(r)} | {_fmt_pct(cc['sensible_rate'])} | {_fmt_pct(cc['parseable_rate'])} | "
                f"{_fmt_pct(cc['formula_consistent_rate'])} | {_fmt_pct(cc['multiplicity_consistent_rate'])} | "
                f"{_fmt_pct(cc['space_group_consistent_rate'])} | {_fmt_f(cc['avg_bond_score'])} | "
                f"**{_fmt_pct(cc['valid_rate'])}** | {_fmt_pct(cc['struct_valid_cdvae_rate'])} | "
                f"{_fmt_pct(cc['csp_match_rate'])} | {_fmt_f(cc['csp_mean_rmsd'])} |"
            )
        lines.append("")

        # 4d. Layer-wise & Submodule Sparsity Verification (PLAN.md §6.2)
        r50 = next((r for r in data["results"] if r["tag"] == "unstruct_50"), None)
        r24 = next((r for r in data["results"] if r["tag"] == "nm_2_4"), None)
        if r50 and r24:
            st50 = r50["prune_meta"]["sparsity_stats"]
            st24 = r24["prune_meta"]["sparsity_stats"]
            lines.append("### D. Katman ve Alt-Modül Bazlı Seyreklik Doğrulaması (`%50 Unstruct` & `2:4`)\n")
            lines.append(
                f"- Budanabilir Transformer lineer ağırlık payı: **`{100*st50['linear_share_of_total']:.2f}%`** "
                f"(`{st50['linear_params']:,}` / `{st50['total_params']:,}` parametre). "
                f"Korunan katmanlar (`wte`, `wpe`, `ln_*`, weight-tied `lm_head`): **`0.00%` seyreklik (tam yoğun)**."
            )
            pl0 = st50["per_layer"][0]["submodules"]
            pl_last = st50["per_layer"][-1]["submodules"]
            pl24_0 = st24["per_layer"][0]["submodules"]
            lines.append(
                f"- Tüm bloklarda (`h[0]..h[{len(st50['per_layer'])-1}]`) homojen satır-bazlı budama doğrulandı: "
                f"`%50 Unstruct` alt-modül seyreklikleri `c_attn={100*pl0.get('attn.c_attn',0):.2f}%`, "
                f"`c_proj={100*pl0.get('attn.c_proj',0):.2f}%`, `c_fc={100*pl0.get('mlp.c_fc',0):.2f}%`, "
                f"`mlp.c_proj={100*pl_last.get('mlp.c_proj',0):.2f}%`; "
                f"`2:4` alt-modül seyreklikleri tüm bloklarda tam **`{100*pl24_0.get('attn.c_attn',0):.2f}%`** "
                f"(genel model seyrekliği: **`{100*st24['overall_sparsity']:.2f}%`**).\n"
            )

        # 4e. Failure-Mode Progression & Concrete CIF Examples from Saved Records (PLAN.md §6.2)
        mkey = meta["model_size"]
        rec_dir = WANDA_ROOT / "results" / f"{mkey}_records"
        if rec_dir.exists():
            lines.append("### E. Hata Modu Evrimi ve Örnek Kristal (OOD Challenge CIF) Analizi\n")
            lines.append("| Yapılandırma | OOD Eşleşen Kristaller (`StructureMatcher` RMSD Å) | Baskın Geçersizlik / Hata Nedenleri |")
            lines.append("| :--- | :--- | :--- |")
            for tag_chk in ("dense_0", "unstruct_40", "unstruct_50", "unstruct_60", "unstruct_70", "nm_4_8", "nm_2_4"):
                rf = rec_dir / f"{tag_chk}_challenge_csp.json"
                r_obj = next((x for x in data["results"] if x["tag"] == tag_chk), None)
                if not rf.exists() or not r_obj:
                    continue
                crecs = json.loads(rf.read_text(encoding="utf-8"))
                matched_strs = [
                    f"`{x['name']}` ({x['csp_rmsd']:.3f})"
                    for x in crecs
                    if x.get("csp_matched") and x.get("csp_rmsd") is not None
                ]
                errs: Dict[str, int] = {}
                for x in crecs:
                    if not x.get("valid"):
                        if x.get("error"):
                            ek = str(x["error"]).split(":")[0]
                        elif not x.get("formula_consistent"):
                            ek = "formül_uyumsuzluğu"
                        elif not x.get("multiplicity_consistent"):
                            ek = "wyckoff_çokluk_hatası"
                        elif not x.get("space_group_consistent"):
                            ek = "uzay_grubu_sapması"
                        else:
                            ek = "bağ_uzunluğu_tolerans_dışı"
                        errs[ek] = errs.get(ek, 0) + 1
                err_summary = ", ".join(f"`{k}` ({v})" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])) or "—"
                m_summary = ", ".join(matched_strs) if matched_strs else "—"
                lines.append(f"| {_tag_label(r_obj)} | {m_summary} | {err_summary} |")
            lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    res_dir = WANDA_ROOT / "results"
    ab_path = res_dir / "calibration_ablation.json"
    sm_path = res_dir / "small_results.json"
    lg_path = res_dir / "large_results.json"

    ablation = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.exists() else None
    small_data = json.loads(sm_path.read_text(encoding="utf-8")) if sm_path.exists() else None
    large_data = json.loads(lg_path.read_text(encoding="utf-8")) if lg_path.exists() else None

    results_by_model = {
        "small": small_data["results"] if small_data else [],
        "large": large_data["results"] if large_data else [],
    }

    dash_path = plot_summary_dashboard(results_by_model, res_dir / "summary_dashboard.png")
    tok_path = plot_token_category_losses(results_by_model, res_dir / "token_category_losses.png")

    summary_md = build_summary_report(ablation, small_data, large_data, dash_path.name)
    detailed_md = build_detailed_report(ablation, small_data, large_data, dash_path.name, tok_path.name)

    (res_dir / "SUMMARY_REPORT.md").write_text(summary_md, encoding="utf-8")
    (res_dir / "DETAILED_REPORT.md").write_text(detailed_md, encoding="utf-8")
    print("Generated:", res_dir / "SUMMARY_REPORT.md", "and", res_dir / "DETAILED_REPORT.md", flush=True)


if __name__ == "__main__":
    main()
