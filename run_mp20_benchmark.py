"""
Official Zero-Leakage MP-20 CSP Benchmark for CrystaLLM Output-Based Wanda Pruning
(Directly comparable to CDVAE, DiffCSP, DiffCSP++, FlowMM, CrystalFlow, MatterGen):
  - Uses official Zenodo checkpoints trained STRICTLY on mp_20/train
    (crystallm_mp_20_small ~25M and crystallm_mp_20_large ~200M)
  - Calibrates Wanda activation norms strictly from mp_20_train_prep.pkl.gz (stratified, packed)
  - Evaluates composition-only prompts (prompts_mp_20_test.tar.gz) vs mp_20_test_orig.pkl.gz
    using verbatim DiffCSP / CDVAE / CrystaLLM bin/benchmark_metrics.py criteria:
      * SMACT compositional validity & CDVAE structural validity
      * StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3) Match Rate & RMSE at k=1 and k=N
      * Exact 95% Wilson CIs & paired two-sided McNemar test vs Dense
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from src.benchmarks import evaluate_ppl_suite
from src.calibration import build_calibration_tensors, stratified_sample_cifs
from src.large_scale_eval import (
    evaluate_csp_multisample,
    load_mp20_eval_data,
    load_mp20_train_pool,
    mcnemar_exact_test,
)
from src.model_utils import (
    WANDA_ROOT,
    load_crystallm,
    verify_batched_kv_equivalence,
)
from src.wanda import collect_wanda_stats_cached, prune_crystallm_wanda_from_cache

SWEEP_MAP: Dict[str, Tuple[str, float]] = {
    "dense_0": ("dense", 0.00),
    "unstruct_20": ("unstructured", 0.20),
    "unstruct_30": ("unstructured", 0.30),
    "unstruct_40": ("unstructured", 0.40),
    "unstruct_50": ("unstructured", 0.50),
    "unstruct_60": ("unstructured", 0.60),
    "nm_4_8": ("4:8", 0.50),
    "nm_2_4": ("2:4", 0.50),
}

DEFAULT_CONFIGS = [
    "dense_0",
    "unstruct_20",
    "unstruct_30",
    "unstruct_40",
    "unstruct_50",
    "unstruct_60",
    "nm_4_8",
    "nm_2_4",
]


def _resolve_mp20_checkpoint(mp20_dir: Path, model_size: str) -> Path:
    if model_size == "small":
        cands = [
            mp20_dir / "crystallm_mp_20_small" / "ckpt.pt",
            mp20_dir / "cif_model_mp_20_b" / "ckpt.pt",
        ]
    else:
        cands = [
            mp20_dir / "large" / "crystallm_mp_20_large" / "ckpt.pt",
            mp20_dir / "crystallm_mp_20_large" / "ckpt.pt",
        ]
        # Fallback: locate any ckpt.pt inside mp20_dir / "large"
        large_root = mp20_dir / "large"
        if large_root.exists():
            cands.extend(sorted(large_root.rglob("ckpt.pt")))
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"MP-20 '{model_size}' checkpoint not found under {mp20_dir}")


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _print_mp20_table(model_size: str, records: List[Dict[str, object]]) -> None:
    print(f"\n=== OFFICIAL MP-20 CrystaLLM-{model_size.upper()} Wanda Benchmark ===", flush=True)
    hdr = (
        f"{'Config':<12} {'PPL':>6} {'DigPPL':>6} | "
        f"{'Struct%':>7} {'SMACT%':>7} {'Valid%':>7} | "
        f"{'MR@1 (95% CI)':<21} {'RMSD@1':>7} {'p(MR@1)':>7} | "
        f"{'MR@k (95% CI)':<21} {'RMSD@k':>7} {'p(MR@k)':>7}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in records:
        p = r["ppl"]
        c = r["mp20_csp"]
        ci1 = c["csp_match_official_at_1_ci95"]
        cik = c["csp_match_official_at_k_ci95"]
        s1 = f"{c['csp_match_rate_official_at_1']:5.1f}% [{ci1[0]:4.1f},{ci1[1]:4.1f}]"
        sk = f"{c['csp_match_rate_official_at_k']:5.1f}% [{cik[0]:4.1f},{cik[1]:4.1f}]"
        r1 = f"{c['csp_mean_rmsd_official_at_1']:.4f}" if c["csp_mean_rmsd_official_at_1"] is not None else "—"
        rk = f"{c['csp_min_rmsd_official_at_k']:.4f}" if c["csp_min_rmsd_official_at_k"] is not None else "—"
        p1 = r.get("mcnemar_mp20", {}).get("match_official_at_1", {}).get("p_value")
        pk = r.get("mcnemar_mp20", {}).get("match_official_at_k", {}).get("p_value")
        p1_s = f"{p1:.3f}" if p1 is not None else "—"
        pk_s = f"{pk:.3f}" if pk is not None else "—"
        print(
            f"{r['tag']:<12} {p['ppl']:6.3f} {p['digit_ppl']:6.3f} | "
            f"{c['struct_valid_cdvae_rate']:6.1f}% {c['comp_valid_smact_rate']:6.1f}% {c['valid_rate']:6.1f}% | "
            f"{s1:<21} {r1:>7} {p1_s:>7} | "
            f"{sk:<21} {rk:>7} {pk_s:>7}",
            flush=True,
        )
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Official zero-leakage MP-20 Wanda benchmark.")
    parser.add_argument("--model", required=True, choices=["small", "large"])
    parser.add_argument("--mp20-dir", type=Path, default=WANDA_ROOT / "data" / "mp_20")
    parser.add_argument("--cal-mode", default="packed", choices=["individual", "packed"])
    parser.add_argument("--n-cal", type=int, default=None)
    parser.add_argument("--cal-seed", type=int, default=0)
    parser.add_argument("--n-ppl", type=int, default=1000)
    parser.add_argument("--n-csp", type=int, default=500)
    parser.add_argument("--num-gens", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=550)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=WANDA_ROOT / "results")
    args = parser.parse_args()

    n_cal = args.n_cal if args.n_cal is not None else (512 if args.model == "small" else 256)
    torch.set_num_threads(args.threads)

    ckpt_path = _resolve_mp20_checkpoint(args.mp20_dir, args.model)
    out_json = args.out_dir / f"mp20_{args.model}_results.json"
    rec_dir = args.out_dir / f"mp20_{args.model}_records"
    cache_dir = args.out_dir / "cal_caches"
    rec_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[mp20:{args.model}] Loading {ckpt_path} (device={args.device}, bs={args.batch_size}, "
        f"n_csp={args.n_csp}, k={args.num_gens})",
        flush=True,
    )
    dense_model_cpu, tokenizer = load_crystallm(ckpt_path, device="cpu")
    block_size = dense_model_cpu.config.block_size

    # 1. Zero-leakage MP-20 calibration cache (strictly from mp_20_train_prep.pkl.gz)
    cal_cache_file = cache_dir / f"mp20_{args.model}_{args.cal_mode}_{n_cal}_s{args.cal_seed}.pt"
    if cal_cache_file.exists():
        print(f"[mp20:{args.model}] Reusing MP-20 calibration cache: {cal_cache_file}", flush=True)
        cached = torch.load(cal_cache_file, map_location="cpu", weights_only=False)
        scaler_dict = cached["scaler_dict"]
        strata_summary = cached["strata_summary"]
        cal_total_tokens = cached["total_tokens"]
    else:
        train_pool = load_mp20_train_pool(args.mp20_dir, tokenizer, pool_size=6000, seed=42)
        chosen, strata_summary = stratified_sample_cifs(train_pool, n_samples=n_cal, seed=args.cal_seed)
        cal_tensors, cal_meta = build_calibration_tensors(chosen, block_size=block_size, mode=args.cal_mode)
        print(
            f"[mp20:{args.model}] Collecting MP-20 Wanda stats: mode={args.cal_mode}, "
            f"n={n_cal}, tokens={cal_meta['total_tokens']:,} ...",
            flush=True,
        )
        scaler_dict, cmeta = collect_wanda_stats_cached(dense_model_cpu, cal_tensors, batch_size=8)
        cal_total_tokens = int(cal_meta["total_tokens"])
        torch.save(
            {
                "scaler_dict": scaler_dict,
                "mode": args.cal_mode,
                "n_cifs": n_cal,
                "seed": args.cal_seed,
                "total_tokens": cal_total_tokens,
                "strata_summary": strata_summary,
            },
            cal_cache_file,
        )
        print(f"[mp20:{args.model}] Saved {cal_cache_file.name} in {cmeta['collect_time_s']:.1f}s", flush=True)

    # 2. Load MP-20 test PPL & CSP prompts
    ppl_seqs, mp20_csp_entries = load_mp20_eval_data(
        mp20_dir=args.mp20_dir,
        tokenizer=tokenizer,
        n_ppl=args.n_ppl,
        n_csp=args.n_csp,
        seed=42,
    )
    print(
        f"[mp20:{args.model}] Eval data ready: {len(ppl_seqs)} Test PPL CIFs, "
        f"{len(mp20_csp_entries)} composition-only MP-20 CSP prompts (x{args.num_gens} gens = "
        f"{len(mp20_csp_entries)*args.num_gens:,} CIFs/config)",
        flush=True,
    )

    existing_by_tag: Dict[str, Dict[str, object]] = {}
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for item in prev.get("results", []):
            existing_by_tag[item["tag"]] = item
        print(f"[mp20:{args.model}] Resuming with {len(existing_by_tag)} completed configs", flush=True)

    run_meta = {
        "benchmark": "mp_20_official_csp",
        "model_size": args.model,
        "checkpoint": str(ckpt_path),
        "device": args.device,
        "calibration_source": "mp_20_train_prep.pkl.gz (zero test leakage)",
        "cal_mode": args.cal_mode,
        "cal_n_cifs": n_cal,
        "cal_total_tokens": cal_total_tokens,
        "strata_summary": strata_summary,
        "n_ppl": len(ppl_seqs),
        "n_csp": len(mp20_csp_entries),
        "num_gens": args.num_gens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
    }

    results_list: List[Dict[str, object]] = []
    dense_recs: Optional[List[Dict[str, object]]] = None

    def _mcnemar_mp20(base_r, cur_r):
        return {
            "valid_at_1": mcnemar_exact_test(
                [bool(r["pass1"]["valid"]) for r in base_r],
                [bool(r["pass1"]["valid"]) for r in cur_r],
            ),
            "cdvae_valid_at_1": mcnemar_exact_test(
                [bool(r["pass1"]["cdvae_valid"]) for r in base_r],
                [bool(r["pass1"]["cdvae_valid"]) for r in cur_r],
            ),
            "match_official_at_1": mcnemar_exact_test(
                [bool(r["pass1"]["csp_matched_official"]) for r in base_r],
                [bool(r["pass1"]["csp_matched_official"]) for r in cur_r],
            ),
            "match_official_at_k": mcnemar_exact_test(
                [bool(r["passk_matched_official"]) for r in base_r],
                [bool(r["passk_matched_official"]) for r in cur_r],
            ),
        }

    for tag in args.configs:
        sp_type, sp_ratio = SWEEP_MAP[tag]
        rec_file = rec_dir / f"{tag}_mp20_csp.json"

        if tag in existing_by_tag and rec_file.exists():
            print(f"[skip] mp20/{args.model}/{tag} already completed.", flush=True)
            item = existing_by_tag[tag]
            recs = json.loads(rec_file.read_text(encoding="utf-8"))
            if tag == "dense_0":
                dense_recs = recs
            elif dense_recs is not None:
                item["mcnemar_mp20"] = _mcnemar_mp20(dense_recs, recs)
            results_list.append(item)
            continue

        t_cfg = time.perf_counter()
        print(f"\n--- [mp20:{args.model}] Running {tag} ({sp_type}, {sp_ratio:.0%}) ---", flush=True)
        pruned_model, pmeta = prune_crystallm_wanda_from_cache(
            dense_model=dense_model_cpu,
            scaler_dict=scaler_dict,
            sparsity_ratio=sp_ratio,
            sparsity_type=sp_type,
        )
        if args.device != "cpu":
            pruned_model.to(args.device)
            kv_diff = verify_batched_kv_equivalence(pruned_model)
            assert kv_diff < 1e-2, f"KV diff too large on {args.device}: {kv_diff}"

        t0 = time.perf_counter()
        ppl_bs = 4 if args.model == "large" else min(args.batch_size, 16)
        ppl_res = evaluate_ppl_suite(
            pruned_model, tokenizer, ppl_seqs, max_seq_len=block_size, batch_size=ppl_bs
        )
        if args.device == "mps":
            torch.mps.empty_cache()
        print(
            f"  MP-20 Test PPL ({len(ppl_seqs)} CIFs): PPL={ppl_res['ppl']:.4f} | "
            f"Digit={ppl_res['digit_ppl']:.4f} | Atom={ppl_res['atom_ppl']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        eff_max_tok = 350 if ppl_res["ppl"] > 5.0 else args.max_new_tokens
        csp_summary, recs = evaluate_csp_multisample(
            model=pruned_model,
            tokenizer=tokenizer,
            prompt_entries=mp20_csp_entries,
            num_gens=args.num_gens,
            max_new_tokens=eff_max_tok,
            batch_size=args.batch_size,
            num_workers=args.workers,
            base_seed=2026,
            full_checks_on_all=False,
        )
        _save_json(rec_file, recs)
        print(
            f"  MP-20 CSP (N={len(mp20_csp_entries)}, k={args.num_gens}): "
            f"Struct={csp_summary['struct_valid_cdvae_rate']:.1f}% | "
            f"SMACT={csp_summary['comp_valid_smact_rate']:.1f}% | "
            f"CrystaLLM-Valid={csp_summary['valid_rate']:.1f}% | "
            f"MR@1={csp_summary['csp_match_rate_official_at_1']:.1f}% (RMSD={csp_summary['csp_mean_rmsd_official_at_1']}) | "
            f"MR@{args.num_gens}={csp_summary['csp_match_rate_official_at_k']:.1f}% (RMSD={csp_summary['csp_min_rmsd_official_at_k']}) "
            f"(gen={csp_summary['gen_time_s']:.1f}s, val={csp_summary['val_time_s']:.1f}s)",
            flush=True,
        )

        entry: Dict[str, object] = {
            "tag": tag,
            "sparsity_type": sp_type,
            "target_sparsity": float(sp_ratio),
            "prune_meta": {k: v for k, v in pmeta.items() if k != "sparsity_stats"},
            "ppl": ppl_res,
            "mp20_csp": csp_summary,
            "total_config_time_s": float(time.perf_counter() - t_cfg),
        }
        if tag == "dense_0":
            dense_recs = recs
        elif dense_recs is not None:
            entry["mcnemar_mp20"] = _mcnemar_mp20(dense_recs, recs)

        results_list.append(entry)
        _save_json(out_json, {"meta": run_meta, "results": results_list})
        _print_mp20_table(args.model, results_list)

        del pruned_model
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()

    print(f"\n[done:mp20:{args.model}] Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
