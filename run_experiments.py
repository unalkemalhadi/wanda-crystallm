"""
Main Experiment Runner for CrystaLLM Output-Based Wanda Pruning (Small & Large):
Sweeps 10 sparsity configurations per model:
  - Dense baseline (0%)
  - Unstructured: 10%, 20%, 30%, 40%, 50%, 60%, 70%
  - Structured N:M: 4:8 (50%), 2:4 (50%)

Uses cached activation scaler_row (collected once on stratified TRAIN CIFs with exact
masked right-padded causal batching, zero PAD contamination, zero test leakage) and
evaluates every configuration on:
  1. Held-out Test PPL + token-category loss breakdown (All, Digits, Atoms, Keywords, SG)
  2. Held-out Test CSP generation + CrystaLLM validity + CDVAE/DiffCSP Match Rate & RMSD + Density W-dist
  3. OOD Challenge Set generation + CrystaLLM validity + Match Rate & RMSD

Saves incrementally after every configuration so progress is crash-safe and resumable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from src.benchmarks import (
    evaluate_csp_benchmark,
    evaluate_ppl_suite,
    load_challenge_csp_prompts,
    load_test_cifs_for_eval,
)
from src.calibration import (
    build_calibration_tensors,
    load_or_build_cif_pool,
    stratified_sample_cifs,
)
from src.model_utils import (
    WANDA_ROOT,
    load_crystallm,
    resolve_checkpoint_path,
    resolve_data_paths,
    verify_batched_kv_equivalence,
)
from src.wanda import collect_wanda_stats_cached, prune_crystallm_wanda_from_cache

DEFAULT_SWEEP: List[Tuple[str, float, str]] = [
    ("dense", 0.00, "dense_0"),
    ("unstructured", 0.10, "unstruct_10"),
    ("unstructured", 0.20, "unstruct_20"),
    ("unstructured", 0.30, "unstruct_30"),
    ("unstructured", 0.40, "unstruct_40"),
    ("unstructured", 0.50, "unstruct_50"),
    ("unstructured", 0.60, "unstruct_60"),
    ("unstructured", 0.70, "unstruct_70"),
    ("4:8", 0.50, "nm_4_8"),
    ("2:4", 0.50, "nm_2_4"),
]


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def _print_compact_table(model_size: str, records: List[Dict[str, object]]) -> None:
    print(f"\n=== CrystaLLM-{model_size.upper()} Output-Based Wanda Results ===", flush=True)
    hdr = (
        f"{'Config':<13} {'LinSp%':>7} {'TestPPL':>8} {'DigPPL':>8} "
        f"{'T-Valid%':>9} {'T-SG%':>7} {'T-Match%':>9} {'OOD-Val%':>9} {'s/CIF':>7}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in records:
        sp = 100.0 * r["prune_meta"]["actual_linear_sparsity"]
        ppl = r["ppl"]["ppl"]
        dppl = r["ppl"]["digit_ppl"]
        tc = r.get("test_csp") or {}
        cc = r.get("challenge_csp") or {}
        t_val = f"{tc['valid_rate']:.1f}%" if "valid_rate" in tc else "-"
        t_sg = f"{tc['space_group_consistent_rate']:.1f}%" if "space_group_consistent_rate" in tc else "-"
        t_mt = f"{tc['csp_match_rate']:.1f}%" if tc.get("csp_match_rate") is not None else "-"
        c_val = f"{cc['valid_rate']:.1f}%" if "valid_rate" in cc else "-"
        spd = f"{tc['avg_sec_per_cif']:.2f}" if "avg_sec_per_cif" in tc else "-"
        print(
            f"{r['tag']:<13} {sp:>6.2f}% {ppl:>8.3f} {dppl:>8.3f} "
            f"{t_val:>9} {t_sg:>7} {t_mt:>9} {c_val:>9} {spd:>7}",
            flush=True,
        )
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CrystaLLM Output-Based Wanda Sparsity Sweep.")
    parser.add_argument("--model", required=True, choices=["small", "large"])
    parser.add_argument("--cal-mode", default="individual", choices=["individual", "packed"])
    parser.add_argument("--n-cal", type=int, default=256)
    parser.add_argument("--cal-seed", type=int, default=0)
    parser.add_argument("--pool-size", type=int, default=6000)
    parser.add_argument("--n-ppl", type=int, default=200)
    parser.add_argument("--n-test-csp", type=int, default=24)
    parser.add_argument("--n-challenge-csp", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=650)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--gen-seed", type=int, default=1337)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ppl-only", action="store_true", help="Only run pruning + Test PPL.")
    parser.add_argument("--resume", action="store_true", help="Skip configs already saved in output JSON.")
    parser.add_argument("--out-dir", type=Path, default=WANDA_ROOT / "results")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    paths = resolve_data_paths()
    ckpt_path = resolve_checkpoint_path(args.model)
    out_json = args.out_dir / f"{args.model}_results.json"
    rec_dir = args.out_dir / f"{args.model}_records"
    cache_dir = args.out_dir / "cal_caches"
    rec_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[run:{args.model}] Loading checkpoint={ckpt_path} | threads={torch.get_num_threads()}",
        flush=True,
    )
    dense_model, tokenizer = load_crystallm(ckpt_path, device="cpu")
    block_size = dense_model.config.block_size
    print(
        f"[run:{args.model}] Config: n_layer={dense_model.config.n_layer}, "
        f"n_head={dense_model.config.n_head}, n_embd={dense_model.config.n_embd}, "
        f"block_size={block_size}, params={dense_model.get_num_params(non_embedding=False):,}",
        flush=True,
    )

    kv_diff = verify_batched_kv_equivalence(dense_model)
    print(f"[run:{args.model}] Batched KV-cache max diff vs GPT.forward = {kv_diff:.2e}", flush=True)
    assert kv_diff < 1e-3, f"Batched KV-cache numerical mismatch: {kv_diff}"

    # 1. Load or build cached Wanda activation statistics (strictly from TRAIN split)
    cal_cache_file = cache_dir / f"{args.model}_{args.cal_mode}_{args.n_cal}_s{args.cal_seed}.pt"
    if cal_cache_file.exists():
        print(f"[run:{args.model}] Reusing calibration cache: {cal_cache_file}", flush=True)
        cached = torch.load(cal_cache_file, map_location="cpu", weights_only=False)
        scaler_dict = cached["scaler_dict"]
        strata_summary = cached["strata_summary"]
        cal_meta = {
            "mode": cached["mode"],
            "n_cifs": cached["n_cifs"],
            "total_tokens": cached["total_tokens"],
            "reused_cache": True,
        }
    else:
        train_pool = load_or_build_cif_pool(
            tar_path=paths["train_tar"],
            cache_path=WANDA_ROOT / "data" / f"train_pool_{args.pool_size}.jsonl.gz",
            tokenizer=tokenizer,
            pool_size=args.pool_size,
            stride=10,
            seed=42,
        )
        cal_cifs, strata_summary = stratified_sample_cifs(
            train_pool, n_samples=args.n_cal, seed=args.cal_seed
        )
        cal_tensors, cal_meta = build_calibration_tensors(
            cal_cifs, block_size=block_size, mode=args.cal_mode
        )
        print(
            f"[run:{args.model}] Collecting Wanda activation cache: mode={args.cal_mode}, "
            f"n_cifs={args.n_cal}, tokens={cal_meta['total_tokens']:,} ...",
            flush=True,
        )
        scaler_dict, cmeta = collect_wanda_stats_cached(dense_model, cal_tensors, batch_size=8)
        cal_meta["collect_time_s"] = cmeta["collect_time_s"]
        torch.save(
            {
                "scaler_dict": scaler_dict,
                "mode": args.cal_mode,
                "n_cifs": args.n_cal,
                "seed": args.cal_seed,
                "total_tokens": int(cal_meta["total_tokens"]),
                "strata_summary": strata_summary,
            },
            cal_cache_file,
        )
        print(f"[run:{args.model}] Saved calibration cache in {cmeta['collect_time_s']:.1f}s", flush=True)

    # 2. Held-out test PPL + test CSP + OOD Challenge Set prompts
    ppl_seqs, test_csp_entries = load_test_cifs_for_eval(
        tar_path=paths["test_tar"],
        tokenizer=tokenizer,
        n_ppl=args.n_ppl,
        n_csp=args.n_test_csp,
    )
    challenge_entries = load_challenge_csp_prompts(
        challenge_dir=paths["challenge_dir"],
        max_compounds=args.n_challenge_csp,
    )
    print(
        f"[run:{args.model}] Eval sets ready: {len(ppl_seqs)} PPL CIFs, "
        f"{len(test_csp_entries)} Test CSP prompts, {len(challenge_entries)} OOD Challenge prompts",
        flush=True,
    )

    existing_by_tag: Dict[str, Dict[str, object]] = {}
    if args.resume and out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for item in prev.get("results", []):
            existing_by_tag[item["tag"]] = item
        print(f"[run:{args.model}] Resuming: found {len(existing_by_tag)} completed configs", flush=True)

    results_list: List[Dict[str, object]] = []
    run_meta = {
        "model_size": args.model,
        "checkpoint": str(ckpt_path),
        "model_config": {
            "n_layer": dense_model.config.n_layer,
            "n_head": dense_model.config.n_head,
            "n_embd": dense_model.config.n_embd,
            "block_size": block_size,
            "vocab_size": dense_model.config.vocab_size,
            "bias": dense_model.config.bias,
            "total_params": dense_model.get_num_params(non_embedding=False),
            "non_emb_params": dense_model.get_num_params(non_embedding=True),
        },
        "calibration": {
            "source": "cifs_v1_train.tar.gz (zero test leakage)",
            "sampling": "stratified (n_elements x crystal_system x token_length)",
            "seed": args.cal_seed,
            "meta": cal_meta,
            "strata_summary": strata_summary,
        },
        "eval_config": {
            "n_ppl_cifs": len(ppl_seqs),
            "n_test_csp": len(test_csp_entries),
            "n_challenge_csp": len(challenge_entries),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "gen_seed": args.gen_seed,
            "batch_size": args.batch_size,
        },
    }

    for sp_type, sp_ratio, tag in DEFAULT_SWEEP:
        if tag in existing_by_tag:
            prev_item = existing_by_tag[tag]
            if args.ppl_only or (prev_item.get("test_csp") is not None and prev_item.get("challenge_csp") is not None):
                print(f"[skip] {args.model}/{tag} already completed.", flush=True)
                results_list.append(prev_item)
                continue

        t_cfg = time.perf_counter()
        print(f"\n--- [{args.model}] Running {tag} ({sp_type}, target={sp_ratio:.0%}) ---", flush=True)
        pruned_model, pmeta = prune_crystallm_wanda_from_cache(
            dense_model=dense_model,
            scaler_dict=scaler_dict,
            sparsity_ratio=sp_ratio,
            sparsity_type=sp_type,
        )
        print(
            f"  Pruned in {pmeta['prune_time_s']:.2f}s | linear_sparsity={100*pmeta['actual_linear_sparsity']:.2f}%",
            flush=True,
        )

        # 1. Held-out Test PPL + token-category loss breakdown
        t_ppl = time.perf_counter()
        ppl_res = evaluate_ppl_suite(
            pruned_model, tokenizer, ppl_seqs, max_seq_len=block_size, batch_size=8
        )
        print(
            f"  Test PPL={ppl_res['ppl']:.4f} | Digit PPL={ppl_res['digit_ppl']:.4f} "
            f"| Atom PPL={ppl_res['atom_ppl']:.4f} | KW PPL={ppl_res['keyword_ppl']:.4f} "
            f"({time.perf_counter()-t_ppl:.1f}s)",
            flush=True,
        )

        test_csp_summary = None
        challenge_csp_summary = None

        if not args.ppl_only:
            # Cap degenerate collapsed generations (PPL > 5) to 400 tokens to avoid runaway nonsense loops
            eff_max_tok = 400 if ppl_res["ppl"] > 5.0 else args.max_new_tokens

            t_g1 = time.perf_counter()
            test_csp_summary, test_csp_records = evaluate_csp_benchmark(
                model=pruned_model,
                tokenizer=tokenizer,
                prompt_entries=test_csp_entries,
                max_new_tokens=eff_max_tok,
                temperature=args.temperature,
                top_k=args.top_k,
                base_seed=args.gen_seed,
                batch_size=args.batch_size,
            )
            _save_json(rec_dir / f"{tag}_test_csp.json", test_csp_records)
            print(
                f"  Test CSP ({len(test_csp_entries)}): Valid={test_csp_summary['valid_rate']:.1f}% "
                f"| SG={test_csp_summary['space_group_consistent_rate']:.1f}% "
                f"| Bond={test_csp_summary['avg_bond_score']:.3f} "
                f"| Match={test_csp_summary['csp_match_rate']:.1f}% "
                f"| {test_csp_summary['avg_sec_per_cif']:.2f}s/CIF ({time.perf_counter()-t_g1:.1f}s)",
                flush=True,
            )

            t_g2 = time.perf_counter()
            challenge_csp_summary, chal_records = evaluate_csp_benchmark(
                model=pruned_model,
                tokenizer=tokenizer,
                prompt_entries=challenge_entries,
                max_new_tokens=eff_max_tok,
                temperature=args.temperature,
                top_k=args.top_k,
                base_seed=args.gen_seed + 10000,
                batch_size=args.batch_size,
            )
            _save_json(rec_dir / f"{tag}_challenge_csp.json", chal_records)
            print(
                f"  OOD Challenge ({len(challenge_entries)}): Valid={challenge_csp_summary['valid_rate']:.1f}% "
                f"| SG={challenge_csp_summary['space_group_consistent_rate']:.1f}% "
                f"| Match={challenge_csp_summary['csp_match_rate']:.1f}% "
                f"({time.perf_counter()-t_g2:.1f}s)",
                flush=True,
            )

        entry = {
            "tag": tag,
            "sparsity_type": sp_type,
            "target_sparsity": float(sp_ratio),
            "prune_meta": pmeta,
            "ppl": ppl_res,
            "test_csp": test_csp_summary,
            "challenge_csp": challenge_csp_summary,
            "total_config_time_s": float(time.perf_counter() - t_cfg),
        }
        results_list.append(entry)
        _save_json(out_json, {"meta": run_meta, "results": results_list})
        _print_compact_table(args.model, results_list)

        del pruned_model

    print(f"\n[done:{args.model}] Saved full results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
