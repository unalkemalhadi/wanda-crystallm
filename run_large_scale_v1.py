"""
Large-scale, statistically rigorous evaluation of CrystaLLM-v1 (Small & Large)
Output-Based Wanda pruning with zero test leakage:
  - Test PPL + Token-Category breakdown on N=1,000 held-out cifs_v1_test CIFs (~325K tokens)
  - Held-out Test CSP on N=300 crystals (12.5x larger than initial N=24) with SMACT + CDVAE + CrystaLLM metrics
  - OOD Challenge Set on ALL 70 compounds x k=3 generations (210 OOD CIFs per config, 13x larger than N=16)
  - Exact 95% Wilson Confidence Intervals & exact two-sided paired McNemar tests vs Dense
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from src.benchmarks import (
    evaluate_ppl_suite,
    load_challenge_csp_prompts,
    load_test_cifs_for_eval,
)
from src.large_scale_eval import evaluate_csp_multisample, mcnemar_exact_test
from src.model_utils import (
    WANDA_ROOT,
    load_crystallm,
    resolve_checkpoint_path,
    resolve_data_paths,
    verify_batched_kv_equivalence,
)
from src.wanda import prune_crystallm_wanda_from_cache

SWEEP_MAP: Dict[str, Tuple[str, float]] = {
    "dense_0": ("dense", 0.00),
    "unstruct_10": ("unstructured", 0.10),
    "unstruct_20": ("unstructured", 0.20),
    "unstruct_30": ("unstructured", 0.30),
    "unstruct_40": ("unstructured", 0.40),
    "unstruct_50": ("unstructured", 0.50),
    "unstruct_60": ("unstructured", 0.60),
    "unstruct_70": ("unstructured", 0.70),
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


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _compute_mcnemar_block(
    dense_recs: List[Dict[str, object]],
    cur_recs: List[Dict[str, object]],
) -> Dict[str, object]:
    return {
        "valid_at_1": mcnemar_exact_test(
            [bool(r["pass1"]["valid"]) for r in dense_recs],
            [bool(r["pass1"]["valid"]) for r in cur_recs],
        ),
        "cdvae_valid_at_1": mcnemar_exact_test(
            [bool(r["pass1"]["cdvae_valid"]) for r in dense_recs],
            [bool(r["pass1"]["cdvae_valid"]) for r in cur_recs],
        ),
        "match_at_1": mcnemar_exact_test(
            [bool(r["pass1"]["csp_matched"]) for r in dense_recs],
            [bool(r["pass1"]["csp_matched"]) for r in cur_recs],
        ),
        "match_at_k": mcnemar_exact_test(
            [bool(r["passk_matched"]) for r in dense_recs],
            [bool(r["passk_matched"]) for r in cur_recs],
        ),
    }


def _print_table(model_size: str, records: List[Dict[str, object]]) -> None:
    print(f"\n=== LARGE-SCALE CrystaLLM-v1-{model_size.upper()} Results ===", flush=True)
    hdr = (
        f"{'Config':<12} {'PPL':>6} {'DigPPL':>6} | "
        f"{'T-Valid% (95% CI)':<21} {'T-SMACT%':>8} {'T-Match@1':>9} {'p(Val)':>7} | "
        f"{'OOD-Val@1':>9} {'OOD-M@1':>8} {'OOD-M@k':>8} {'p(OOD)':>7}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in records:
        p = r["ppl"]
        tc = r["test_csp"]
        cc = r["challenge_csp"]
        tci = tc["valid_ci95"]
        t_str = f"{tc['valid_rate']:5.1f}% [{tci[0]:4.1f},{tci[1]:4.1f}]"
        pv = r.get("mcnemar_test", {}).get("valid_at_1", {}).get("p_value")
        po = r.get("mcnemar_challenge", {}).get("match_at_k", {}).get("p_value")
        pv_s = f"{pv:.3f}" if pv is not None else "—"
        po_s = f"{po:.3f}" if po is not None else "—"
        print(
            f"{r['tag']:<12} {p['ppl']:6.3f} {p['digit_ppl']:6.3f} | "
            f"{t_str:<21} {tc['comp_valid_smact_rate']:7.1f}% {tc['csp_match_rate_at_1']:8.1f}% {pv_s:>7} | "
            f"{cc['valid_rate']:8.1f}% {cc['csp_match_rate_at_1']:7.1f}% {cc['csp_match_rate_at_k']:7.1f}% {po_s:>7}",
            flush=True,
        )
    print(flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Large-scale v1 Wanda benchmark with statistical tests.")
    parser.add_argument("--model", required=True, choices=["small", "large"])
    parser.add_argument("--cal-mode", default="packed", choices=["individual", "packed"])
    parser.add_argument("--n-cal", type=int, default=None)
    parser.add_argument("--cal-seed", type=int, default=0)
    parser.add_argument("--n-ppl", type=int, default=1000)
    parser.add_argument("--n-test-csp", type=int, default=300)
    parser.add_argument("--test-gens", type=int, default=1)
    parser.add_argument("--n-challenge-csp", type=int, default=70)
    parser.add_argument("--challenge-gens", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=650)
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

    paths = resolve_data_paths()
    ckpt_path = resolve_checkpoint_path(args.model)
    out_json = args.out_dir / f"large_scale_v1_{args.model}.json"
    rec_dir = args.out_dir / f"large_scale_v1_{args.model}_records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    cal_cache_file = args.out_dir / "cal_caches" / f"{args.model}_{args.cal_mode}_{n_cal}_s{args.cal_seed}.pt"
    if not cal_cache_file.exists():
        raise FileNotFoundError(f"Expected calibration cache at {cal_cache_file}")
    cached = torch.load(cal_cache_file, map_location="cpu", weights_only=False)
    scaler_dict = cached["scaler_dict"]

    print(
        f"[v1-large-scale:{args.model}] Loading {ckpt_path} on cpu (eval device={args.device}, "
        f"bs={args.batch_size}, workers={args.workers})",
        flush=True,
    )
    dense_model_cpu, tokenizer = load_crystallm(ckpt_path, device="cpu")
    block_size = dense_model_cpu.config.block_size

    print(
        f"[v1-large-scale:{args.model}] Loading held-out eval sets: "
        f"n_ppl={args.n_ppl}, n_test_csp={args.n_test_csp} (k={args.test_gens}), "
        f"n_challenge={args.n_challenge_csp} (k={args.challenge_gens}) ...",
        flush=True,
    )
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
        f"[v1-large-scale:{args.model}] Ready: {len(ppl_seqs)} PPL CIFs, "
        f"{len(test_csp_entries)} Test CSP, {len(challenge_entries)} OOD Challenge",
        flush=True,
    )

    existing_by_tag: Dict[str, Dict[str, object]] = {}
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for item in prev.get("results", []):
            existing_by_tag[item["tag"]] = item
        print(f"[v1-large-scale:{args.model}] Resuming with {len(existing_by_tag)} completed configs", flush=True)

    run_meta = {
        "benchmark": "crystallm_v1_large_scale",
        "model_size": args.model,
        "checkpoint": str(ckpt_path),
        "device": args.device,
        "calibration_cache": cal_cache_file.name,
        "cal_mode": cached["mode"],
        "cal_n_cifs": cached["n_cifs"],
        "cal_total_tokens": cached["total_tokens"],
        "n_ppl": len(ppl_seqs),
        "n_test_csp": len(test_csp_entries),
        "test_gens": args.test_gens,
        "n_challenge_csp": len(challenge_entries),
        "challenge_gens": args.challenge_gens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
    }

    results_list: List[Dict[str, object]] = []
    dense_test_recs: Optional[List[Dict[str, object]]] = None
    dense_chal_recs: Optional[List[Dict[str, object]]] = None

    for tag in args.configs:
        sp_type, sp_ratio = SWEEP_MAP[tag]
        test_rec_file = rec_dir / f"{tag}_test_csp.json"
        chal_rec_file = rec_dir / f"{tag}_challenge_csp.json"

        if tag in existing_by_tag and test_rec_file.exists() and chal_rec_file.exists():
            print(f"[skip] {args.model}/{tag} already completed.", flush=True)
            item = existing_by_tag[tag]
            t_recs = json.loads(test_rec_file.read_text(encoding="utf-8"))
            c_recs = json.loads(chal_rec_file.read_text(encoding="utf-8"))
            if tag == "dense_0":
                dense_test_recs = t_recs
                dense_chal_recs = c_recs
            else:
                if dense_test_recs is not None:
                    item["mcnemar_test"] = _compute_mcnemar_block(dense_test_recs, t_recs)
                if dense_chal_recs is not None:
                    item["mcnemar_challenge"] = _compute_mcnemar_block(dense_chal_recs, c_recs)
            results_list.append(item)
            continue

        t_cfg = time.perf_counter()
        print(f"\n--- [v1-large-scale:{args.model}] Running {tag} ({sp_type}, {sp_ratio:.0%}) ---", flush=True)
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
            f"  Test PPL ({len(ppl_seqs)} CIFs, {ppl_res['n_tokens']:,} tok): "
            f"PPL={ppl_res['ppl']:.4f} | Digit={ppl_res['digit_ppl']:.4f} "
            f"| Atom={ppl_res['atom_ppl']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        eff_max_tok = 400 if ppl_res["ppl"] > 5.0 else args.max_new_tokens

        test_summary, t_recs = evaluate_csp_multisample(
            model=pruned_model,
            tokenizer=tokenizer,
            prompt_entries=test_csp_entries,
            num_gens=args.test_gens,
            max_new_tokens=eff_max_tok,
            batch_size=args.batch_size,
            num_workers=args.workers,
            base_seed=1337,
        )
        _save_json(test_rec_file, t_recs)
        print(
            f"  Test CSP (N={len(test_csp_entries)}, k={args.test_gens}): "
            f"Valid={test_summary['valid_rate']:.1f}% {test_summary['valid_ci95']} | "
            f"SMACT={test_summary['comp_valid_smact_rate']:.1f}% | "
            f"CDVAE={test_summary['cdvae_valid_rate']:.1f}% | "
            f"Match@1={test_summary['csp_match_rate_at_1']:.1f}% "
            f"(gen={test_summary['gen_time_s']:.1f}s, val={test_summary['val_time_s']:.1f}s)",
            flush=True,
        )

        chal_summary, c_recs = evaluate_csp_multisample(
            model=pruned_model,
            tokenizer=tokenizer,
            prompt_entries=challenge_entries,
            num_gens=args.challenge_gens,
            max_new_tokens=eff_max_tok,
            batch_size=args.batch_size,
            num_workers=args.workers,
            base_seed=51337,
            full_checks_on_all=False,
        )
        _save_json(chal_rec_file, c_recs)
        print(
            f"  OOD Challenge (N={len(challenge_entries)}, k={args.challenge_gens}, total={chal_summary['total_generated_cifs']}): "
            f"Valid@1={chal_summary['valid_rate']:.1f}% | PooledCDVAE={chal_summary['pooled_cdvae_valid_rate']:.1f}% | "
            f"Match@1={chal_summary['csp_match_rate_at_1']:.1f}% | Match@k={chal_summary['csp_match_rate_at_k']:.1f}% "
            f"(gen={chal_summary['gen_time_s']:.1f}s, val={chal_summary['val_time_s']:.1f}s)",
            flush=True,
        )

        entry: Dict[str, object] = {
            "tag": tag,
            "sparsity_type": sp_type,
            "target_sparsity": float(sp_ratio),
            "prune_meta": {
                k: v for k, v in pmeta.items() if k != "sparsity_stats"
            },
            "ppl": ppl_res,
            "test_csp": test_summary,
            "challenge_csp": chal_summary,
            "total_config_time_s": float(time.perf_counter() - t_cfg),
        }

        if tag == "dense_0":
            dense_test_recs = t_recs
            dense_chal_recs = c_recs
        else:
            if dense_test_recs is not None:
                entry["mcnemar_test"] = _compute_mcnemar_block(dense_test_recs, t_recs)
            if dense_chal_recs is not None:
                entry["mcnemar_challenge"] = _compute_mcnemar_block(dense_chal_recs, c_recs)

        results_list.append(entry)
        _save_json(out_json, {"meta": run_meta, "results": results_list})
        _print_table(args.model, results_list)

        del pruned_model
        gc.collect()
        if args.device == "mps":
            torch.mps.empty_cache()

    print(f"\n[done:v1-large-scale:{args.model}] Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
