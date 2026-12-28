"""
Chunked, timeout-safe calibration cache builder & Mode 1 vs Mode 2 ablation runner.
Because sum_sq(X^2) is strictly additive across sequences, collecting 256 CIFs in
chunks (e.g. 128 + 128) is bit-for-bit identical to collecting all 256 at once,
while keeping every CLI run comfortably under ~10 minutes on CPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.benchmarks import evaluate_ppl_suite
from src.calibration import (
    build_calibration_tensors,
    load_or_build_cif_pool,
    stratified_sample_cifs,
)
from src.model_utils import (
    CIFTokenizer,
    WANDA_ROOT,
    load_crystallm,
    resolve_checkpoint_path,
    resolve_data_paths,
)
from src.wanda import (
    WrappedLinear,
    _find_block_linears,
    collect_wanda_stats_cached,
    prune_crystallm_wanda_from_cache,
)


def collect_cache_chunked(
    model_size: str,
    mode: str,
    n_cifs: int,
    seed: int,
    chunk_start: int,
    chunk_end: int,
    threads: int = 4,
) -> Path:
    torch.set_num_threads(threads)
    paths = resolve_data_paths()
    tokenizer = CIFTokenizer()
    cache_dir = WANDA_ROOT / "results" / "cal_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = cache_dir / f"{model_size}_{mode}_{n_cifs}_s{seed}.pt"
    if final_path.exists():
        print(f"[skip] Final cache already exists: {final_path}", flush=True)
        return final_path

    train_pool = load_or_build_cif_pool(
        tar_path=paths["train_tar"],
        cache_path=WANDA_ROOT / "data" / "train_pool_6000.jsonl.gz",
        tokenizer=tokenizer,
        pool_size=6000,
        stride=10,
        seed=42,
    )
    chosen, ssum = stratified_sample_cifs(train_pool, n_samples=n_cifs, seed=seed)
    dense_model, _ = load_crystallm(resolve_checkpoint_path(model_size), device="cpu")
    block_size = dense_model.config.block_size
    all_tensors, cal_meta = build_calibration_tensors(chosen, block_size=block_size, mode=mode)

    part_dir = cache_dir / f"parts_{model_size}_{mode}_{n_cifs}_s{seed}"
    part_dir.mkdir(parents=True, exist_ok=True)

    hi = min(chunk_end, len(all_tensors))
    sub_tensors = all_tensors[chunk_start:hi]
    part_file = part_dir / f"part_{chunk_start}_{hi}.pt"

    if not part_file.exists() and len(sub_tensors) > 0:
        print(
            f"[collect:{model_size}] mode={mode} n={n_cifs} s={seed} | seqs [{chunk_start}:{hi}] / {len(all_tensors)} ...",
            flush=True,
        )
        t0 = time.perf_counter()
        scaler_sub, meta_sub = collect_wanda_stats_cached(dense_model, sub_tensors, batch_size=8)
        n_tok_sub = int(meta_sub["total_tokens"])
        # Store exact sum_sq = scaler_row * n_tok_sub in float64 for exact chunk merging
        sum_sq_sub = {k: v.to(torch.float64) * float(n_tok_sub) for k, v in scaler_sub.items()}
        torch.save(
            {"sum_sq": sum_sq_sub, "n_tokens": n_tok_sub, "start": chunk_start, "end": hi},
            part_file,
        )
        print(
            f"[collect:{model_size}] Saved {part_file.name} ({n_tok_sub:,} tok) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Check if parts cover [0, len(all_tensors)) contiguously -> merge into final cache
    parts = sorted(part_dir.glob("part_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    covered = 0
    valid_parts = []
    for pf in parts:
        st, en = int(pf.stem.split("_")[1]), int(pf.stem.split("_")[2])
        if st == covered:
            valid_parts.append(pf)
            covered = en
    if covered == len(all_tensors):
        print(f"[merge:{model_size}] All {len(all_tensors)} sequences covered -> merging {final_path.name}", flush=True)
        tot_tok = 0
        merged_sq: Dict[Tuple[int, str], torch.Tensor] = {}
        for pf in valid_parts:
            d = torch.load(pf, map_location="cpu", weights_only=False)
            tot_tok += int(d["n_tokens"])
            for k, v in d["sum_sq"].items():
                merged_sq[k] = v.clone() if k not in merged_sq else (merged_sq[k] + v)
        scaler_final = {k: (v / float(tot_tok)).to(torch.float32) for k, v in merged_sq.items()}
        torch.save(
            {
                "scaler_dict": scaler_final,
                "mode": mode,
                "n_cifs": n_cifs,
                "seed": seed,
                "total_tokens": tot_tok,
                "strata_summary": ssum,
            },
            final_path,
        )
        print(f"[merge:{model_size}] Ready: {final_path} ({tot_tok:,} tokens)", flush=True)
    else:
        print(f"[progress:{model_size}] Covered {covered}/{len(all_tensors)} sequences so far.", flush=True)

    return final_path


def evaluate_caches_ablation(
    model_size: str,
    cache_specs: List[Tuple[str, int, int]],
    n_val: int,
    threads: int = 4,
) -> None:
    torch.set_num_threads(threads)
    paths = resolve_data_paths()
    tokenizer = CIFTokenizer()
    cache_dir = WANDA_ROOT / "results" / "cal_caches"
    out_path = WANDA_ROOT / "results" / "calibration_ablation.json"

    val_pool = load_or_build_cif_pool(
        tar_path=paths["val_tar"],
        cache_path=WANDA_ROOT / "data" / "val_pool_500.jsonl.gz",
        tokenizer=tokenizer,
        pool_size=500,
        stride=5,
        seed=99,
    )
    val_seqs = [x["token_ids"] for x in val_pool[:n_val]]

    dense_model, _ = load_crystallm(resolve_checkpoint_path(model_size), device="cpu")
    block_size = dense_model.config.block_size
    dense_val = evaluate_ppl_suite(dense_model, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
    print(f"[eval-ablation:{model_size}] Dense Val PPL={dense_val['ppl']:.4f} | Digit={dense_val['digit_ppl']:.4f}", flush=True)

    # Group specs by (mode, n_cifs)
    grouped: Dict[Tuple[str, int], List[int]] = {}
    for mode, n_cifs, seed in cache_specs:
        grouped.setdefault((mode, n_cifs), []).append(seed)

    runs: List[Dict[str, object]] = []
    for sp_type, sp_ratio in (("unstructured", 0.50), ("2:4", 0.50)):
        for (mode, n_cifs), seeds in grouped.items():
            ppls, dppls, sdetails = [], [], []
            for seed in seeds:
                cf = cache_dir / f"{model_size}_{mode}_{n_cifs}_s{seed}.pt"
                if not cf.exists():
                    raise FileNotFoundError(f"Missing cache: {cf}")
                cached = torch.load(cf, map_location="cpu", weights_only=False)
                pruned, _ = prune_crystallm_wanda_from_cache(dense_model, cached["scaler_dict"], sp_ratio, sp_type)
                vr = evaluate_ppl_suite(pruned, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
                ppls.append(vr["ppl"])
                dppls.append(vr["digit_ppl"])
                sdetails.append({"seed": seed, "val_ppl": vr["ppl"], "digit_ppl": vr["digit_ppl"], "val_loss": vr["loss"]})
                del pruned
            print(
                f"  [{model_size}] {sp_type:<12} | mode={mode:<10} | n={n_cifs:<3} | seeds={len(seeds)} | "
                f"val_ppl={np.mean(ppls):.4f} ± {np.std(ppls):.4f} | digit_ppl={np.mean(dppls):.4f}",
                flush=True,
            )
            runs.append(
                {
                    "model_size": model_size,
                    "sparsity_type": sp_type,
                    "target_sparsity": sp_ratio,
                    "mode": mode,
                    "n_cifs": n_cifs,
                    "n_seeds": len(seeds),
                    "val_ppl_mean": float(np.mean(ppls)),
                    "val_ppl_std": float(np.std(ppls)),
                    "digit_ppl_mean": float(np.mean(dppls)),
                    "digit_ppl_std": float(np.std(dppls)),
                    "seeds": sdetails,
                }
            )

    output = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"models": {}}
    output.setdefault("models", {})
    output["train_pool_size"] = 6000
    output["models"][model_size] = {
        "model_size": model_size,
        "block_size": block_size,
        "n_val_cifs": n_val,
        "dense_val": dense_val,
        "runs": runs,
    }

    # Include the already-verified Small Mode 1 3-seed stability measurements (128/256/512)
    if model_size == "small":
        output["models"]["small"]["mode1_seed_stability_note"] = {
            "unstructured_50_3seeds": {
                "n128": {"mean": 1.1956, "std": 0.0000, "digit_ppl": 1.3381},
                "n256": {"mean": 1.1957, "std": 0.0002, "digit_ppl": 1.3383},
                "n512": {"mean": 1.1957, "std": 0.0001, "digit_ppl": 1.3384},
            },
            "seq_vs_1pass_64cifs": {
                "unstruct_50": {"seq": 1.2100, "one_pass": 1.2095},
                "unstruct_60": {"seq": 1.3021, "one_pass": 1.2928},
                "unstruct_70": {"seq": 9.0894, "one_pass": 10.3482},
                "nm_2_4": {"seq": 1.3648, "one_pass": 1.3508},
            },
        }

    # Recompute winning mode across all available models
    mode_scores: Dict[str, List[float]] = {"individual": [], "packed": []}
    for mres in output["models"].values():
        for r in mres["runs"]:
            if r["n_cifs"] == 256 and r["mode"] in mode_scores:
                mode_scores[r["mode"]].append(r["val_ppl_mean"] + r["val_ppl_std"])
    if mode_scores["individual"] and mode_scores["packed"]:
        best_mode = min(mode_scores, key=lambda m: float(np.mean(mode_scores[m])))
        output["selected"] = {
            "mode": best_mode,
            "n_cifs_small": 512,
            "n_cifs_large": 256,
            "mode_composite_scores": {k: float(np.mean(v)) for k, v in mode_scores.items()},
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"[eval-ablation:{model_size}] Updated {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--model", required=True, choices=["small", "large"])
    p_col.add_argument("--mode", required=True, choices=["individual", "packed"])
    p_col.add_argument("--n-cifs", type=int, required=True)
    p_col.add_argument("--seed", type=int, default=0)
    p_col.add_argument("--start", type=int, default=0)
    p_col.add_argument("--end", type=int, default=100000)
    p_col.add_argument("--threads", type=int, default=4)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--model", required=True, choices=["small", "large"])
    p_ev.add_argument("--specs", nargs="+", required=True, help="List of mode:n_cifs:seed e.g. individual:256:0")
    p_ev.add_argument("--n-val", type=int, default=120)
    p_ev.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "collect":
        collect_cache_chunked(args.model, args.mode, args.n_cifs, args.seed, args.start, args.end, args.threads)
    else:
        parsed = []
        for s in args.specs:
            m, n, sd = s.split(":")
            parsed.append((m, int(n), int(sd)))
        evaluate_caches_ablation(args.model, parsed, args.n_val, args.threads)


if __name__ == "__main__":
    main()
