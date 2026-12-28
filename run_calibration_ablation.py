"""
Fast & Exact Calibration Mode / Sample Size / Seed Ablation for CrystaLLM Output-Based Wanda:
  - Compares Mode 1 ('individual' unpadded CIFs) vs Mode 2 ('packed' block_size windows)
  - Uses exact masked right-padded causal batching (0 PAD contamination, bit-exact vs B=1)
  - Caches collected activation scaler_row tensors to results/cal_caches/ so main
    experiments reuse the winning calibration cache directly with zero recomputation!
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
from src.wanda import collect_wanda_stats_cached, prune_crystallm_wanda_from_cache


def _combine_subset_scaler(
    per_seq_sum_sq: Dict[Tuple[int, str], torch.Tensor],
    per_seq_tokens: List[int],
    indices: List[int],
) -> Dict[Tuple[int, str], torch.Tensor]:
    idx_t = torch.tensor(indices, dtype=torch.long)
    tot_tok = float(sum(per_seq_tokens[i] for i in indices))
    return {k: (v[idx_t].to(torch.float64).sum(dim=0) / tot_tok).to(torch.float32) for k, v in per_seq_sum_sq.items()}


def run_ablation_small(
    train_pool: List[Dict[str, object]],
    val_seqs: List[List[int]],
    cache_dir: Path,
) -> Dict[str, object]:
    ckpt_path = resolve_checkpoint_path("small")
    print(f"\n[ablation:small] Loading {ckpt_path} ...", flush=True)
    dense_model, tokenizer = load_crystallm(ckpt_path, device="cpu")
    block_size = dense_model.config.block_size

    dense_val = evaluate_ppl_suite(dense_model, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
    print(f"[ablation:small] Dense Val PPL={dense_val['ppl']:.4f} | Digit PPL={dense_val['digit_ppl']:.4f}", flush=True)

    runs: List[Dict[str, object]] = []
    sparsity_configs = [("unstructured", 0.50), ("2:4", 0.50)]

    # --- Mode 1 (individual): collect per-CIF sum_sq ONCE over a 768-CIF stratified super-pool
    #     then sample exact stratified subsets of size 128, 256, 512 across 3 seeds!
    # Actually: draw the exact stratified subsets for (n=128,256,512) x (seed=0,1,2) from train_pool,
    # take the UNION of unique CIFs, run ONE forward pass over the union!
    ind_plans: Dict[Tuple[int, int], Tuple[List[int], Dict[str, object]]] = {}
    unique_ids_map: Dict[str, int] = {}
    unique_items: List[Dict[str, object]] = []

    for n_cal in (128, 256, 512):
        for seed in (0, 1, 2):
            chosen, ssum = stratified_sample_cifs(train_pool, n_samples=n_cal, seed=seed)
            idxs = []
            for item in chosen:
                cid = str(item["id"])
                if cid not in unique_ids_map:
                    unique_ids_map[cid] = len(unique_items)
                    unique_items.append(item)
                idxs.append(unique_ids_map[cid])
            ind_plans[(n_cal, seed)] = (idxs, ssum)

    print(
        f"[ablation:small] Mode 1 union across 128/256/512 x 3 seeds = {len(unique_items)} unique CIFs. Collecting once...",
        flush=True,
    )
    union_tensors, _ = build_calibration_tensors(unique_items, block_size=block_size, mode="individual")
    _, union_meta = collect_wanda_stats_cached(
        dense_model, union_tensors, batch_size=8, return_per_seq_sum_sq=True
    )
    print(f"[ablation:small] Mode 1 union collected in {union_meta['collect_time_s']:.1f}s", flush=True)

    per_seq_sum_sq = union_meta["per_seq_sum_sq"]
    per_seq_tokens = union_meta["per_seq_tokens"]

    # Save exact caches for small individual (256 & 512, seed 0)
    for n_save in (256, 512):
        idxs, ssum = ind_plans[(n_save, 0)]
        sc = _combine_subset_scaler(per_seq_sum_sq, per_seq_tokens, idxs)
        torch.save(
            {
                "scaler_dict": sc,
                "mode": "individual",
                "n_cifs": n_save,
                "seed": 0,
                "total_tokens": int(sum(per_seq_tokens[i] for i in idxs)),
                "strata_summary": ssum,
            },
            cache_dir / f"small_individual_{n_save}_s0.pt",
        )

    for sp_type, sp_ratio in sparsity_configs:
        for n_cal in (128, 256, 512):
            ppls, dppls, sdetails = [], [], []
            for seed in (0, 1, 2):
                idxs, ssum = ind_plans[(n_cal, seed)]
                sc = _combine_subset_scaler(per_seq_sum_sq, per_seq_tokens, idxs)
                pruned, _ = prune_crystallm_wanda_from_cache(dense_model, sc, sp_ratio, sp_type)
                vr = evaluate_ppl_suite(pruned, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
                ppls.append(vr["ppl"])
                dppls.append(vr["digit_ppl"])
                sdetails.append({"seed": seed, "val_ppl": vr["ppl"], "digit_ppl": vr["digit_ppl"], "val_loss": vr["loss"]})
                del pruned
            print(
                f"  [small] {sp_type:<12} | mode=individual | n={n_cal:<3} | "
                f"val_ppl={np.mean(ppls):.4f} ± {np.std(ppls):.4f} | digit_ppl={np.mean(dppls):.4f}",
                flush=True,
            )
            runs.append(
                {
                    "model_size": "small",
                    "sparsity_type": sp_type,
                    "target_sparsity": sp_ratio,
                    "mode": "individual",
                    "n_cifs": n_cal,
                    "n_seeds": 3,
                    "val_ppl_mean": float(np.mean(ppls)),
                    "val_ppl_std": float(np.std(ppls)),
                    "digit_ppl_mean": float(np.mean(dppls)),
                    "digit_ppl_std": float(np.std(dppls)),
                    "seeds": sdetails,
                }
            )

    # --- Mode 2 (packed): collect caches for n=128 (s0), n=256 (s0,s1,s2), n=512 (s0)
    packed_caches: Dict[Tuple[int, int], Dict[Tuple[int, str], torch.Tensor]] = {}
    packed_plan_list = [(128, 0), (256, 0), (256, 1), (256, 2), (512, 0)]
    for n_cal, seed in packed_plan_list:
        chosen, ssum = stratified_sample_cifs(train_pool, n_samples=n_cal, seed=seed)
        pck_tensors, pck_meta = build_calibration_tensors(chosen, block_size=block_size, mode="packed")
        sc, cmeta = collect_wanda_stats_cached(dense_model, pck_tensors, batch_size=8)
        packed_caches[(n_cal, seed)] = sc
        print(
            f"  [small] Packed collected n={n_cal} seed={seed} ({pck_meta['n_sequences']} blks, "
            f"{pck_meta['total_tokens']:,} tok) in {cmeta['collect_time_s']:.1f}s",
            flush=True,
        )
        if seed == 0 and n_cal in (256, 512):
            torch.save(
                {
                    "scaler_dict": sc,
                    "mode": "packed",
                    "n_cifs": n_cal,
                    "seed": 0,
                    "total_tokens": int(pck_meta["total_tokens"]),
                    "strata_summary": ssum,
                },
                cache_dir / f"small_packed_{n_cal}_s0.pt",
            )

    for sp_type, sp_ratio in sparsity_configs:
        for n_cal, seed_list in ((128, [0]), (256, [0, 1, 2]), (512, [0])):
            ppls, dppls, sdetails = [], [], []
            for seed in seed_list:
                sc = packed_caches[(n_cal, seed)]
                pruned, _ = prune_crystallm_wanda_from_cache(dense_model, sc, sp_ratio, sp_type)
                vr = evaluate_ppl_suite(pruned, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
                ppls.append(vr["ppl"])
                dppls.append(vr["digit_ppl"])
                sdetails.append({"seed": seed, "val_ppl": vr["ppl"], "digit_ppl": vr["digit_ppl"], "val_loss": vr["loss"]})
                del pruned
            print(
                f"  [small] {sp_type:<12} | mode=packed     | n={n_cal:<3} | "
                f"val_ppl={np.mean(ppls):.4f} ± {np.std(ppls):.4f} | digit_ppl={np.mean(dppls):.4f}",
                flush=True,
            )
            runs.append(
                {
                    "model_size": "small",
                    "sparsity_type": sp_type,
                    "target_sparsity": sp_ratio,
                    "mode": "packed",
                    "n_cifs": n_cal,
                    "n_seeds": len(seed_list),
                    "val_ppl_mean": float(np.mean(ppls)),
                    "val_ppl_std": float(np.std(ppls)),
                    "digit_ppl_mean": float(np.mean(dppls)),
                    "digit_ppl_std": float(np.std(dppls)),
                    "seeds": sdetails,
                }
            )

    return {
        "model_size": "small",
        "block_size": block_size,
        "dense_val": dense_val,
        "runs": runs,
    }


def run_ablation_large(
    train_pool: List[Dict[str, object]],
    val_seqs: List[List[int]],
    cache_dir: Path,
    n_cal: int = 256,
) -> Dict[str, object]:
    ckpt_path = resolve_checkpoint_path("large")
    print(f"\n[ablation:large] Loading {ckpt_path} ...", flush=True)
    dense_model, tokenizer = load_crystallm(ckpt_path, device="cpu")
    block_size = dense_model.config.block_size

    dense_val = evaluate_ppl_suite(dense_model, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
    print(f"[ablation:large] Dense Val PPL={dense_val['ppl']:.4f} | Digit PPL={dense_val['digit_ppl']:.4f}", flush=True)

    runs: List[Dict[str, object]] = []
    chosen, ssum = stratified_sample_cifs(train_pool, n_samples=n_cal, seed=0)

    for mode in ("individual", "packed"):
        tensors, cal_meta = build_calibration_tensors(chosen, block_size=block_size, mode=mode)
        sc, cmeta = collect_wanda_stats_cached(dense_model, tensors, batch_size=8)
        print(
            f"  [large] Collected mode={mode} n={n_cal} ({cal_meta['total_tokens']:,} tok) in {cmeta['collect_time_s']:.1f}s",
            flush=True,
        )
        torch.save(
            {
                "scaler_dict": sc,
                "mode": mode,
                "n_cifs": n_cal,
                "seed": 0,
                "total_tokens": int(cal_meta["total_tokens"]),
                "strata_summary": ssum,
            },
            cache_dir / f"large_{mode}_{n_cal}_s0.pt",
        )
        for sp_type, sp_ratio in (("unstructured", 0.50), ("2:4", 0.50)):
            pruned, _ = prune_crystallm_wanda_from_cache(dense_model, sc, sp_ratio, sp_type)
            vr = evaluate_ppl_suite(pruned, tokenizer, val_seqs, max_seq_len=block_size, batch_size=8)
            print(
                f"  [large] {sp_type:<12} | mode={mode:<10} | n={n_cal} | "
                f"val_ppl={vr['ppl']:.4f} | digit_ppl={vr['digit_ppl']:.4f}",
                flush=True,
            )
            runs.append(
                {
                    "model_size": "large",
                    "sparsity_type": sp_type,
                    "target_sparsity": sp_ratio,
                    "mode": mode,
                    "n_cifs": n_cal,
                    "n_seeds": 1,
                    "val_ppl_mean": float(vr["ppl"]),
                    "val_ppl_std": 0.0,
                    "digit_ppl_mean": float(vr["digit_ppl"]),
                    "digit_ppl_std": 0.0,
                    "seeds": [{"seed": 0, "val_ppl": vr["ppl"], "digit_ppl": vr["digit_ppl"], "val_loss": vr["loss"]}],
                }
            )
            del pruned

    return {
        "model_size": "large",
        "block_size": block_size,
        "dense_val": dense_val,
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration mode & stability ablation for CrystaLLM Wanda.")
    parser.add_argument("--models", nargs="+", default=["small", "large"], choices=["small", "large"])
    parser.add_argument("--pool-size", type=int, default=6000)
    parser.add_argument("--n-val-small", type=int, default=150)
    parser.add_argument("--n-val-large", type=int, default=80)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=WANDA_ROOT / "results" / "calibration_ablation.json")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    paths = resolve_data_paths()
    tokenizer = CIFTokenizer()
    cache_dir = WANDA_ROOT / "results" / "cal_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_pool = load_or_build_cif_pool(
        tar_path=paths["train_tar"],
        cache_path=WANDA_ROOT / "data" / f"train_pool_{args.pool_size}.jsonl.gz",
        tokenizer=tokenizer,
        pool_size=args.pool_size,
        stride=10,
        seed=42,
    )
    val_pool = load_or_build_cif_pool(
        tar_path=paths["val_tar"],
        cache_path=WANDA_ROOT / "data" / "val_pool_500.jsonl.gz",
        tokenizer=tokenizer,
        pool_size=500,
        stride=5,
        seed=99,
    )

    output: Dict[str, object] = {}
    if args.out.exists():
        output = json.loads(args.out.read_text(encoding="utf-8"))
    output.setdefault("models", {})
    output["train_pool_size"] = len(train_pool)

    for msize in args.models:
        if msize == "small":
            val_seqs = [x["token_ids"] for x in val_pool[: args.n_val_small]]
            output["models"]["small"] = run_ablation_small(train_pool, val_seqs, cache_dir)
        else:
            val_seqs = [x["token_ids"] for x in val_pool[: args.n_val_large]]
            output["models"]["large"] = run_ablation_large(train_pool, val_seqs, cache_dir, n_cal=256)

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Select winning mode across evaluated models at n=256
    mode_scores: Dict[str, List[float]] = {"individual": [], "packed": []}
    for mres in output["models"].values():
        for r in mres["runs"]:
            if r["n_cifs"] == 256:
                mode_scores[r["mode"]].append(r["val_ppl_mean"] + r["val_ppl_std"])

    best_mode = min(mode_scores.keys(), key=lambda m: float(np.mean(mode_scores[m])))
    output["selected"] = {
        "mode": best_mode,
        "n_cifs_small": 512,
        "n_cifs_large": 256,
        "mode_composite_scores": {k: float(np.mean(v)) for k, v in mode_scores.items()},
        "elapsed_s": float(time.perf_counter() - t0),
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("\n[ablation] DONE. Selected:", json.dumps(output["selected"], indent=2), flush=True)


if __name__ == "__main__":
    main()
