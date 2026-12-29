"""
Large-scale, statistically rigorous, MPS-accelerated & multiprocessing-validated
benchmark utilities for CrystaLLM Wanda pruning:
  - Exact SMACT + CDVAE + DiffCSP + CrystaLLM validity metrics (matching bin/benchmark_metrics.py)
  - Multi-sample Pass@1 and Pass@k CSP Match Rate & min-RMSD
  - Exact Wilson 95% Confidence Intervals & two-sided paired McNemar tests vs Dense
  - Official MP-20 dataset loader (mp_20_test_prep / mp_20_test_orig / prompts_mp_20_test)
"""

from __future__ import annotations

import gzip
import itertools
import math
import multiprocessing as mp
import os
import pickle
import random
import tarfile
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import binomtest, wasserstein_distance

from .benchmarks import (
    _bond_length_reasonableness,
    _extract_data_formula,
    _extract_numeric_prop,
    _extract_space_group,
    _is_sensible,
    _parse_cif_dict,
    _replace_symmetry_operators,
    _structure_validity_cdvae,
    cif_to_expanded_structure,
)
from .calibration import clean_cif_for_tokenization
from .model_utils import CIFTokenizer, GPT, generate_cifs_batched

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Exact Statistical Utilities (Wilson 95% CI & Exact Paired McNemar Test)
# ---------------------------------------------------------------------------

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval in percentage [lo, hi]."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def mcnemar_exact_test(base_bools: Sequence[bool], test_bools: Sequence[bool]) -> Dict[str, object]:
    """
    Exact two-sided paired McNemar test comparing `test_bools` against `base_bools`
    on identical crystal prompts.
    """
    assert len(base_bools) == len(test_bools)
    n = len(base_bools)
    n_gained = sum((not a) and b for a, b in zip(base_bools, test_bools))
    n_lost = sum(a and (not b) for a, b in zip(base_bools, test_bools))
    disc = n_gained + n_lost
    if disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n_gained, n_lost), disc, 0.5, alternative="two-sided").pvalue)
    base_rate = 100.0 * sum(base_bools) / max(n, 1)
    test_rate = 100.0 * sum(test_bools) / max(n, 1)
    return {
        "n": n,
        "base_rate": base_rate,
        "test_rate": test_rate,
        "delta_pp": test_rate - base_rate,
        "n_gained": int(n_gained),
        "n_lost": int(n_lost),
        "p_value": p_val,
        "significant_05": bool(p_val < 0.05),
    }


# ---------------------------------------------------------------------------
# 2. Exact SMACT Composition Validity (verbatim DiffCSP / CrystaLLM)
# ---------------------------------------------------------------------------

def smact_validity(atom_types: Sequence[str], use_pauling_test: bool = True, include_alloys: bool = True) -> bool:
    import smact
    from smact.screening import pauling_test

    if not atom_types:
        return False
    elem_counter = Counter(atom_types)
    elems = [(elem, elem_counter[elem]) for elem in sorted(elem_counter.keys())]
    comp, elem_counts = list(zip(*elems))
    elem_counts_arr = np.array(elem_counts, dtype=int)
    elem_counts_arr = elem_counts_arr // np.gcd.reduce(elem_counts_arr)
    count = tuple(elem_counts_arr.tolist())

    elem_symbols = tuple(comp)
    try:
        space = smact.element_dictionary(elem_symbols)
        smact_elems = [e[1] for e in space.items()]
    except Exception:
        return False
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = [e.oxidation_states for e in smact_elems]
    if len(set(elem_symbols)) == 1:
        return True
    if include_alloys:
        if all(elem_s in smact.metals for elem_s in elem_symbols):
            return True
    threshold = int(np.max(count))
    oxn = 1
    for oxc in ox_combos:
        oxn *= max(len(oxc), 1)
    if oxn > 1e7:
        return False
    for ox_states in itertools.product(*ox_combos):
        stoichs = [(c,) for c in count]
        cn_e, _ = smact.neutral_ratios(ox_states, stoichs=stoichs, threshold=threshold)
        if cn_e:
            if use_pauling_test:
                try:
                    electroneg_ok = pauling_test(ox_states, electronegs)
                except TypeError:
                    electroneg_ok = True
            else:
                electroneg_ok = True
            if electroneg_ok:
                return True
    return False


# ---------------------------------------------------------------------------
# 3. Multiprocessing-Safe Top-Level Validator Worker
# ---------------------------------------------------------------------------

def _validate_single_cif_worker(
    args: Tuple[str, Optional[str], bool]
) -> Dict[str, object]:
    """
    Validate one generated CIF in a spawned worker process.
    args = (raw_cif, gt_cif_or_None, run_full_crystallm_checks)
    - Always computes: sensible, parseable, struct_valid_cdvae, comp_valid_smact,
      cdvae_valid (= smact & struct_valid), density, volume_rel_err,
      csp_matched_official & csp_rmsd_official (exact DiffCSP/CrystaLLM bin/benchmark_metrics.py).
    - When run_full_crystallm_checks=True, additionally computes formula, multiplicity,
      space group consistency, and CrystalNN bond length reasonableness (CrystaLLM paper valid).
    """
    raw_cif, gt_cif, run_full = args
    warnings.filterwarnings("ignore")

    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Composition, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    res: Dict[str, object] = {
        "sensible": False,
        "parseable": False,
        "formula_consistent": False,
        "multiplicity_consistent": False,
        "space_group_consistent": False,
        "bond_length_score": 0.0,
        "bond_lengths_reasonable": False,
        "valid": False,
        "struct_valid_cdvae": False,
        "comp_valid_smact": False,
        "cdvae_valid": False,
        "volume_rel_err": None,
        "density": None,
        "csp_matched": False,
        "csp_rmsd": None,
        "csp_matched_official": False,
        "csp_rmsd_official": None,
        "error": None,
    }

    try:
        cif = raw_cif.replace("\r\n", "\n")
        if not _is_sensible(cif):
            res["error"] = "not_sensible"
            return res
        res["sensible"] = True

        sg_sym = _extract_space_group(cif)
        if sg_sym is not None and sg_sym != "P 1":
            cif = _replace_symmetry_operators(cif, sg_sym)

        structure = Structure.from_str(cif, fmt="cif")
        if len(structure) == 0 or len(structure) > 250:
            res["error"] = f"abnormal_num_sites_{len(structure)}"
            return res
        res["parseable"] = True

        # CDVAE / DiffCSP structural & SMACT compositional validity
        struct_ok = _structure_validity_cdvae(structure)
        res["struct_valid_cdvae"] = struct_ok
        atom_types = [str(sp) for sp in structure.species]
        comp_ok = smact_validity(atom_types)
        res["comp_valid_smact"] = comp_ok
        res["cdvae_valid"] = bool(struct_ok and comp_ok)
        res["density"] = float(structure.density)

        stated_vol = _extract_numeric_prop(cif, "_cell_volume")
        if stated_vol is not None and structure.volume > 0:
            res["volume_rel_err"] = float(abs(stated_vol - structure.volume) / structure.volume)

        if run_full:
            cif_dict = _parse_cif_dict(cif)
            block_key = next(iter(cif_dict.keys()))
            block = cif_dict[block_key]

            data_form = _extract_data_formula(cif)
            if data_form and "_chemical_formula_sum" in block and "_chemical_formula_structural" in block:
                f_data = Composition(data_form).reduced_formula
                f_sum = Composition(block["_chemical_formula_sum"]).reduced_formula
                f_struct = Composition(block["_chemical_formula_structural"]).reduced_formula
                res["formula_consistent"] = (f_data == f_sum == f_struct)

            if "_chemical_formula_sum" in block:
                expected_atoms = Composition(block["_chemical_formula_sum"]).as_dict()
                actual_atoms: Dict[str, int] = {}
                if "_atom_site_type_symbol" in block and "_atom_site_symmetry_multiplicity" in block:
                    for atom_type, mult in zip(
                        block["_atom_site_type_symbol"], block["_atom_site_symmetry_multiplicity"]
                    ):
                        actual_atoms[atom_type] = actual_atoms.get(atom_type, 0) + int(mult)
                res["multiplicity_consistent"] = (expected_atoms == actual_atoms)

            stated_sg = block.get("_symmetry_space_group_name_H-M", "")
            detected_sg = SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_symbol()
            res["space_group_consistent"] = (stated_sg.strip() == detected_sg.strip())

            bl_score = _bond_length_reasonableness(structure) if struct_ok else 0.0
            res["bond_length_score"] = bl_score
            res["bond_lengths_reasonable"] = (bl_score >= 1.0 - 1e-9)
            res["valid"] = bool(
                res["formula_consistent"]
                and res["multiplicity_consistent"]
                and res["space_group_consistent"]
                and res["bond_lengths_reasonable"]
            )

        # Ground-truth StructureMatcher (exact DiffCSP / CrystaLLM tolerances)
        if gt_cif is not None and struct_ok:
            try:
                gt_struct = Structure.from_str(gt_cif, fmt="cif")
                matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
                rms = matcher.get_rms_dist(structure, gt_struct)
                if rms is not None:
                    res["csp_matched"] = True
                    res["csp_rmsd"] = float(rms[0])
                    if comp_ok:
                        res["csp_matched_official"] = True
                        res["csp_rmsd_official"] = float(rms[0])
            except Exception:
                pass

    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"

    return res


# ---------------------------------------------------------------------------
# 4. Official MP-20 Data Loader (Zero Leakage)
# ---------------------------------------------------------------------------

def load_mp20_eval_data(
    mp20_dir: Path,
    tokenizer: CIFTokenizer,
    n_ppl: int = 1000,
    n_csp: int = 500,
    seed: int = 42,
) -> Tuple[List[List[int]], List[Dict[str, object]]]:
    """
    Load official MP-20 test benchmark data (exact DiffCSP/CDVAE/CrystaLLM split):
      - `n_ppl` tokenized test CIFs from mp_20_test_prep.pkl.gz
      - `n_csp` unbiased randomly sampled (seed=42) composition-only prompts from
        prompts_mp_20_test.tar.gz paired with original ground-truth CIFs from mp_20_test_orig.pkl.gz
    """
    from pymatgen.core import Structure

    prep_path = mp20_dir / "mp_20_test_prep.pkl.gz"
    orig_path = mp20_dir / "mp_20_test_orig.pkl.gz"
    prompts_path = mp20_dir / "prompts_mp_20_test.tar.gz"

    with gzip.open(prep_path, "rb") as f:
        prep_records = pickle.load(f)

    rng_ppl = random.Random(seed)
    prep_idx = list(range(len(prep_records)))
    rng_ppl.shuffle(prep_idx)
    ppl_seqs: List[List[int]] = []
    for idx in prep_idx:
        _, raw_cif = prep_records[idx]
        cif_clean = clean_cif_for_tokenization(raw_cif)
        ids = tokenizer.encode(tokenizer.tokenize_cif(cif_clean))
        if len(ids) >= 10:
            ppl_seqs.append(ids)
        if len(ppl_seqs) >= n_ppl:
            break

    with gzip.open(orig_path, "rb") as f:
        orig_records = pickle.load(f)
    id_to_orig: Dict[str, str] = {str(cid): str(cif) for cid, cif in orig_records}

    prompt_pairs: List[Tuple[str, str]] = []
    with tarfile.open(prompts_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            cid = os.path.basename(member.name).replace(".txt", "")
            if cid in id_to_orig:
                ptxt = f.read().decode("utf-8", errors="ignore").replace("\r\n", "\n")
                prompt_pairs.append((cid, ptxt))

    prompt_pairs.sort(key=lambda x: x[0])
    rng_csp = random.Random(seed)
    rng_csp.shuffle(prompt_pairs)

    csp_entries: List[Dict[str, object]] = []
    for cid, ptxt in prompt_pairs[:n_csp]:
        gt_cif = id_to_orig[cid]
        gt_density = None
        try:
            s = Structure.from_str(gt_cif, fmt="cif")
            gt_density = float(s.density)
        except Exception:
            pass
        csp_entries.append(
            {
                "name": cid,
                "prompt": ptxt,
                "gt_cif": gt_cif,
                "gt_density": gt_density,
            }
        )

    return ppl_seqs, csp_entries


def load_mp20_train_pool(
    mp20_dir: Path,
    tokenizer: CIFTokenizer,
    pool_size: int = 6000,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Build or load stratified calibration pool strictly from mp_20_train_prep.pkl.gz."""
    from .calibration import extract_cif_strata_metadata

    cache_path = mp20_dir / f"mp20_train_pool_{pool_size}.jsonl.gz"
    if cache_path.exists():
        import json

        pool = []
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            for line in f:
                pool.append(json.loads(line))
        if len(pool) >= pool_size:
            return pool[:pool_size]

    import json

    with gzip.open(mp20_dir / "mp_20_train_prep.pkl.gz", "rb") as f:
        train_recs = pickle.load(f)

    rng = random.Random(seed)
    idxs = list(range(len(train_recs)))
    rng.shuffle(idxs)

    pool = []
    for idx in idxs:
        cid, raw_cif = train_recs[idx]
        cif_clean = clean_cif_for_tokenization(raw_cif)
        token_ids = tokenizer.encode(tokenizer.tokenize_cif(cif_clean))
        if len(token_ids) < 20:
            continue
        meta = extract_cif_strata_metadata(cif_clean, len(token_ids))
        pool.append(
            {
                "id": str(cid),
                "cif": cif_clean,
                "token_ids": token_ids,
                **meta,
            }
        )
        if len(pool) >= pool_size:
            break

    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item) + "\n")
    return pool


# ---------------------------------------------------------------------------
# 5. Parallel Multi-Sample CSP Evaluation
# ---------------------------------------------------------------------------

def evaluate_csp_multisample(
    model: GPT,
    tokenizer: CIFTokenizer,
    prompt_entries: Sequence[Dict[str, object]],
    num_gens: int = 1,
    max_new_tokens: int = 650,
    temperature: float = 1.0,
    top_k: int = 10,
    base_seed: int = 1337,
    batch_size: int = 32,
    num_workers: int = 8,
    full_checks_on_all: bool = False,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """
    Generate `num_gens` CIFs per prompt on model's device (MPS/CPU) with batched KV cache,
    then validate all generated CIFs in parallel across `num_workers` CPU processes.
    Reports Pass@1, Pass@k (best-of-k), exact 95% Wilson CIs, and per-compound records
    for exact paired McNemar testing against Dense.
    """
    n_prompts = len(prompt_entries)
    flat_prompts: List[str] = []
    flat_seeds: List[int] = []
    flat_meta: List[Tuple[int, int]] = []  # (prompt_idx, gen_idx)

    for g in range(num_gens):
        for i, entry in enumerate(prompt_entries):
            flat_prompts.append(str(entry["prompt"]))
            flat_seeds.append(base_seed + g * 100000 + i)
            flat_meta.append((i, g))

    gen_texts, new_counts, gen_elapsed = generate_cifs_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=flat_prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seeds=flat_seeds,
        batch_size=batch_size,
    )

    t_val0 = time.perf_counter()
    worker_args = [
        (
            txt,
            prompt_entries[pi].get("gt_cif"),
            bool(full_checks_on_all or gi == 0),
        )
        for txt, (pi, gi) in zip(gen_texts, flat_meta)
    ]

    if num_workers > 1 and len(worker_args) >= 8:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
            val_results = list(ex.map(_validate_single_cif_worker, worker_args, chunksize=max(1, len(worker_args) // (num_workers * 4))))
    else:
        val_results = [_validate_single_cif_worker(a) for a in worker_args]
    val_elapsed = time.perf_counter() - t_val0

    # Group results by compound prompt index
    by_compound: List[List[Dict[str, object]]] = [[] for _ in range(n_prompts)]
    for (pi, gi), ntok, vr in zip(flat_meta, new_counts, val_results):
        rec = {"gen_idx": gi, "n_new_tokens": int(ntok), **vr}
        by_compound[pi].append(rec)

    # Aggregate Pass@1 (gen_idx == 0) and Pass@k (best over all num_gens)
    compound_records: List[Dict[str, object]] = []
    p1_valid_flags: List[bool] = []
    p1_cdvae_valid_flags: List[bool] = []
    p1_match_flags: List[bool] = []
    p1_match_off_flags: List[bool] = []
    pk_match_flags: List[bool] = []
    pk_match_off_flags: List[bool] = []
    pk_cdvae_any_flags: List[bool] = []

    p1_rmsds: List[float] = []
    p1_rmsds_off: List[float] = []
    pk_min_rmsds: List[float] = []
    pk_min_rmsds_off: List[float] = []
    gen_densities: List[float] = []
    gt_densities: List[float] = []
    vol_errs: List[float] = []
    n_with_gt = 0

    for i, entry in enumerate(prompt_entries):
        gens = sorted(by_compound[i], key=lambda x: x["gen_idx"])
        g0 = gens[0]
        has_gt = entry.get("gt_cif") is not None
        if has_gt:
            n_with_gt += 1
            if entry.get("gt_density") is not None:
                gt_densities.append(float(entry["gt_density"]))

        p1_valid_flags.append(bool(g0["valid"]))
        p1_cdvae_valid_flags.append(bool(g0["cdvae_valid"]))
        p1_match_flags.append(bool(g0["csp_matched"]))
        p1_match_off_flags.append(bool(g0["csp_matched_official"]))
        if g0["csp_matched"] and g0["csp_rmsd"] is not None:
            p1_rmsds.append(float(g0["csp_rmsd"]))
        if g0["csp_matched_official"] and g0["csp_rmsd_official"] is not None:
            p1_rmsds_off.append(float(g0["csp_rmsd_official"]))
        if g0["struct_valid_cdvae"] and g0["density"] is not None:
            gen_densities.append(float(g0["density"]))
        if g0["volume_rel_err"] is not None:
            vol_errs.append(float(g0["volume_rel_err"]))

        # Best-of-k
        k_rms = [float(x["csp_rmsd"]) for x in gens if x["csp_matched"] and x["csp_rmsd"] is not None]
        k_rms_off = [float(x["csp_rmsd_official"]) for x in gens if x["csp_matched_official"] and x["csp_rmsd_official"] is not None]
        any_m = len(k_rms) > 0
        any_m_off = len(k_rms_off) > 0
        pk_match_flags.append(any_m)
        pk_match_off_flags.append(any_m_off)
        pk_cdvae_any_flags.append(any(x["cdvae_valid"] for x in gens))
        if any_m:
            pk_min_rmsds.append(min(k_rms))
        if any_m_off:
            pk_min_rmsds_off.append(min(k_rms_off))

        compound_records.append(
            {
                "name": entry["name"],
                "pass1": g0,
                "passk_matched": any_m,
                "passk_min_rmsd": min(k_rms) if any_m else None,
                "passk_matched_official": any_m_off,
                "passk_min_rmsd_official": min(k_rms_off) if any_m_off else None,
                "passk_cdvae_valid_count": sum(1 for x in gens if x["cdvae_valid"]),
                "passk_struct_valid_count": sum(1 for x in gens if x["struct_valid_cdvae"]),
                "passk_valid_count": sum(1 for x in gens if x["valid"]) if full_checks_on_all else (1 if g0["valid"] else 0),
            }
        )

    n = max(n_prompts, 1)
    n_gt = max(n_with_gt, 1)
    g0_list = [r["pass1"] for r in compound_records]
    total_gens = len(val_results)
    total_new_tokens = int(sum(new_counts))

    wdist_density = (
        float(wasserstein_distance(gen_densities, gt_densities))
        if (len(gen_densities) >= 2 and len(gt_densities) >= 2)
        else None
    )

    k_valid = sum(p1_valid_flags)
    k_cdvae = sum(p1_cdvae_valid_flags)
    k_m1 = sum(p1_match_flags)
    k_m1_off = sum(p1_match_off_flags)
    k_mk = sum(pk_match_flags)
    k_mk_off = sum(pk_match_off_flags)

    summary: Dict[str, object] = {
        "n_prompts": n_prompts,
        "num_gens": num_gens,
        "total_generated_cifs": total_gens,
        # Pass@1 Crystallographic Validity
        "sensible_rate": 100.0 * sum(r["sensible"] for r in g0_list) / n,
        "parseable_rate": 100.0 * sum(r["parseable"] for r in g0_list) / n,
        "formula_consistent_rate": 100.0 * sum(r["formula_consistent"] for r in g0_list) / n,
        "multiplicity_consistent_rate": 100.0 * sum(r["multiplicity_consistent"] for r in g0_list) / n,
        "space_group_consistent_rate": 100.0 * sum(r["space_group_consistent"] for r in g0_list) / n,
        "bond_reasonable_rate": 100.0 * sum(r["bond_lengths_reasonable"] for r in g0_list) / n,
        "avg_bond_score": float(np.mean([r["bond_length_score"] for r in g0_list])),
        "valid_rate": 100.0 * k_valid / n,
        "valid_ci95": list(wilson_ci(k_valid, n_prompts)),
        # CDVAE / SMACT Validity
        "struct_valid_cdvae_rate": 100.0 * sum(r["struct_valid_cdvae"] for r in g0_list) / n,
        "comp_valid_smact_rate": 100.0 * sum(r["comp_valid_smact"] for r in g0_list) / n,
        "cdvae_valid_rate": 100.0 * k_cdvae / n,
        "cdvae_valid_ci95": list(wilson_ci(k_cdvae, n_prompts)),
        "pooled_struct_valid_rate": 100.0 * sum(r["struct_valid_cdvae"] for r in val_results) / max(total_gens, 1),
        "pooled_comp_valid_smact_rate": 100.0 * sum(r["comp_valid_smact"] for r in val_results) / max(total_gens, 1),
        "pooled_cdvae_valid_rate": 100.0 * sum(r["cdvae_valid"] for r in val_results) / max(total_gens, 1),
        "pooled_valid_rate": (
            100.0 * sum(r["valid"] for r in val_results) / max(total_gens, 1)
            if full_checks_on_all
            else None
        ),
        # CSP Match Rate (Pass@1 & Pass@k)
        "csp_match_rate_at_1": (100.0 * k_m1 / n_gt) if n_with_gt > 0 else None,
        "csp_match_at_1_ci95": list(wilson_ci(k_m1, n_with_gt)) if n_with_gt > 0 else None,
        "csp_mean_rmsd_at_1": float(np.mean(p1_rmsds)) if p1_rmsds else None,
        "csp_match_rate_official_at_1": (100.0 * k_m1_off / n_gt) if n_with_gt > 0 else None,
        "csp_match_official_at_1_ci95": list(wilson_ci(k_m1_off, n_with_gt)) if n_with_gt > 0 else None,
        "csp_mean_rmsd_official_at_1": float(np.mean(p1_rmsds_off)) if p1_rmsds_off else None,
        "csp_match_rate_at_k": (100.0 * k_mk / n_gt) if n_with_gt > 0 else None,
        "csp_match_at_k_ci95": list(wilson_ci(k_mk, n_with_gt)) if n_with_gt > 0 else None,
        "csp_min_rmsd_at_k": float(np.mean(pk_min_rmsds)) if pk_min_rmsds else None,
        "csp_match_rate_official_at_k": (100.0 * k_mk_off / n_gt) if n_with_gt > 0 else None,
        "csp_match_official_at_k_ci95": list(wilson_ci(k_mk_off, n_with_gt)) if n_with_gt > 0 else None,
        "csp_min_rmsd_official_at_k": float(np.mean(pk_min_rmsds_off)) if pk_min_rmsds_off else None,
        # Distribution & Speed
        "wdist_density": wdist_density,
        "median_vol_rel_err": float(np.median(vol_errs)) if vol_errs else None,
        "avg_new_tokens": float(total_new_tokens / max(total_gens, 1)),
        "avg_sec_per_cif_gen": float(gen_elapsed / max(total_gens, 1)),
        "tokens_per_sec": float(total_new_tokens / max(gen_elapsed, 1e-6)),
        "gen_time_s": float(gen_elapsed),
        "val_time_s": float(val_elapsed),
    }

    return summary, compound_records
