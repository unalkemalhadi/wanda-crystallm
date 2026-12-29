"""
Comprehensive benchmark suite for CrystaLLM Wanda pruning:
  1. Language modeling: Test PPL, Digit PPL, Atom PPL, Keyword PPL, SpaceGroup PPL
  2. CrystaLLM Paper Validity Suite (evaluate_cifs.py exact criteria):
     Sensible, Parseable, Formula Consistency, Multiplicity Consistency,
     Space Group Consistency, Bond Length Score & Reasonable %, Overall Valid %
  3. Modern Crystal Generation & CSP Benchmarks (CDVAE / DiffCSP / MatterGen):
     - Structural Validity (min interatomic dist >= 0.5 A, volume >= 0.1 A^3)
     - Cell Volume Physics Consistency (relative error |V_stated - V_implied| / V_implied)
     - CSP Structure Recovery (StructureMatcher Match Rate & Mean RMSD vs Ground Truth)
     - Structural Uniqueness (MatterGen tolerances: ltol=0.2, stol=0.3, angle_tol=5.0)
     - Density Distribution Fidelity (Wasserstein distance vs Ground Truth)
"""

from __future__ import annotations

import csv
import gzip
import itertools
import math
import multiprocessing as mp
import pickle
import re
import tarfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest, wasserstein_distance

from .calibration import clean_cif_for_tokenization
from .model_utils import CIFTokenizer, GPT, generate_cifs_batched

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Held-out Test PPL + Token-Category Loss Breakdown
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_ppl_suite(
    model: GPT,
    tokenizer: CIFTokenizer,
    token_sequences: Sequence[Sequence[int]],
    max_seq_len: Optional[int] = None,
    batch_size: int = 8,
) -> Dict[str, float]:
    """
    Evaluate held-out CIF perplexity with fine-grained token-type loss breakdown:
      - Overall (all tokens)
      - Numeric digits (0-9: coordinates, lattice lengths/angles)
      - Chemical elements (atoms)
      - CIF syntax keywords
      - Space group symbols
    Uses length-sorted right-padded causal batching (targets=-100 on pad), which is
    mathematically identical to batch_size=1 due to causal attention masking.
    """
    model.eval()
    device = next(model.parameters()).device
    if max_seq_len is None:
        max_seq_len = model.config.block_size

    t2i = tokenizer.token_to_id
    digit_ids = torch.tensor([t2i[str(d)] for d in range(10)], dtype=torch.long)
    atom_ids = torch.tensor([t2i[a] for a in tokenizer.atoms() if a in t2i], dtype=torch.long)
    kw_ids = torch.tensor([t2i[k] for k in tokenizer.keywords() if k in t2i], dtype=torch.long)
    sg_ids = torch.tensor(
        [t2i[sg + "_sg"] for sg in tokenizer.space_groups() if (sg + "_sg") in t2i],
        dtype=torch.long,
    )

    sums = {"all": 0.0, "digit": 0.0, "atom": 0.0, "keyword": 0.0, "sg": 0.0}
    counts = {"all": 0, "digit": 0, "atom": 0, "keyword": 0, "sg": 0}

    valid_seqs = [seq[:max_seq_len] for seq in token_sequences if len(seq) >= 2]
    valid_seqs.sort(key=len)

    for start in range(0, len(valid_seqs), batch_size):
        chunk = valid_seqs[start : start + batch_size]
        B = len(chunk)
        max_t = max(len(s) - 1 for s in chunk)
        x = torch.zeros((B, max_t), dtype=torch.long, device=device)
        y = torch.full((B, max_t), -100, dtype=torch.long, device=device)
        for bi, s in enumerate(chunk):
            L = len(s) - 1
            x[bi, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
            y[bi, :L] = torch.tensor(s[1:], dtype=torch.long, device=device)

        # Forward full sequence logits directly
        pos = torch.arange(0, max_t, dtype=torch.long, device=device).unsqueeze(0)
        h = model.transformer.wte(x) + model.transformer.wpe(pos)
        for block in model.transformer.h:
            h = block(h)
        h = model.transformer.ln_f(h)
        logits = model.lm_head(h)

        y_flat = y.view(-1)
        valid_pos = y_flat != -100
        tok_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1))[valid_pos],
            y_flat[valid_pos],
            reduction="none",
        ).to("cpu")
        y_real = y_flat[valid_pos].to("cpu")

        sums["all"] += float(tok_loss.sum().item())
        counts["all"] += int(tok_loss.numel())

        for key, id_tensor in (
            ("digit", digit_ids),
            ("atom", atom_ids),
            ("keyword", kw_ids),
            ("sg", sg_ids),
        ):
            mask = torch.isin(y_real, id_tensor)
            if mask.any():
                sums[key] += float(tok_loss[mask].sum().item())
                counts[key] += int(mask.sum().item())

    def _pack(key: str) -> Tuple[float, float]:
        if counts[key] == 0:
            return float("nan"), float("nan")
        loss = sums[key] / counts[key]
        ppl = math.exp(min(loss, 50.0))
        return float(loss), float(ppl)

    all_loss, all_ppl = _pack("all")
    dig_loss, dig_ppl = _pack("digit")
    atm_loss, atm_ppl = _pack("atom")
    kw_loss, kw_ppl = _pack("keyword")
    sg_loss, sg_ppl = _pack("sg")

    return {
        "loss": all_loss,
        "ppl": all_ppl,
        "digit_loss": dig_loss,
        "digit_ppl": dig_ppl,
        "atom_loss": atm_loss,
        "atom_ppl": atm_ppl,
        "keyword_loss": kw_loss,
        "keyword_ppl": kw_ppl,
        "sg_loss": sg_loss,
        "sg_ppl": sg_ppl,
        "n_sequences": len(token_sequences),
        "n_tokens": counts["all"],
        "n_digit_tokens": counts["digit"],
    }


# ---------------------------------------------------------------------------
# 2. CIF Parsing, Symmetry Expansion & Ground-Truth Loaders
# ---------------------------------------------------------------------------

def _is_sensible(cif_str: str, length_lo=0.5, length_hi=1000.0, angle_lo=10.0, angle_hi=170.0) -> bool:
    lengths = re.findall(r"_cell_length_[abc]\s+([\d\.]+)", cif_str)
    angles = re.findall(r"_cell_angle_(?:alpha|beta|gamma)\s+([\d\.]+)", cif_str)
    if len(lengths) < 3 or len(angles) < 3:
        return False
    try:
        for s in lengths[:3]:
            v = float(s)
            if not (length_lo <= v <= length_hi):
                return False
        for s in angles[:3]:
            v = float(s)
            if not (angle_lo <= v <= angle_hi):
                return False
    except ValueError:
        return False
    return True


def _extract_space_group(cif_str: str) -> Optional[str]:
    m = re.search(r"_symmetry_space_group_name_H-M\s+('([^']+)'|(\S+))", cif_str)
    if not m:
        return None
    return m.group(2) if m.group(2) else m.group(3)


def _extract_data_formula(cif_str: str) -> Optional[str]:
    m = re.search(r"data_([A-Za-z0-9]+)\n", cif_str)
    return m.group(1) if m else None


def _extract_numeric_prop(cif_str: str, tag: str) -> Optional[float]:
    m = re.search(rf"{re.escape(tag)}\s+([\d\.eE\+\-]+)", cif_str)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _replace_symmetry_operators(cif_str: str, space_group_symbol: str) -> str:
    from pymatgen.core.operations import SymmOp
    from pymatgen.io.cif import CifBlock
    from pymatgen.symmetry.groups import SpaceGroup

    sg = SpaceGroup(space_group_symbol)
    ops = []
    for op in sg.symmetry_ops:
        sym = SymmOp.from_rotation_and_translation(op.rotation_matrix, op.translation_vector)
        ops.append(sym.as_xyz_str() if hasattr(sym, "as_xyz_str") else sym.as_xyz_string())
    data = {
        "_symmetry_equiv_pos_site_id": [str(i) for i in range(1, len(ops) + 1)],
        "_symmetry_equiv_pos_as_xyz": ops,
    }
    symm_block = str(
        CifBlock(data, [["_symmetry_equiv_pos_site_id", "_symmetry_equiv_pos_as_xyz"]], "")
    ).replace("data_\n", "")
    pattern = r"(loop_\n_symmetry_equiv_pos_site_id\n_symmetry_equiv_pos_as_xyz\n1 'x, y, z')"
    return re.sub(pattern, symm_block, cif_str)


def _parse_cif_dict(cif_str: str) -> dict:
    from pymatgen.io.cif import CifParser

    if hasattr(CifParser, "from_str"):
        parser = CifParser.from_str(cif_str)
    else:
        parser = CifParser.from_string(cif_str)
    return parser.as_dict()


def cif_to_expanded_structure(raw_cif: str):
    """Expand P1-placeholder symmetry ops and parse into a pymatgen Structure."""
    from pymatgen.core import Structure

    cif = raw_cif.replace("\r\n", "\n")
    sg_sym = _extract_space_group(cif)
    if sg_sym is not None and sg_sym != "P 1":
        cif = _replace_symmetry_operators(cif, sg_sym)
    return Structure.from_str(cif, fmt="cif"), cif


def _iter_test_cif_records(archive_path: Path):
    """Yield (stem_name, raw_cif_str) from either .tar.gz or CrystaLLM's .pkl.gz/.pkl."""
    name_lower = archive_path.name.lower()
    if name_lower.endswith(".pkl.gz"):
        with gzip.open(archive_path, "rb") as f:
            records = pickle.load(f)
        for cif_id, raw_cif in records:
            yield Path(str(cif_id)).stem, raw_cif
    elif name_lower.endswith(".pkl"):
        with open(archive_path, "rb") as f:
            records = pickle.load(f)
        for cif_id, raw_cif in records:
            yield Path(str(cif_id)).stem, raw_cif
    else:
        with tarfile.open(archive_path, "r:gz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".cif"):
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                yield Path(member.name).stem, f.read().decode("utf-8", errors="ignore")


def load_test_cifs_for_eval(
    tar_path: Path,
    tokenizer: CIFTokenizer,
    n_ppl: int = 300,
    n_csp: int = 40,
) -> Tuple[List[List[int]], List[Dict[str, object]]]:
    """
    Load held-out test CIFs from cifs_v1_test.tar.gz (or exact equivalent cifs_v1_test.pkl.gz):
      - `n_ppl` tokenized sequences for Test PPL & Digit PPL
      - `n_csp` prompts (formula + space group) paired with ground-truth pymatgen Structures
        for crystallographic validity & CSP Match Rate / RMSD evaluation.
    """
    if not tar_path.exists():
        raise FileNotFoundError(f"Test archive not found: {tar_path}")

    pattern = re.compile(
        r"(data_[^\n]*\n)loop_[\s\S]*?(_symmetry_space_group_name_H-M[^\n]*\n)", re.MULTILINE
    )
    ppl_seqs: List[List[int]] = []
    csp_entries: List[Dict[str, object]] = []
    max_needed = max(n_ppl, n_csp * 2)

    for stem_name, raw_cif in _iter_test_cif_records(tar_path):
        cif = clean_cif_for_tokenization(raw_cif)
        if len(ppl_seqs) < n_ppl:
            ids = tokenizer.encode(tokenizer.tokenize_cif(cif))
            if len(ids) >= 10:
                ppl_seqs.append(ids)

        if len(csp_entries) < n_csp:
            m = pattern.search(cif)
            if m:
                prompt = cif[m.start() : m.end()]
                prompt = re.sub(r"^[ \t]+|[ \t]+$", "", prompt, flags=re.MULTILINE)
                try:
                    gt_struct, expanded_cif = cif_to_expanded_structure(cif)
                    if len(gt_struct) <= 120:
                        csp_entries.append(
                            {
                                "name": stem_name,
                                "prompt": prompt,
                                "gt_structure": gt_struct,
                                "gt_cif": expanded_cif,
                                "gt_density": float(gt_struct.density),
                                "gt_formula": gt_struct.composition.reduced_formula,
                            }
                        )
                except Exception:
                    pass

        if len(ppl_seqs) >= n_ppl and len(csp_entries) >= n_csp:
            break
        if len(ppl_seqs) >= max_needed and len(csp_entries) >= n_csp:
            break

    return ppl_seqs, csp_entries


def load_challenge_csp_prompts(
    challenge_dir: Path,
    max_compounds: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Load OOD Challenge Set prompts (with space group) + ground-truth Structures."""
    from pymatgen.core import Structure

    challenge_dir = Path(challenge_dir)
    sub = challenge_dir / "challenge_set_v1"
    if sub.is_dir():
        challenge_dir = sub

    entries: List[Dict[str, object]] = []
    for child in sorted(challenge_dir.iterdir()):
        if not child.is_dir():
            continue
        txt_files = sorted(child.glob("*.txt"))
        if not txt_files:
            continue
        sg_candidates = [
            p
            for p in txt_files
            if ("sg" in p.stem.lower() or "space" in p.stem.lower())
            and "no_sg" not in p.stem.lower()
            and "nosg" not in p.stem.lower()
        ]
        chosen = (
            sg_candidates[0]
            if sg_candidates
            else max(txt_files, key=lambda p: len(p.read_text(encoding="utf-8", errors="ignore")))
        )
        prompt_text = chosen.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n")

        gt_struct = None
        gt_cif = None
        gt_density = None
        gt_formula = None
        cif_files = sorted(child.glob("*.cif"))
        if cif_files:
            try:
                raw_gt = cif_files[0].read_text(encoding="utf-8", errors="ignore")
                gt_struct = Structure.from_str(raw_gt, fmt="cif")
                gt_cif = raw_gt
                gt_density = float(gt_struct.density)
                gt_formula = gt_struct.composition.reduced_formula
            except Exception:
                try:
                    gt_struct, gt_cif = cif_to_expanded_structure(raw_gt)
                    gt_density = float(gt_struct.density)
                    gt_formula = gt_struct.composition.reduced_formula
                except Exception:
                    pass

        entries.append(
            {
                "name": child.name,
                "prompt": prompt_text,
                "gt_structure": gt_struct,
                "gt_cif": gt_cif,
                "gt_density": gt_density,
                "gt_formula": gt_formula,
            }
        )
        if max_compounds is not None and len(entries) >= max_compounds:
            break

    return entries


# ---------------------------------------------------------------------------
# 3. Comprehensive Single-CIF Validation + Modern Benchmarks
# ---------------------------------------------------------------------------

def _structure_validity_cdvae(structure, cutoff: float = 0.5) -> bool:
    """Exact CDVAE / DiffCSP structural validity (min dist >= 0.5 A, vol >= 0.1 A^3)."""
    if structure.volume < 0.1 or len(structure) == 0:
        return False
    if len(structure) == 1:
        return True
    dist_mat = structure.distance_matrix.copy()
    np.fill_diagonal(dist_mat, cutoff + 10.0)
    return bool(dist_mat.min() >= cutoff)


def _bond_length_reasonableness(structure, tolerance: float = 0.32, h_factor: float = 2.5) -> float:
    from pymatgen.analysis.local_env import CrystalNN

    # Safety guard against pathological hallucinated huge cells at 60-70% sparsity
    if len(structure) == 0 or len(structure) > 160:
        return 0.0
    crystal_nn = CrystalNN()
    min_ratio = 1.0 - tolerance
    max_ratio = 1.0 + tolerance
    score = 0
    bond_count = 0

    for i, site in enumerate(structure):
        bonded_sites = crystal_nn.get_nn_info(structure, i)
        for info in bonded_sites:
            j = info["site_index"]
            if i == j:
                continue
            other = info["site"]
            dist = site.distance(other)
            is_h = "H" in (site.specie.symbol, other.specie.symbol)
            en_diff = abs(site.specie.X - other.specie.X)
            if en_diff >= 1.7:
                if site.specie.X < other.specie.X:
                    r1 = site.specie.average_cationic_radius
                    r2 = other.specie.average_anionic_radius
                else:
                    r1 = site.specie.average_anionic_radius
                    r2 = other.specie.average_cationic_radius
                expected = (r1 + r2) if (r1 is not None and r2 is not None) else None
            else:
                r1 = site.specie.atomic_radius
                r2 = other.specie.atomic_radius
                expected = (r1 + r2) if (r1 is not None and r2 is not None) else None

            if expected is None or expected <= 0:
                continue
            ratio = dist / expected
            if is_h:
                if ratio < h_factor:
                    score += 1
            else:
                if min_ratio < ratio < max_ratio:
                    score += 1
            bond_count += 1

    return float(score / bond_count) if bond_count > 0 else 0.0


def validate_cif_comprehensive(
    raw_cif: str,
    gt_structure=None,
    gt_formula: Optional[str] = None,
    csp_matcher=None,
) -> Tuple[Dict[str, object], object]:
    """
    Validate one generated CIF against:
      - CrystaLLM exact validity criteria
      - CDVAE/DiffCSP structural validity & cell volume self-consistency
      - CSP ground-truth StructureMatcher (Match Rate & RMSD)
    Returns (metrics_dict, parsed_pymatgen_structure_or_None).
    """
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
        "volume_rel_err": None,
        "density": None,
        "csp_matched": False,
        "csp_rmsd": None,
        "error": None,
    }
    structure = None

    try:
        cif = raw_cif.replace("\r\n", "\n")
        if not _is_sensible(cif):
            res["error"] = "not_sensible"
            return res, None
        res["sensible"] = True

        sg_sym = _extract_space_group(cif)
        if sg_sym is not None and sg_sym != "P 1":
            cif = _replace_symmetry_operators(cif, sg_sym)

        cif_dict = _parse_cif_dict(cif)
        block_key = next(iter(cif_dict.keys()))
        block = cif_dict[block_key]
        structure = Structure.from_str(cif, fmt="cif")
        if len(structure) == 0 or len(structure) > 250:
            res["error"] = f"abnormal_num_sites_{len(structure)}"
            return res, None
        res["parseable"] = True

        # CDVAE / DiffCSP structural validity & physical density / volume check
        res["struct_valid_cdvae"] = _structure_validity_cdvae(structure)
        res["density"] = float(structure.density)
        stated_vol = _extract_numeric_prop(cif, "_cell_volume")
        if stated_vol is not None and structure.volume > 0:
            res["volume_rel_err"] = float(abs(stated_vol - structure.volume) / structure.volume)

        # 1. Formula consistency
        data_form = _extract_data_formula(cif)
        if data_form and "_chemical_formula_sum" in block and "_chemical_formula_structural" in block:
            f_data = Composition(data_form).reduced_formula
            f_sum = Composition(block["_chemical_formula_sum"]).reduced_formula
            f_struct = Composition(block["_chemical_formula_structural"]).reduced_formula
            res["formula_consistent"] = (f_data == f_sum == f_struct)

        # 2. Atom site multiplicity consistency
        if "_chemical_formula_sum" in block:
            expected_atoms = Composition(block["_chemical_formula_sum"]).as_dict()
            actual_atoms: Dict[str, int] = {}
            if "_atom_site_type_symbol" in block and "_atom_site_symmetry_multiplicity" in block:
                for atom_type, mult in zip(
                    block["_atom_site_type_symbol"], block["_atom_site_symmetry_multiplicity"]
                ):
                    actual_atoms[atom_type] = actual_atoms.get(atom_type, 0) + int(mult)
            res["multiplicity_consistent"] = (expected_atoms == actual_atoms)

        # 3. Space group consistency
        stated_sg = block.get("_symmetry_space_group_name_H-M", "")
        detected_sg = SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_symbol()
        res["space_group_consistent"] = (stated_sg.strip() == detected_sg.strip())

        # 4. Bond length reasonableness (skip CrystalNN if structure has collapsing atoms < 0.3 A)
        if res["struct_valid_cdvae"]:
            bl_score = _bond_length_reasonableness(structure)
        else:
            bl_score = 0.0
        res["bond_length_score"] = bl_score
        res["bond_lengths_reasonable"] = (bl_score >= 1.0 - 1e-9)

        res["valid"] = bool(
            res["formula_consistent"]
            and res["multiplicity_consistent"]
            and res["space_group_consistent"]
            and res["bond_lengths_reasonable"]
        )

        # 5. CSP ground-truth structure recovery (DiffCSP / CrystaLLM benchmark_metrics.py tolerances)
        if gt_structure is not None and csp_matcher is not None and res["struct_valid_cdvae"]:
            try:
                rms_dist = csp_matcher.get_rms_dist(structure, gt_structure)
                if rms_dist is not None:
                    res["csp_matched"] = True
                    res["csp_rmsd"] = float(rms_dist[0])
            except Exception:
                pass

    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"

    return res, structure


def compute_uniqueness(valid_structures: Sequence[object]) -> float:
    """Compute fraction of structurally unique crystals (MatterGen tolerances)."""
    if not valid_structures:
        return 0.0
    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0)
    by_formula: Dict[str, List[object]] = {}
    n_unique = 0
    for s in valid_structures:
        f = s.composition.formula
        group = by_formula.setdefault(f, [])
        if not any(matcher.fit(s, ex) for ex in group):
            group.append(s)
            n_unique += 1
    return 100.0 * n_unique / len(valid_structures)


def evaluate_csp_benchmark(
    model: GPT,
    tokenizer: CIFTokenizer,
    prompt_entries: Sequence[Dict[str, object]],
    max_new_tokens: int = 850,
    temperature: float = 1.0,
    top_k: int = 10,
    base_seed: int = 1337,
    batch_size: int = 8,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """
    Generate 1 CIF per prompt using exact batched KV cache and run the full
    CrystaLLM + CDVAE/DiffCSP benchmark evaluation suite.
    """
    from pymatgen.analysis.structure_matcher import StructureMatcher

    csp_matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

    prompts = [str(e["prompt"]) for e in prompt_entries]
    seeds = [base_seed + i for i in range(len(prompt_entries))]

    gen_texts, new_counts, elapsed = generate_cifs_batched(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seeds=seeds,
        batch_size=batch_size,
    )

    records: List[Dict[str, object]] = []
    valid_structs = []
    gen_densities: List[float] = []
    gt_densities: List[float] = []
    vol_errs: List[float] = []
    rmsds: List[float] = []
    n_with_gt = 0

    for entry, cif_text, n_tok in zip(prompt_entries, gen_texts, new_counts):
        gt_s = entry.get("gt_structure")
        if gt_s is not None:
            n_with_gt += 1
            if entry.get("gt_density") is not None:
                gt_densities.append(float(entry["gt_density"]))

        val, parsed_struct = validate_cif_comprehensive(
            raw_cif=cif_text,
            gt_structure=gt_s,
            gt_formula=entry.get("gt_formula"),
            csp_matcher=csp_matcher,
        )
        if val["valid"] and parsed_struct is not None:
            valid_structs.append(parsed_struct)
        if val["struct_valid_cdvae"] and val["density"] is not None:
            gen_densities.append(float(val["density"]))
        if val["volume_rel_err"] is not None:
            vol_errs.append(float(val["volume_rel_err"]))
        if val["csp_matched"] and val["csp_rmsd"] is not None:
            rmsds.append(float(val["csp_rmsd"]))

        records.append(
            {
                "name": entry["name"],
                "n_new_tokens": int(n_tok),
                **val,
            }
        )

    n = max(len(records), 1)
    total_new_tokens = int(sum(new_counts))
    wdist_density = (
        float(wasserstein_distance(gen_densities, gt_densities))
        if (len(gen_densities) >= 2 and len(gt_densities) >= 2)
        else None
    )

    summary: Dict[str, object] = {
        "n_prompts": len(records),
        "sensible_rate": 100.0 * sum(r["sensible"] for r in records) / n,
        "parseable_rate": 100.0 * sum(r["parseable"] for r in records) / n,
        "formula_consistent_rate": 100.0 * sum(r["formula_consistent"] for r in records) / n,
        "multiplicity_consistent_rate": 100.0 * sum(r["multiplicity_consistent"] for r in records) / n,
        "space_group_consistent_rate": 100.0 * sum(r["space_group_consistent"] for r in records) / n,
        "bond_reasonable_rate": 100.0 * sum(r["bond_lengths_reasonable"] for r in records) / n,
        "valid_rate": 100.0 * sum(r["valid"] for r in records) / n,
        "struct_valid_cdvae_rate": 100.0 * sum(r["struct_valid_cdvae"] for r in records) / n,
        "avg_bond_score": float(np.mean([r["bond_length_score"] for r in records])),
        "csp_match_rate": (100.0 * sum(r["csp_matched"] for r in records) / max(n_with_gt, 1))
        if n_with_gt > 0
        else None,
        "csp_mean_rmsd": float(np.mean(rmsds)) if rmsds else None,
        "unique_of_valid_rate": compute_uniqueness(valid_structs) if valid_structs else 0.0,
        "wdist_density": wdist_density,
        "median_vol_rel_err": float(np.median(vol_errs)) if vol_errs else None,
        "avg_new_tokens": float(total_new_tokens / n),
        "avg_sec_per_cif": float(elapsed / n),
        "tokens_per_sec": float(total_new_tokens / max(elapsed, 1e-6)),
        "total_gen_time_s": float(elapsed),
    }

    return summary, records
