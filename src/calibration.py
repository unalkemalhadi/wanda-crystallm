"""
Calibration & evaluation data utilities for CrystaLLM Wanda pruning:
  - Zero-leakage streaming sampler from cifs_v1_train.tar.gz / cifs_v1_val.tar.gz
  - Stratified CIF sampling over (n_elements, crystal_system, token_length_bin)
  - Calibration Mode 1: Individual unpadded CIF sequences (exact inference distribution)
  - Calibration Mode 2: Packed block_size sequences (exact training stream distribution)
"""

from __future__ import annotations

import gzip
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .model_utils import CIFTokenizer


def clean_cif_for_tokenization(cif_str: str) -> str:
    """Match CrystaLLM/bin/tokenize_cifs.py preprocessing verbatim."""
    lines = cif_str.replace("\r\n", "\n").split("\n")
    cif_lines = []
    for line in lines:
        line = line.strip()
        if len(line) > 0 and not line.startswith("#") and "pymatgen" not in line:
            cif_lines.append(line)
    cif_lines.append("\n")
    return "\n".join(cif_lines)


def _sg_num_to_crystal_system(sg_num: int) -> str:
    if 1 <= sg_num <= 2:
        return "triclinic"
    if 3 <= sg_num <= 15:
        return "monoclinic"
    if 16 <= sg_num <= 74:
        return "orthorhombic"
    if 75 <= sg_num <= 142:
        return "tetragonal"
    if 143 <= sg_num <= 167:
        return "trigonal"
    if 168 <= sg_num <= 194:
        return "hexagonal"
    if 195 <= sg_num <= 230:
        return "cubic"
    return "other"


def extract_cif_strata_metadata(cif_str: str, n_tokens: int) -> Dict[str, object]:
    """Extract fast regex-based crystallographic metadata for stratified sampling."""
    # Number of distinct chemical elements
    m_sum = re.search(r"_chemical_formula_sum\s+'?([^'\n]+)'?", cif_str)
    if m_sum:
        elems = set(re.findall(r"([A-Z][a-z]?)", m_sum.group(1)))
    else:
        m_data = re.search(r"data_([A-Za-z0-9]+)", cif_str)
        elems = set(re.findall(r"([A-Z][a-z]?)", m_data.group(1))) if m_data else set()
    n_elem = len(elems)
    if n_elem <= 1:
        elem_bin = "1_unary"
    elif n_elem == 2:
        elem_bin = "2_binary"
    elif n_elem == 3:
        elem_bin = "3_ternary"
    else:
        elem_bin = "4+_quaternary"

    # Crystal system from International Tables number
    m_sg = re.search(r"_symmetry_Int_Tables_number\s+(\d+)", cif_str)
    if m_sg:
        crystal_sys = _sg_num_to_crystal_system(int(m_sg.group(1)))
    else:
        crystal_sys = "unknown"

    # Token length bucket
    if n_tokens < 240:
        len_bin = "short(<240)"
    elif n_tokens < 450:
        len_bin = "medium(240-449)"
    else:
        len_bin = "long(>=450)"

    return {
        "n_elem": n_elem,
        "elem_bin": elem_bin,
        "crystal_system": crystal_sys,
        "n_tokens": n_tokens,
        "len_bin": len_bin,
    }


def load_or_build_cif_pool(
    tar_path: Path,
    cache_path: Path,
    tokenizer: CIFTokenizer,
    pool_size: int = 8000,
    stride: int = 1,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """
    Stream CIFs from a .tar.gz archive (without loading all 2M files into RAM),
    tokenize and annotate metadata, and cache to a compact .jsonl.gz file.
    """
    if cache_path.exists():
        pool: List[Dict[str, object]] = []
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            for line in f:
                pool.append(json.loads(line))
        if len(pool) >= pool_size:
            return pool[:pool_size]

    if not tar_path.exists():
        raise FileNotFoundError(f"CIF archive not found: {tar_path}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pool = []
    seen = 0

    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".cif"):
                continue
            seen += 1
            if stride > 1 and (seen - 1) % stride != 0:
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            raw = f.read().decode("utf-8", errors="ignore")
            cif_clean = clean_cif_for_tokenization(raw)
            token_ids = tokenizer.encode(tokenizer.tokenize_cif(cif_clean))
            if len(token_ids) < 20:
                continue
            meta = extract_cif_strata_metadata(cif_clean, len(token_ids))
            pool.append(
                {
                    "id": Path(member.name).stem,
                    "cif": cif_clean,
                    "token_ids": token_ids,
                    **meta,
                }
            )
            if len(pool) >= pool_size:
                break

    # Deterministic shuffle before caching so pool slices are representative
    rng = random.Random(seed)
    rng.shuffle(pool)

    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        for item in pool:
            f.write(json.dumps(item) + "\n")

    return pool


def stratified_sample_cifs(
    pool: Sequence[Dict[str, object]],
    n_samples: int,
    seed: int = 0,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """
    Proportional stratified sampling across (elem_bin, crystal_system, len_bin)
    with a minimum representation guarantee for non-empty strata.
    """
    if n_samples >= len(pool):
        chosen = list(pool)
        return chosen, summarize_strata(chosen)

    rng = random.Random(seed)
    strata: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for item in pool:
        key = (str(item["elem_bin"]), str(item["crystal_system"]), str(item["len_bin"]))
        strata[key].append(item)

    # Sort stratum keys deterministically, shuffle items inside each stratum
    keys = sorted(strata.keys())
    for k in keys:
        rng.shuffle(strata[k])

    total = len(pool)
    # Allocate counts proportionally with floor >= 1 for sufficiently populated strata
    raw_alloc = {k: (len(strata[k]) / total) * n_samples for k in keys}
    alloc: Dict[Tuple[str, str, str], int] = {}
    for k in keys:
        c = int(raw_alloc[k])
        if c == 0 and len(strata[k]) >= 3:
            c = 1
        alloc[k] = min(c, len(strata[k]))

    # Adjust total to match exact n_samples via largest remainders
    cur = sum(alloc.values())
    if cur < n_samples:
        remainders = sorted(
            keys, key=lambda k: (raw_alloc[k] - alloc[k], len(strata[k])), reverse=True
        )
        for k in remainders:
            if cur >= n_samples:
                break
            if alloc[k] < len(strata[k]):
                alloc[k] += 1
                cur += 1
    elif cur > n_samples:
        # Trim from strata with largest excess over exact proportional share
        excess = sorted(
            [k for k in keys if alloc[k] > 1],
            key=lambda k: (alloc[k] - raw_alloc[k], alloc[k]),
            reverse=True,
        )
        for k in excess:
            if cur <= n_samples:
                break
            alloc[k] -= 1
            cur -= 1
        # If still over (e.g., many tiny strata), trim smallest strata
        if cur > n_samples:
            tiny = sorted([k for k in keys if alloc[k] > 0], key=lambda k: raw_alloc[k])
            for k in tiny:
                if cur <= n_samples:
                    break
                alloc[k] -= 1
                cur -= 1

    chosen: List[Dict[str, object]] = []
    for k in keys:
        chosen.extend(strata[k][: alloc[k]])

    rng.shuffle(chosen)
    return chosen, summarize_strata(chosen)


def summarize_strata(items: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Return compact distribution statistics for reporting."""
    lens = [int(x["n_tokens"]) for x in items]
    return {
        "n_cifs": len(items),
        "total_tokens": int(sum(lens)),
        "mean_tokens": float(sum(lens) / max(len(lens), 1)),
        "min_tokens": int(min(lens)) if lens else 0,
        "max_tokens": int(max(lens)) if lens else 0,
        "elem_bins": dict(sorted(Counter(str(x["elem_bin"]) for x in items).items())),
        "crystal_systems": dict(sorted(Counter(str(x["crystal_system"]) for x in items).items())),
        "len_bins": dict(sorted(Counter(str(x["len_bin"]) for x in items).items())),
    }


def build_calibration_tensors(
    cif_items: Sequence[Dict[str, object]],
    block_size: int,
    mode: str = "individual",
) -> Tuple[List[torch.Tensor], Dict[str, int]]:
    """
    Convert selected calibration CIFs into input token tensors (no padding!):
      - mode == 'individual': Mod 1 — each CIF passed individually at its real length
        (truncated at block_size only if longer than block_size). Zero PAD tokens.
      - mode == 'packed': Mod 2 — CIFs concatenated into contiguous block_size windows
        (exact training stream format). Zero PAD tokens.
    """
    if mode == "individual":
        tensors: List[torch.Tensor] = []
        total_tokens = 0
        truncated = 0
        for item in cif_items:
            ids = item["token_ids"]
            if len(ids) > block_size:
                ids = ids[:block_size]
                truncated += 1
            if len(ids) < 2:
                continue
            tensors.append(torch.tensor([ids], dtype=torch.long))
            total_tokens += len(ids)
        return tensors, {
            "mode": "individual",
            "n_sequences": len(tensors),
            "total_tokens": total_tokens,
            "n_truncated": truncated,
            "block_size": block_size,
        }

    if mode == "packed":
        stream: List[int] = []
        for item in cif_items:
            stream.extend(item["token_ids"])
        n_full_blocks = len(stream) // block_size
        tensors = []
        for b in range(n_full_blocks):
            chunk = stream[b * block_size : (b + 1) * block_size]
            tensors.append(torch.tensor([chunk], dtype=torch.long))
        # Include trailing remainder if >= 64 tokens so no calibration CIFs are wasted
        rem = stream[n_full_blocks * block_size :]
        if len(rem) >= 64:
            tensors.append(torch.tensor([rem], dtype=torch.long))
        total_tokens = sum(int(t.numel()) for t in tensors)
        return tensors, {
            "mode": "packed",
            "n_sequences": len(tensors),
            "n_full_blocks": n_full_blocks,
            "total_tokens": total_tokens,
            "block_size": block_size,
        }

    raise ValueError(f"Unknown calibration mode: {mode} (expected 'individual' or 'packed')")
