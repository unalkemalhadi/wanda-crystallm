"""
Faithful output-based (per-output / row-wise) Wanda pruning for CrystaLLM (GPT/nanoGPT).
Matches locuslab/wanda (lib/layerwrapper.py & lib/prune.py):
  - Collects per-input-channel activation L2 norm via forward hooks on each block's nn.Linear
    layers (attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj) — excluding wte, wpe, ln_*, lm_head.
  - Metric: S_{i,j} = |W_{i,j}| * sqrt(scaler_row_j)
  - Comparison granularity: per-output neuron (row-wise, dim=-1)
  - Supports unstructured sparsity (0..1) and structured N:M sparsity (4:8, 2:4).
  - Sequential layer-by-layer pruning with zero weight updates: after pruning block l,
    propagates calibration activations through the pruned block l to feed block l+1.
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from .model_utils import GPT, check_sparsity, clone_model


class WrappedLinear:
    """
    Exact counterpart to locuslab/wanda WrappedGPT for nn.Linear layers.
    Accumulates sum of squared input activations per input channel in float64
    (preventing precision drift across variable-length unpadded CIFs).
    """

    def __init__(self, layer: nn.Linear):
        self.layer = layer
        self.rows = layer.weight.data.shape[0]
        self.columns = layer.weight.data.shape[1]
        self.sum_sq = torch.zeros(
            (self.columns,), dtype=torch.float64, device=layer.weight.device
        )
        self.total_tokens = 0
        self.n_batches = 0

    def add_batch(self, inp: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        # inp shape: (B, T, C_in) or (T, C_in).
        # If valid_mask (B, T) bool is provided, strictly exclude PAD positions so
        # padding tokens NEVER contaminate scaler_row.
        if valid_mask is not None:
            inp_2d = inp[valid_mask]
        elif inp.dim() == 2:
            inp_2d = inp
        elif inp.dim() == 3:
            inp_2d = inp.reshape(-1, inp.shape[-1])
        else:
            raise ValueError(f"Unexpected input tensor rank {inp.dim()} for nn.Linear")

        if inp_2d.numel() == 0:
            return
        inp_f = inp_2d.detach().to(torch.float64)
        self.sum_sq += (inp_f * inp_f).sum(dim=0)
        self.total_tokens += int(inp_f.shape[0])
        self.n_batches += 1

    @property
    def scaler_row(self) -> torch.Tensor:
        """
        Mean squared input activation per channel across all calibration tokens.
        Note: sqrt(scaler_row_j) = ||X_j||_2 / sqrt(N_tok). Since 1/sqrt(N_tok) is
        constant across all columns j, ranking S_{i,j} = |W_{i,j}| * sqrt(scaler_row_j)
        along dim=-1 is mathematically identical to locuslab/wanda.
        """
        if self.total_tokens == 0:
            raise RuntimeError("WrappedLinear received 0 tokens before pruning.")
        return (self.sum_sq / float(self.total_tokens)).to(torch.float32)


def compute_wanda_mask_per_output(
    weight: torch.Tensor,
    scaler_row: torch.Tensor,
    sparsity_ratio: float = 0.0,
    prune_n: int = 0,
    prune_m: int = 0,
) -> torch.Tensor:
    """
    Compute boolean mask (True = prune to 0) using output-based (row-wise) Wanda metric.
    Exact match to locuslab/wanda lib/prune.py (unstructured & N:M structured).
    """
    w_metric = torch.abs(weight.data.float()) * torch.sqrt(
        scaler_row.to(weight.device).float().reshape(1, -1)
    )
    c_out, c_in = w_metric.shape

    if prune_n != 0:
        assert prune_m > 0 and prune_n < prune_m, f"Invalid N:M = {prune_n}:{prune_m}"
        assert c_in % prune_m == 0, f"in_features={c_in} not divisible by M={prune_m}"
        # Vectorized exact equivalent of Wanda's block-wise torch.topk(..., dim=1, largest=False)
        n_groups = c_in // prune_m
        blocks = w_metric.view(c_out, n_groups, prune_m)
        _, prune_idx = torch.topk(blocks, k=prune_n, dim=-1, largest=False)
        mask_blocks = torch.zeros_like(blocks, dtype=torch.bool)
        mask_blocks.scatter_(-1, prune_idx, True)
        return mask_blocks.view(c_out, c_in)

    if sparsity_ratio <= 0.0:
        return torch.zeros_like(w_metric, dtype=torch.bool)

    k_prune = int(c_in * sparsity_ratio)
    if k_prune <= 0:
        return torch.zeros_like(w_metric, dtype=torch.bool)

    sort_res = torch.sort(w_metric, dim=-1, stable=True)
    indices = sort_res.indices[:, :k_prune]
    mask = torch.zeros_like(w_metric, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    return mask


def _find_block_linears(block: nn.Module) -> Dict[str, nn.Linear]:
    return {name: mod for name, mod in block.named_modules() if isinstance(mod, nn.Linear)}


def _compute_initial_hidden_states(
    model: GPT, cal_tensors: Sequence[torch.Tensor], device: torch.device
) -> List[torch.Tensor]:
    """Compute layer-0 hidden inputs (wte + wpe) for every calibration sequence."""
    inps: List[torch.Tensor] = []
    for seq in cal_tensors:
        idx = seq.to(device)
        t = idx.size(1)
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        h = model.transformer.wte(idx) + model.transformer.wpe(pos)
        inps.append(h)
    return inps


def _forward_block_batched(block: nn.Module, inps: Sequence[torch.Tensor], pack_batch: int = 8) -> List[torch.Tensor]:
    """
    Run block forward over calibration hidden states.
    Groups equal-length sequences into mini-batches (massive BLAS speedup for Mode 2 packed blocks,
    and also speeds up identical-length Mode 1 sequences) with ZERO padding!
    """
    outs: List[torch.Tensor] = [None] * len(inps)  # type: ignore
    by_len: Dict[int, List[int]] = {}
    for i, h in enumerate(inps):
        by_len.setdefault(int(h.size(1)), []).append(i)

    for seq_len, indices in by_len.items():
        for start in range(0, len(indices), pack_batch):
            chunk = indices[start : start + pack_batch]
            if len(chunk) == 1:
                outs[chunk[0]] = block(inps[chunk[0]])
            else:
                batch_h = torch.cat([inps[i] for i in chunk], dim=0)
                batch_out = block(batch_h)
                for bi, orig_i in enumerate(chunk):
                    outs[orig_i] = batch_out[bi : bi + 1]
    return outs


@torch.no_grad()
def prune_crystallm_wanda(
    dense_model: GPT,
    cal_tensors: Sequence[torch.Tensor],
    sparsity_ratio: float = 0.0,
    sparsity_type: str = "unstructured",
    pack_batch: int = 8,
) -> Tuple[GPT, Dict[str, object]]:
    """
    Apply sequential layer-by-layer output-based Wanda pruning to a clone of `dense_model`.
    Args:
      - sparsity_type: 'unstructured', '4:8', or '2:4'
      - sparsity_ratio: float in [0.0, 1.0) (for 4:8 and 2:4 automatically corresponds to 0.5)
    Returns (pruned_model, prune_metadata).
    """
    t0 = time.perf_counter()
    prune_n, prune_m = 0, 0
    if sparsity_type != "unstructured":
        parts = sparsity_type.split(":")
        assert len(parts) == 2, f"Invalid sparsity_type: {sparsity_type}"
        prune_n, prune_m = int(parts[0]), int(parts[1])
        sparsity_ratio = prune_n / prune_m

    model = clone_model(dense_model)
    model.eval()
    device = next(model.parameters()).device

    if sparsity_type == "unstructured" and sparsity_ratio <= 0.0:
        stats = check_sparsity(model)
        return model, {
            "method": "dense",
            "sparsity_type": "dense",
            "target_sparsity": 0.0,
            "actual_linear_sparsity": stats["linear_sparsity"],
            "overall_sparsity": stats["overall_sparsity"],
            "prune_time_s": 0.0,
            "sparsity_stats": stats,
        }

    # Layer-0 inputs
    inps = _compute_initial_hidden_states(model, cal_tensors, device=device)

    for layer_idx, block in enumerate(model.transformer.h):
        subset = _find_block_linears(block)
        wrapped = {name: WrappedLinear(mod) for name, mod in subset.items()}

        handles = []

        def make_hook(layer_name: str):
            def hook_fn(_module, module_inp, _module_out):
                wrapped[layer_name].add_batch(module_inp[0])
            return hook_fn

        for name, mod in subset.items():
            handles.append(mod.register_forward_hook(make_hook(name)))

        # 1. Collect input activation norms on unpruned block
        _forward_block_batched(block, inps, pack_batch=pack_batch)

        for h in handles:
            h.remove()

        # 2. Prune each linear layer in the block using output-based Wanda (no weight update)
        for name, mod in subset.items():
            mask = compute_wanda_mask_per_output(
                weight=mod.weight,
                scaler_row=wrapped[name].scaler_row,
                sparsity_ratio=sparsity_ratio,
                prune_n=prune_n,
                prune_m=prune_m,
            )
            mod.weight.data[mask] = 0.0

        # 3. Propagate calibration activations through the PRUNED block to feed next layer
        if layer_idx + 1 < len(model.transformer.h):
            inps = _forward_block_batched(block, inps, pack_batch=pack_batch)

    elapsed = time.perf_counter() - t0
    stats = check_sparsity(model)
    return model, {
        "method": "wanda_per_output_seq",
        "sparsity_type": sparsity_type,
        "target_sparsity": float(sparsity_ratio),
        "prune_n": prune_n,
        "prune_m": prune_m,
        "actual_linear_sparsity": float(stats["linear_sparsity"]),
        "overall_sparsity": float(stats["overall_sparsity"]),
        "prune_time_s": float(elapsed),
        "sparsity_stats": stats,
    }


@torch.no_grad()
def collect_wanda_stats_cached(
    dense_model: GPT,
    cal_tensors: Sequence[torch.Tensor],
    batch_size: int = 8,
    return_per_seq_sum_sq: bool = False,
) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[str, object]]:
    """
    Collect per-input-channel activation scaler_row across ALL Transformer linear layers
    in a single forward pass over dense_model.
    Uses length-sorted right-padded causal batching: because causal self-attention never
    attends to future (right-padded) positions, every real token's hidden state at every
    layer is mathematically identical to unbatched batch_size=1 execution, while
    valid_mask strictly excludes all PAD positions from sum_sq.
    """
    t0 = time.perf_counter()
    dense_model.eval()
    device = next(dense_model.parameters()).device

    wrapped: Dict[Tuple[int, str], WrappedLinear] = {}
    per_seq_sum_sq: Dict[Tuple[int, str], List[torch.Tensor]] = {}
    current_mask: List[torch.Tensor | None] = [None]
    handles = []

    for li, block in enumerate(dense_model.transformer.h):
        for name, mod in _find_block_linears(block).items():
            key = (li, name)
            w = WrappedLinear(mod)
            wrapped[key] = w
            if return_per_seq_sum_sq:
                per_seq_sum_sq[key] = []

            def make_hook(k=key, wr=w):
                def hook_fn(_module, module_inp, _module_out):
                    inp = module_inp[0]
                    mask = current_mask[0]
                    wr.add_batch(inp, valid_mask=mask)
                    if return_per_seq_sum_sq:
                        # Record each sequence's unpadded sum_sq independently
                        B_cur = inp.shape[0]
                        for bi in range(B_cur):
                            if mask is not None:
                                vec = inp[bi][mask[bi]].detach().to(torch.float64)
                            else:
                                vec = inp[bi].detach().to(torch.float64)
                            per_seq_sum_sq[k].append((vec * vec).sum(dim=0).to(torch.float32).cpu())
                return hook_fn

            handles.append(mod.register_forward_hook(make_hook()))

    # Sort sequences by length to minimize wasted right-padding FLOPs
    order = sorted(range(len(cal_tensors)), key=lambda i: int(cal_tensors[i].size(1)))
    seq_token_counts: List[int] = [int(cal_tensors[i].size(1)) for i in order]

    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        chunk = [cal_tensors[i] for i in chunk_idx]
        lens = [int(t.size(1)) for t in chunk]
        max_len = max(lens)
        B = len(chunk)

        if B == 1 or min(lens) == max_len:
            batch_x = torch.cat(chunk, dim=0).to(device)
            current_mask[0] = None
        else:
            batch_x = torch.zeros((B, max_len), dtype=torch.long, device=device)
            vmask = torch.zeros((B, max_len), dtype=torch.bool, device=device)
            for bi, t in enumerate(chunk):
                L = int(t.size(1))
                batch_x[bi, :L] = t[0]
                vmask[bi, :L] = True
            current_mask[0] = vmask

        # Forward only through transformer blocks (skip lm_head)
        pos = torch.arange(0, max_len, dtype=torch.long, device=device).unsqueeze(0)
        x = dense_model.transformer.wte(batch_x) + dense_model.transformer.wpe(pos)
        for block in dense_model.transformer.h:
            x = block(x)

    for h in handles:
        h.remove()

    scaler_dict = {k: w.scaler_row.cpu() for k, w in wrapped.items()}
    elapsed = time.perf_counter() - t0
    meta: Dict[str, object] = {
        "collect_time_s": float(elapsed),
        "n_sequences": len(cal_tensors),
        "total_tokens": int(next(iter(wrapped.values())).total_tokens),
        "batch_size": batch_size,
    }
    if return_per_seq_sum_sq:
        # Restore original sequence order for per_seq_sum_sq
        inv_order = [0] * len(order)
        for pos_i, orig_i in enumerate(order):
            inv_order[orig_i] = pos_i
        reordered = {
            k: torch.stack([lst[inv_order[i]] for i in range(len(order))], dim=0)
            for k, lst in per_seq_sum_sq.items()
        }
        meta["per_seq_sum_sq"] = reordered
        meta["per_seq_tokens"] = [int(t.size(1)) for t in cal_tensors]

    return scaler_dict, meta


@torch.no_grad()
def prune_crystallm_wanda_from_cache(
    dense_model: GPT,
    scaler_dict: Dict[Tuple[int, str], torch.Tensor],
    sparsity_ratio: float = 0.0,
    sparsity_type: str = "unstructured",
) -> Tuple[GPT, Dict[str, object]]:
    """
    Instantly apply output-based Wanda pruning to a clone of dense_model using
    pre-collected scaler_row stats (identical ranking to 1-pass Wanda; <0.2s per config).
    """
    t0 = time.perf_counter()
    prune_n, prune_m = 0, 0
    if sparsity_type not in ("dense", "unstructured"):
        parts = sparsity_type.split(":")
        assert len(parts) == 2, f"Invalid sparsity_type: {sparsity_type}"
        prune_n, prune_m = int(parts[0]), int(parts[1])
        sparsity_ratio = prune_n / prune_m

    model = clone_model(dense_model)
    model.eval()

    if sparsity_type == "dense" or (sparsity_type == "unstructured" and sparsity_ratio <= 0.0):
        stats = check_sparsity(model)
        return model, {
            "method": "dense",
            "sparsity_type": "dense",
            "target_sparsity": 0.0,
            "actual_linear_sparsity": float(stats["linear_sparsity"]),
            "overall_sparsity": float(stats["overall_sparsity"]),
            "prune_time_s": 0.0,
            "sparsity_stats": stats,
        }

    for li, block in enumerate(model.transformer.h):
        for name, mod in _find_block_linears(block).items():
            mask = compute_wanda_mask_per_output(
                weight=mod.weight,
                scaler_row=scaler_dict[(li, name)],
                sparsity_ratio=sparsity_ratio,
                prune_n=prune_n,
                prune_m=prune_m,
            )
            mod.weight.data[mask] = 0.0

    elapsed = time.perf_counter() - t0
    stats = check_sparsity(model)
    return model, {
        "method": "wanda_per_output",
        "sparsity_type": sparsity_type,
        "target_sparsity": float(sparsity_ratio),
        "prune_n": prune_n,
        "prune_m": prune_m,
        "actual_linear_sparsity": float(stats["linear_sparsity"]),
        "overall_sparsity": float(stats["overall_sparsity"]),
        "prune_time_s": float(elapsed),
        "sparsity_stats": stats,
    }
