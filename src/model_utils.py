"""
Model loading, sparsity accounting, and exact single/batched KV-cached generation
for CrystaLLM (small & large). Reads CrystaLLM core code read-only from
../crystallm_pruning/CrystaLLM without modifying anything outside wanda_crystallm/.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

WANDA_ROOT = Path(__file__).resolve().parent.parent
MECHINTERP_ROOT = WANDA_ROOT.parent
EXISTING_PRUNING_ROOT = MECHINTERP_ROOT / "crystallm_pruning"
LOCAL_CRYSTALLM_ROOT = MECHINTERP_ROOT / "CrystaLLM"


def _resolve_first_existing(candidates: Sequence[Path], fallback: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return fallback


CRYSTALLM_PKG_DIR = _resolve_first_existing(
    [
        EXISTING_PRUNING_ROOT / "CrystaLLM" / "crystallm",
        LOCAL_CRYSTALLM_ROOT / "crystallm",
    ],
    EXISTING_PRUNING_ROOT / "CrystaLLM" / "crystallm",
)


def _load_crystallm_core():
    if not CRYSTALLM_PKG_DIR.exists():
        raise FileNotFoundError(f"CrystaLLM package not found at {CRYSTALLM_PKG_DIR}")

    if "crystallm" not in sys.modules:
        pkg = types.ModuleType("crystallm")
        pkg.__path__ = [str(CRYSTALLM_PKG_DIR)]
        sys.modules["crystallm"] = pkg

    if "crystallm._tokenizer" not in sys.modules:
        tok_spec = importlib.util.spec_from_file_location(
            "crystallm._tokenizer", CRYSTALLM_PKG_DIR / "_tokenizer.py"
        )
        tok_mod = importlib.util.module_from_spec(tok_spec)
        sys.modules["crystallm._tokenizer"] = tok_mod
        tok_spec.loader.exec_module(tok_mod)
        setattr(sys.modules["crystallm"], "CIFTokenizer", tok_mod.CIFTokenizer)
    else:
        tok_mod = sys.modules["crystallm._tokenizer"]

    if "crystallm._model" not in sys.modules:
        mod_spec = importlib.util.spec_from_file_location(
            "crystallm._model", CRYSTALLM_PKG_DIR / "_model.py"
        )
        model_mod = importlib.util.module_from_spec(mod_spec)
        sys.modules["crystallm._model"] = model_mod
        mod_spec.loader.exec_module(model_mod)
    else:
        model_mod = sys.modules["crystallm._model"]

    return model_mod.GPT, model_mod.GPTConfig, tok_mod.CIFTokenizer


GPT, GPTConfig, CIFTokenizer = _load_crystallm_core()


def resolve_checkpoint_path(model_size: str) -> Path:
    """Resolve checkpoint path for 'small' or 'large' (read-only reuse of existing small/large)."""
    if model_size == "small":
        candidates = [
            WANDA_ROOT / "data" / "crystallm_v1_small" / "ckpt.pt",
            EXISTING_PRUNING_ROOT / "data" / "crystallm_v1_small" / "ckpt.pt",
            LOCAL_CRYSTALLM_ROOT / "crystallm_v1_small" / "ckpt.pt",
        ]
    elif model_size == "large":
        candidates = [
            WANDA_ROOT / "data" / "crystallm_v1_large" / "ckpt.pt",
            EXISTING_PRUNING_ROOT / "data" / "crystallm_v1_large" / "ckpt.pt",
            LOCAL_CRYSTALLM_ROOT / "crystallm_v1_large" / "ckpt.pt",
        ]
    else:
        raise ValueError(f"Unknown model_size: {model_size} (expected 'small' or 'large')")

    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Checkpoint for '{model_size}' not found in: {candidates}")


def resolve_data_paths() -> Dict[str, Path]:
    """Return canonical paths to train, val, test CIF archives and challenge set."""
    test_candidates = [
        EXISTING_PRUNING_ROOT / "data" / "cifs_v1_test.tar.gz",
        WANDA_ROOT / "data" / "cifs_v1_test.tar.gz",
        LOCAL_CRYSTALLM_ROOT / "eval_dropout_ablation" / "data" / "cifs_v1_test.tar.gz",
        LOCAL_CRYSTALLM_ROOT / "eval_dropout_ablation" / "data" / "cifs_v1_test.pkl.gz",
    ]
    challenge_candidates = [
        EXISTING_PRUNING_ROOT / "data" / "challenge_set_v1",
        WANDA_ROOT / "data" / "challenge_set_v1",
        LOCAL_CRYSTALLM_ROOT / "eval_dropout_ablation" / "data" / "challenge_set_v1",
    ]
    return {
        "train_tar": WANDA_ROOT / "data" / "cifs_v1_train.tar.gz",
        "val_tar": WANDA_ROOT / "data" / "cifs_v1_val.tar.gz",
        "test_tar": _resolve_first_existing(test_candidates, test_candidates[0]),
        "challenge_dir": _resolve_first_existing(challenge_candidates, challenge_candidates[0]),
    }


def load_crystallm(ckpt_path: str | Path, device: str = "cpu") -> Tuple[GPT, CIFTokenizer]:
    """Load a CrystaLLM checkpoint on CPU/GPU cleanly."""
    ckpt_path = Path(ckpt_path)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "ckpt.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)

    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model, CIFTokenizer()


def clone_model(model: GPT) -> GPT:
    """Deep-copy model in memory (faster than re-loading disk checkpoint)."""
    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


def get_transformer_linear_modules(model: GPT) -> List[Tuple[int, str, nn.Linear]]:
    """
    Return all prunable nn.Linear layers inside model.transformer.h.
    Explicitly excludes wte, wpe, ln_*, and weight-tied lm_head.
    """
    layers: List[Tuple[int, str, nn.Linear]] = []
    for idx, block in enumerate(model.transformer.h):
        for name, module in block.named_modules():
            if isinstance(module, nn.Linear):
                layers.append((idx, name, module))
    return layers


def check_sparsity(model: GPT) -> Dict[str, object]:
    """
    Compute exact sparsity across all prunable Transformer linear layers
    (matching locuslab/wanda check_sparsity) plus per-layer and full-model stats.
    """
    total_linear_zeros = 0
    total_linear_params = 0
    per_layer: List[Dict[str, object]] = []

    for idx, block in enumerate(model.transformer.h):
        layer_zeros = 0
        layer_params = 0
        sub_stats: Dict[str, float] = {}
        for name, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data
                z = int((w == 0).sum().item())
                n = int(w.numel())
                layer_zeros += z
                layer_params += n
                sub_stats[name] = z / max(n, 1)
        total_linear_zeros += layer_zeros
        total_linear_params += layer_params
        per_layer.append(
            {
                "layer": idx,
                "sparsity": layer_zeros / max(layer_params, 1),
                "zeros": layer_zeros,
                "params": layer_params,
                "submodules": sub_stats,
            }
        )

    # Full model parameter accounting (unique tensors via parameters())
    all_params = sum(p.numel() for p in model.parameters())
    all_zeros = sum(int((p.data == 0).sum().item()) for p in model.parameters())
    non_emb_params = model.get_num_params(non_embedding=True)

    return {
        "linear_sparsity": total_linear_zeros / max(total_linear_params, 1),
        "linear_zeros": total_linear_zeros,
        "linear_params": total_linear_params,
        "total_params": int(all_params),
        "non_emb_params": int(non_emb_params),
        "overall_sparsity": all_zeros / max(all_params, 1),
        "linear_share_of_total": total_linear_params / max(all_params, 1),
        "per_layer": per_layer,
    }


@torch.no_grad()
def _forward_kv_batched(
    model: GPT,
    idx: torch.Tensor,
    pos: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    is_causal: bool = False,
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Exact KV-cached forward pass supporting arbitrary batch sizes and left-padded prefill.
    - idx: (B, T)
    - pos: (B, T) exact per-sequence token positions
    - attn_mask: None (when unpadded) or boolean mask of shape (B, 1, T, K_total) where True = attend
    """
    B, T = idx.size()
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)
    new_past_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for i, block in enumerate(model.transformer.h):
        h = block.ln_1(x)
        attn = block.attn
        C = attn.n_embd
        nh = attn.n_head
        hs = C // nh

        q, k, v = attn.c_attn(h).split(C, dim=2)
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)

        if past_kv is not None:
            pk, pv = past_kv[i]
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_past_kv.append((k, v))

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=(is_causal and attn_mask is None),
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.c_proj(y)
        x = x + block.mlp(block.ln_2(x))

    x = model.transformer.ln_f(x)
    logits = model.lm_head(x[:, [-1], :])
    return logits, new_past_kv


@torch.no_grad()
def verify_batched_kv_equivalence(model: GPT) -> float:
    """
    Verify that left-padded batched KV-cached forward matches unbatched GPT.forward
    across sequences of different lengths.
    """
    model.eval()
    device = next(model.parameters()).device
    s1 = torch.randint(1, model.config.vocab_size, (1, 17), device=device)
    s2 = torch.randint(1, model.config.vocab_size, (1, 29), device=device)

    ref1, _ = model(s1)
    ref2, _ = model(s2)

    # Left-pad s1 to length 29, prefill first 22 cols, decode remaining 7 steps
    pad_len = 29 - 17
    # Build padded prefill of length 24 (s1 has 12 real tokens, s2 has 24 real tokens)
    # Then decode 5 tokens one by one
    prefill_len = 24
    max_len = 29
    batch_idx = torch.zeros((2, max_len), dtype=torch.long, device=device)
    batch_valid = torch.zeros((2, max_len), dtype=torch.bool, device=device)
    batch_idx[0, pad_len:] = s1[0]
    batch_valid[0, pad_len:] = True
    batch_idx[1, :] = s2[0]
    batch_valid[1, :] = True

    batch_pos = (batch_valid.long().cumsum(dim=1) - 1).clamp(min=0)

    # Prefill [0 : prefill_len]
    pf_valid = batch_valid[:, :prefill_len]
    causal = torch.tril(torch.ones((prefill_len, prefill_len), dtype=torch.bool, device=device))
    # Query at pad position still needs >=1 True key to avoid NaN softmax; allow attending to self
    pf_mask = causal.unsqueeze(0) & pf_valid.unsqueeze(1)
    eye = torch.eye(prefill_len, dtype=torch.bool, device=device).unsqueeze(0)
    pf_mask = (pf_mask | eye).unsqueeze(1)  # (B, 1, T, T)

    logits, past_kv = _forward_kv_batched(
        model, batch_idx[:, :prefill_len], batch_pos[:, :prefill_len], attn_mask=pf_mask, past_kv=None
    )
    kv_valid = pf_valid.clone()

    for t in range(prefill_len, max_len):
        kv_valid = torch.cat([kv_valid, batch_valid[:, t : t + 1]], dim=1)
        step_mask = kv_valid[:, None, None, :]  # (B, 1, 1, K)
        logits, past_kv = _forward_kv_batched(
            model,
            batch_idx[:, t : t + 1],
            batch_pos[:, t : t + 1],
            attn_mask=step_mask,
            past_kv=past_kv,
        )

    diff1 = float((ref1[:, -1, :] - logits[0, -1, :]).abs().max().item())
    diff2 = float((ref2[:, -1, :] - logits[1, -1, :]).abs().max().item())
    return max(diff1, diff2)


@torch.no_grad()
def _forward_kv_static(
    model: GPT,
    idx: torch.Tensor,
    pos: torch.Tensor,
    k_caches: List[torch.Tensor],
    v_caches: List[torch.Tensor],
    kv_offset: int,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Zero-allocation static KV-cached forward pass: writes K/V directly into
    pre-allocated (B, nh, max_total_len, hs) buffers at [:, :, kv_offset:kv_offset+T, :].
    """
    B, T = idx.size()
    x = model.transformer.wte(idx) + model.transformer.wpe(pos)
    kv_end = kv_offset + T

    for i, block in enumerate(model.transformer.h):
        h = block.ln_1(x)
        attn = block.attn
        C = attn.n_embd
        nh = attn.n_head
        hs = C // nh

        q, k, v = attn.c_attn(h).split(C, dim=2)
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)

        k_caches[i][:, :, kv_offset:kv_end, :] = k
        v_caches[i][:, :, kv_offset:kv_end, :] = v

        k_view = k_caches[i][:, :, :kv_end, :]
        v_view = v_caches[i][:, :, :kv_end, :]

        y = F.scaled_dot_product_attention(
            q,
            k_view,
            v_view,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=(is_causal and attn_mask is None),
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + attn.c_proj(y)
        x = x + block.mlp(block.ln_2(x))

    x = model.transformer.ln_f(x)
    logits = model.lm_head(x[:, [-1], :])
    return logits


@torch.no_grad()
def generate_cifs_batched(
    model: GPT,
    tokenizer: CIFTokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 900,
    temperature: float = 1.0,
    top_k: int = 10,
    seeds: Optional[Sequence[int]] = None,
    batch_size: int = 8,
    use_amp_mps: bool = True,
) -> Tuple[List[str], List[int], float]:
    """
    Generate CIF strings for a list of prompts using zero-allocation static KV cache
    and active-batch compaction. Every prompt uses its own deterministic CPU torch.Generator
    so results are invariant to batch_size.
    Returns (cif_texts, new_token_counts, total_elapsed_seconds).
    """
    model.eval()
    device = next(model.parameters()).device
    block_size = model.config.block_size
    n_layer = model.config.n_layer
    n_head = model.config.n_head
    head_dim = model.config.n_embd // n_head
    newline_id = tokenizer.token_to_id["\n"]
    amp_enabled = bool(use_amp_mps and device.type == "mps")
    cache_dtype = torch.float16 if amp_enabled else next(model.parameters()).dtype

    encoded_prompts = [tokenizer.encode(tokenizer.tokenize_cif(p)) for p in prompts]
    if seeds is None:
        seeds = [1337 + i for i in range(len(prompts))]

    # Sort by prompt length so batch padding waste is minimal; restore original order afterward
    order = sorted(range(len(prompts)), key=lambda i: len(encoded_prompts[i]))
    out_texts: List[str] = [""] * len(prompts)
    out_counts: List[int] = [0] * len(prompts)

    t0 = time.perf_counter()

    for start in range(0, len(order), batch_size):
        chunk_indices = order[start : start + batch_size]
        B = len(chunk_indices)
        chunk_seqs = [encoded_prompts[i] for i in chunk_indices]
        lens = [len(s) for s in chunk_seqs]
        max_p = max(lens)
        max_steps = min(max_new_tokens, block_size - min(lens))
        max_kv_len = max_p + max_steps + 1

        k_caches = [
            torch.empty((B, n_head, max_kv_len, head_dim), dtype=cache_dtype, device=device)
            for _ in range(n_layer)
        ]
        v_caches = [
            torch.empty((B, n_head, max_kv_len, head_dim), dtype=cache_dtype, device=device)
            for _ in range(n_layer)
        ]

        # Left-pad prompt tensor
        pf_idx = torch.zeros((B, max_p), dtype=torch.long, device=device)
        pf_valid = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        for bi, seq in enumerate(chunk_seqs):
            pad = max_p - len(seq)
            pf_idx[bi, pad:] = torch.tensor(seq, dtype=torch.long, device=device)
            pf_valid[bi, pad:] = True

        pf_pos = (pf_valid.long().cumsum(dim=1) - 1).clamp(min=0)

        with torch.autocast(device_type="mps", dtype=torch.float16, enabled=amp_enabled):
            if min(lens) == max_p:
                logits = _forward_kv_static(
                    model, pf_idx, pf_pos, k_caches, v_caches, 0, attn_mask=None, is_causal=True
                )
                has_pad = False
            else:
                causal = torch.tril(torch.ones((max_p, max_p), dtype=torch.bool, device=device))
                eye = torch.eye(max_p, dtype=torch.bool, device=device).unsqueeze(0)
                pf_mask = ((causal.unsqueeze(0) & pf_valid.unsqueeze(1)) | eye).unsqueeze(1)
                logits = _forward_kv_static(
                    model, pf_idx, pf_pos, k_caches, v_caches, 0, attn_mask=pf_mask, is_causal=False
                )
                has_pad = True

        kv_offset = max_p
        kv_valid = pf_valid.clone()
        cur_pos = torch.tensor(lens, dtype=torch.long, device=device)
        active_orig = list(chunk_indices)
        gen_lists: List[List[int]] = [list(s) for s in chunk_seqs]
        prev_ids = [s[-1] for s in chunk_seqs]
        finished = [False] * B
        new_counts = [0] * B

        gens = []
        for idx_orig in chunk_indices:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seeds[idx_orig]))
            gens.append(g)

        temp = max(float(temperature), 1e-6)

        for _ in range(max_steps):
            step_logits = logits[:, -1, :].float() / temp
            if top_k is not None and top_k > 0:
                k_eff = min(top_k, step_logits.size(-1))
                top_vals, _ = torch.topk(step_logits, k_eff, dim=-1)
                step_logits = step_logits.masked_fill(step_logits < top_vals[:, [-1]], -float("inf"))
            probs_cpu = F.softmax(step_logits, dim=-1).to("cpu")

            cur_B = len(active_orig)
            next_tokens_cpu = torch.zeros((cur_B, 1), dtype=torch.long)
            n_alive = 0
            for bi in range(cur_B):
                if finished[bi]:
                    next_tokens_cpu[bi, 0] = newline_id
                    continue
                if len(gen_lists[bi]) >= block_size:
                    finished[bi] = True
                    next_tokens_cpu[bi, 0] = newline_id
                    continue
                tok = int(torch.multinomial(probs_cpu[bi : bi + 1], num_samples=1, generator=gens[bi]).item())
                next_tokens_cpu[bi, 0] = tok
                gen_lists[bi].append(tok)
                new_counts[bi] += 1
                if (prev_ids[bi] == newline_id and tok == newline_id) or len(gen_lists[bi]) >= block_size:
                    finished[bi] = True
                else:
                    n_alive += 1
                prev_ids[bi] = tok

            if n_alive == 0:
                break

            # Compact finished rows when >= 40% of active batch is finished (big speedup on variable-length CIFs!)
            if cur_B >= 8 and n_alive <= int(cur_B * 0.6):
                keep = [bi for bi in range(cur_B) if not finished[bi]]
                for bi in range(cur_B):
                    if finished[bi]:
                        orig_i = active_orig[bi]
                        out_texts[orig_i] = tokenizer.decode(gen_lists[bi])
                        out_counts[orig_i] = new_counts[bi]
                keep_t = torch.tensor(keep, dtype=torch.long, device=device)
                for li in range(n_layer):
                    k_caches[li] = k_caches[li].index_select(0, keep_t)
                    v_caches[li] = v_caches[li].index_select(0, keep_t)
                cur_pos = cur_pos.index_select(0, keep_t)
                if has_pad:
                    kv_valid = kv_valid.index_select(0, keep_t)
                next_tokens_cpu = next_tokens_cpu[keep]
                active_orig = [active_orig[bi] for bi in keep]
                gen_lists = [gen_lists[bi] for bi in keep]
                prev_ids = [prev_ids[bi] for bi in keep]
                finished = [False] * len(keep)
                new_counts = [new_counts[bi] for bi in keep]
                gens = [gens[bi] for bi in keep]
                cur_B = len(keep)

            next_tokens = next_tokens_cpu.to(device)
            step_pos = cur_pos.clamp(max=block_size - 1).unsqueeze(1)
            cur_pos = cur_pos + 1
            if has_pad:
                kv_valid = torch.cat(
                    [kv_valid, torch.ones((cur_B, 1), dtype=torch.bool, device=device)], dim=1
                )
                step_mask = kv_valid[:, None, None, :]
            else:
                step_mask = None

            with torch.autocast(device_type="mps", dtype=torch.float16, enabled=amp_enabled):
                logits = _forward_kv_static(
                    model,
                    next_tokens,
                    step_pos,
                    k_caches,
                    v_caches,
                    kv_offset,
                    attn_mask=step_mask,
                    is_causal=False,
                )
            kv_offset += 1

        for bi, orig_idx in enumerate(active_orig):
            out_texts[orig_idx] = tokenizer.decode(gen_lists[bi])
            out_counts[orig_idx] = new_counts[bi]

    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    return out_texts, out_counts, elapsed
