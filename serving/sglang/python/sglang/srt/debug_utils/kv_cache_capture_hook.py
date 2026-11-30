"""
Forward hook factory for capturing KV cache tensors at the attention input.

Registers via sglang's --forward-hooks CLI argument. A single wildcard spec
(e.g. target_modules: "model.layers.*.self_attn.attn") fans out to one
hook per matched module — each hook owns its own counter and writes to its
own subdirectory, derived from the module's qualified name.

The hook must sit on the attention module (RadixAttention), whose forward
receives (q, k, v, forward_batch) AFTER QK-norm and RoPE — the same space as
the K stored in the KV pool. Hooking qkv_proj instead captures raw
projections: Q and the extend K would then be pre-norm/pre-RoPE while the
cached-prefix K (read from the pool) is post-norm/post-RoPE, and any
attention recomputed from the capture is wrong. qkv_proj targets are
rejected.

Captured tensors are saved as .pt files organized by layer label:
    {output_dir}/{layer_label}/capture_{id:05d}.pt

The hook fires only on prefill / extend forward passes (decode is skipped:
single-token decodes don't add useful per-tag perturbation signal and would
just rewrite the same K/V slots over and over). Per capture file:

    - rids: list[str]                   — request IDs, parallel to the lists below.
    - fill_ids_per_req: list[1D tensor] — full prefill tokens per request
                                          (cached prefix + extend).
    - extend_lens_per_req: list[int]    — trailing portion that came through
                                          the attention module this forward pass.
    - k_full_head{g}_per_req: list[(seq_len, head_dim)] — full K, one per request.
                              Cached portion is read from the KV pool;
                              extend portion is the attention input k.
    - v_full_head{g}_per_req: list[(seq_len, head_dim)] — full V, same layout.
    - q_extend_heads{g}_per_req: list[(extend_len, gqa_ratio, head_dim)] —
                                 extend-only Q (Q for cached tokens isn't
                                 stored anywhere and can't be reconstructed).
    - num_tokens: int                   — total extend across the batch.
    - tp_rank, tp_size                  — for global-head-ID remap and file
                                          naming under TP > 1.

The analyzer ingests these files and deduplicates by rid (longest fill_ids
wins), then computes per-request perturbation D_s(b) using Q_extend
attending to K_full / V_full with a causal mask offset by cached_seq_len.
"""

import logging
import os
import re

import torch

from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)

logger = logging.getLogger(__name__)

# Shared state across hook specs. The model.forward wrapper populates this
# once per forward pass; every layer's capture hook reads from it.
_shared_state = {
    "input_ids": None,
    "forward_batch": None,
    "_forward_wrapped": False,
}


def _derive_layer_label(module_name: str) -> str:
    """model.layers.16.self_attn.attn -> layer_16"""
    m = re.search(r"layers\.(\d+)\.", module_name)
    if m:
        return f"layer_{m.group(1)}"
    return module_name.replace(".", "_")


def _derive_layer_id(module_name: str) -> int | None:
    """model.layers.16.self_attn.attn -> 16. None if not extractable."""
    m = re.search(r"layers\.(\d+)\.", module_name)
    return int(m.group(1)) if m else None


def kv_cache_capture_hook_factory(config: dict, model=None, module_name: str = None):
    """This function runs once per matched module at registration time."""
    output_dir = config["output_dir"]
    # layer_label can be omitted in the spec; we derive it from module_name
    # so a single wildcard spec works for all 64 layers.
    layer_label = config.get("layer_label")
    if not layer_label:
        if module_name is None:
            raise ValueError(
                "kv_cache_capture_hook: layer_label not set and module_name "
                "not provided; either supply layer_label in config or update "
                "hook_manager to pass module_name."
            )
        layer_label = _derive_layer_label(module_name)
    if module_name is not None and module_name.endswith("qkv_proj"):
        raise ValueError(
            f"kv_cache_capture_hook: {module_name} is a qkv_proj; its output is "
            "pre-QK-norm/pre-RoPE while the pooled K is post-RoPE, so the "
            "capture would mix two spaces. Target the attention module "
            "instead (e.g. model.layers.N.self_attn.attn)."
        )
    # layer_id indexes into token_to_kv_pool's per-layer K/V buffers when
    # we read cached-prefix K/V back out of the pool.
    layer_id = config.get("layer_id")
    if layer_id is None and module_name is not None:
        layer_id = _derive_layer_id(module_name)

    # Sizes in the config are *per-rank*: with TP>1 the attention module sees
    # only this rank's heads, so pass q_size = num_q_heads/TP * head_dim, etc.
    # q_size is the true Q width; Qwen3.5's output gate is already split off
    # before the attention module, so no gate handling is needed here.
    q_size = config["q_size"]
    num_kv_heads = config["num_kv_heads"]
    head_dim = config["head_dim"]
    capture_q = config.get("capture_q", False)
    num_q_heads = q_size // head_dim
    gqa_ratio = num_q_heads // num_kv_heads

    # TP rank/size: when TP > 1, each rank holds a disjoint slice of KV heads
    # (or replicas if TP > num_kv_heads, which the calibration doesn't target).
    # We use these to (a) prevent file-name races between ranks and (b) save
    # heads under their *global* IDs so the analysis script sees one entry per
    # full-model KV head rather than per-rank duplicates of "head0".
    try:
        from sglang.srt.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
    except (ImportError, AssertionError):
        tp_rank, tp_size = 0, 1
    head_id_offset = tp_rank * num_kv_heads

    # heads: list[int] | "all" — "all" means every KV head this rank owns.
    # Numeric lists are interpreted as *global* head IDs; we filter to the
    # subset that lives on this rank and remap to local indices for the view.
    raw_heads = config.get("heads", "all")
    if raw_heads == "all" or raw_heads is None:
        target_heads = list(range(num_kv_heads))
    else:
        target_heads = [
            g - head_id_offset for g in raw_heads  # Convert global head id to local
            if head_id_offset <= g < head_id_offset + num_kv_heads  # Keep only the heads that live on this rank
        ]

    # min_tokens=0 is intentional: with prefix caching, post-cache-hit
    # extends can be tiny (a few new turn tokens). Dropping them biases the
    # workload-frac analysis toward fresh prefills. Keep them all by default.
    min_tokens = config.get("min_tokens", 0)
    capture_every_n = config.get("capture_every_n", 1)
    # max_captures None = unlimited.
    max_captures = config.get("max_captures", None)

    # Wrap model.forward() once to expose forward_batch + input_ids to every
    # layer's hook. The hooks need forward_batch to: (a) read cached K/V from
    # the pool, (b) get extend_seq_lens for per-request slicing of the
    # attention inputs, (c) skip decode forwards via forward_mode. Attention
    # modules usually receive forward_batch positionally (preferred below);
    # this covers models that pass it as a kwarg, which forward hooks can't see.
    if model is not None and not _shared_state["_forward_wrapped"]:
        original_forward = model.forward

        def _wrapped_forward(*args, **kwargs):
            if len(args) >= 1 and isinstance(args[0], torch.Tensor):
                _shared_state["input_ids"] = args[0]
            fb = kwargs.get("forward_batch")
            if fb is None:
                for a in args:
                    if hasattr(a, "reqs") and hasattr(a, "req_pool_indices"):
                        fb = a
                        break
            _shared_state["forward_batch"] = fb
            return original_forward(*args, **kwargs)

        model.forward = _wrapped_forward
        _shared_state["_forward_wrapped"] = True
        logger.info(
            "[kv_capture] Wrapped model.forward to expose forward_batch + input_ids"
        )

    save_dir = os.path.join(output_dir, layer_label)
    state = {"call_count": 0, "capture_count": 0, "pool_checked": False}

    def hook(module, inputs, output):
        # Attention forward(q, k, v, forward_batch, ...): post-norm, post-RoPE.
        q, k, v = inputs[0], inputs[1], inputs[2]
        num_tokens = k.shape[0]

        if num_tokens < min_tokens:
            return
        fb = inputs[3] if len(inputs) > 3 else _shared_state.get("forward_batch")
        if fb is None or not getattr(fb, "reqs", None):
            return
        # Skip decode forwards: each request contributes one new token, no
        # useful per-tag perturbation signal beyond what prefill captures.
        forward_mode = getattr(fb, "forward_mode", None)
        if forward_mode is not None and hasattr(forward_mode, "is_decode"):
            try:
                if forward_mode.is_decode():
                    return
            except Exception:
                pass

        state["call_count"] += 1
        if state["call_count"] % capture_every_n != 0:
            return
        if max_captures is not None and state["capture_count"] >= max_captures:
            return

        # Per-request extend lengths (cumsum gives offsets into q/k/v).
        extend_lens = getattr(fb, "extend_seq_lens_cpu", None)
        if extend_lens is None:
            t = getattr(fb, "extend_seq_lens", None)
            if t is None:
                return
            extend_lens = t.tolist() if hasattr(t, "tolist") else list(t)
        if sum(extend_lens) != num_tokens:
            # Defensive: shape mismatch means we can't slice safely.
            return

        # Per-request cached-prefix lengths (= len(prefix_indices)): the tokens
        # already resident in the KV pool before this forward. This is the
        # authoritative value to use as cached_len; do NOT derive it from
        # req.seqlen (the full prompt+output length), which overcounts under
        # chunked prefill where each pass only processes a window.
        prefix_lens = getattr(fb, "extend_prefix_lens_cpu", None)
        if prefix_lens is None:
            t = getattr(fb, "extend_prefix_lens", None)
            if t is not None:
                prefix_lens = t.tolist() if hasattr(t, "tolist") else list(t)
            else:
                prefix_lens = [0] * len(extend_lens)

        k = k.reshape(num_tokens, num_kv_heads, head_dim)     # local heads only
        v = v.reshape(num_tokens, num_kv_heads, head_dim)
        if capture_q:
            q = q.reshape(num_tokens, num_q_heads, head_dim)

        # Read cached-prefix K/V from the pool. token_to_kv_pool's per-layer
        # K buffer is shape (num_slots, num_kv_heads_local, head_dim);
        # req_to_token_pool.req_to_token[req_pool_idx, :seq_len] gives slot ids.
        try:
            kv_pool = get_token_to_kv_pool()
            k_buffer = kv_pool.get_key_buffer(layer_id)
            v_buffer = kv_pool.get_value_buffer(layer_id)
        except Exception as e:
            logger.warning(f"[kv_capture] {layer_label}: pool read failed: {e}")
            return
        req_to_token = get_req_to_token_pool().req_to_token
        req_pool_indices = fb.req_pool_indices.tolist() if hasattr(
            fb.req_pool_indices, "tolist") else list(fb.req_pool_indices)

        rids: list[str] = []
        fill_ids_per_req: list[torch.Tensor] = []
        extend_lens_per_req: list[int] = []
        # Per-head, per-request K/V (full) and Q (extend) lists.
        k_full_per_head = {h + head_id_offset: [] for h in target_heads}
        v_full_per_head = {h + head_id_offset: [] for h in target_heads}
        q_extend_per_head = {h + head_id_offset: [] for h in target_heads} if capture_q else None

        ext_offset = 0
        for i, req in enumerate(fb.reqs):
            ext_len = int(extend_lens[i])
            cached_len = int(prefix_lens[i])
            full_seq_len = cached_len + ext_len
            if cached_len < 0:
                # Should not happen — would mean extend exceeds the sequence.
                ext_offset += ext_len
                continue

            rid = getattr(req, "rid", None) or f"unknown_{state['capture_count']}_{i}"
            rids.append(str(rid))
            # req.fill_ids was renamed to full_untruncated_fill_ids
            # (== origin_input_ids + output_ids) in the Qwen3.5 sglang bump;
            # slice to full_seq_len (cached prefix + this extend) as before.
            fill_ids_per_req.append(
                torch.tensor(req.full_untruncated_fill_ids[:full_seq_len], dtype=torch.long)
            )
            extend_lens_per_req.append(ext_len)

            # Cached portion: read from the pool at this request's slot ids.
            if cached_len > 0:
                slot_ids = req_to_token[req_pool_indices[i], :cached_len]
                k_cached = k_buffer[slot_ids]                # (cached, kv_heads_local, head_dim)
                v_cached = v_buffer[slot_ids]
            else:
                k_cached = k.new_zeros((0, num_kv_heads, head_dim))
                v_cached = v.new_zeros((0, num_kv_heads, head_dim))

            # Extend portion: this request's slice of the attention inputs.
            k_ext = k[ext_offset:ext_offset + ext_len]       # (ext, kv_heads_local, head_dim)
            v_ext = v[ext_offset:ext_offset + ext_len]

            # One-shot self-check: the hook runs after attention wrote this
            # extend into the pool, so the captured k must equal the pooled k
            # at the extend slots. A mismatch means the hook is not seeing the
            # post-RoPE K the cache holds (e.g. it is hooked before RoPE).
            if not state["pool_checked"] and ext_len > 0:
                ext_slots = req_to_token[req_pool_indices[i], cached_len:full_seq_len]
                pooled = k_buffer[ext_slots].to(k_ext.dtype)
                diff = (pooled.float() - k_ext.float()).abs().max().item()
                logger.info(
                    f"[kv_capture] {layer_label}: captured-vs-pooled extend K "
                    f"max|diff| = {diff:.3e} over {ext_len} tokens"
                )
                state["pool_checked"] = True

            for h in target_heads:
                g = h + head_id_offset
                k_full_per_head[g].append(
                    torch.cat([k_cached[:, h, :], k_ext[:, h, :]], dim=0).detach().cpu()
                )
                v_full_per_head[g].append(
                    torch.cat([v_cached[:, h, :], v_ext[:, h, :]], dim=0).detach().cpu()
                )

            if capture_q:
                q_ext = q[ext_offset:ext_offset + ext_len]   # (ext, q_heads_local, head_dim)
                for h in target_heads:
                    g = h + head_id_offset
                    q_start = h * gqa_ratio
                    q_extend_per_head[g].append(
                        q_ext[:, q_start:q_start + gqa_ratio, :].detach().cpu()
                    )

            ext_offset += ext_len

        if not rids:
            return

        save_dict = {
            "num_tokens": num_tokens,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "layer_id": layer_id,
            "rids": rids,
            "fill_ids_per_req": fill_ids_per_req,
            "extend_lens_per_req": extend_lens_per_req,
        }
        for g, lst in k_full_per_head.items():
            save_dict[f"k_full_head{g}_per_req"] = lst
        for g, lst in v_full_per_head.items():
            save_dict[f"v_full_head{g}_per_req"] = lst
        if capture_q:
            for g, lst in q_extend_per_head.items():
                save_dict[f"q_extend_heads{g}_per_req"] = lst

        capture_id = state["capture_count"]
        os.makedirs(save_dir, exist_ok=True)
        suffix = f"_rank{tp_rank}" if tp_size > 1 else ""
        path = os.path.join(save_dir, f"capture_{capture_id:05d}{suffix}.pt")
        torch.save(save_dict, path)
        logger.info(
            f"[kv_capture] {layer_label} rank{tp_rank} capture {capture_id}: "
            f"{len(rids)} reqs, {num_tokens} extend tokens, "
            f"full lens {[len(f) for f in fill_ids_per_req]} -> {path}"
        )
        state["capture_count"] += 1

    return hook
