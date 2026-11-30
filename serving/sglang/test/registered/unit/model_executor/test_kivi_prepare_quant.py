"""Equivalence test for the KIVI quantization-index preparation.

Proves the vectorized `_build_kivi_token_indices` / counter-update logic in
`ModelRunner._prepare_kivi_quantization` produces *byte-identical* results to the
original per-request Python-loop implementation, across a randomized prefill +
multi-step decode simulation.

Pure-tensor test: no GPU, no model, no server. Run with:

    pytest test/registered/unit/model_executor/test_kivi_prepare_quant.py -q
"""

import types

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


# --------------------------------------------------------------------------- #
# Reference (ORIGINAL) implementation: per-request Python loop.
# --------------------------------------------------------------------------- #
def build_indices_ref(fb, quantize_req_indices, tokens_per_req, start_pos_fn, device):
    total = int(tokens_per_req.sum().item())
    out = torch.empty(total, dtype=torch.int64, device=device)
    offset = 0
    for i, idx in enumerate(quantize_req_indices):
        idx_item = int(idx.item())
        n = int(tokens_per_req[i].item())
        start = start_pos_fn(idx_item)
        end = start + n
        rpi = fb.req_pool_indices[idx_item]
        out[offset : offset + n] = fb.req_to_token_pool.req_to_token[rpi, start:end]
        offset += n
    assert offset == total
    return out


def prepare_ref(fb, R, num_keys_q, num_vals_q, reqs_keys, reqs_vals):
    """Mirrors the original _prepare_kivi_quantization. Mutates counters in place,
    returns (key_indices_or_None, val_indices_or_None)."""
    seq_lens = fb.seq_lens
    device = seq_lens.device
    keys_nq = seq_lens - num_keys_q
    vals_nq = seq_lens - num_vals_q

    keys_should_quantize = None
    if fb.is_extend:
        chunks = keys_nq // R
        keys_should_quantize = chunks > 0
        if keys_should_quantize.any():
            kqi = torch.where(keys_should_quantize)[0]
            n_keys = chunks[kqi] * R
    else:  # decode
        assert (keys_nq <= R).all()
        keys_should_quantize = keys_nq == R
        if keys_should_quantize.any():
            kqi = torch.where(keys_should_quantize)[0]
            n_keys = torch.full((len(kqi),), R, dtype=torch.int64, device=device)

    key_idx = None
    if keys_should_quantize.any():
        key_idx = build_indices_ref(
            fb, kqi, n_keys,
            start_pos_fn=lambda it: int(num_keys_q[it].item()),
            device=device,
        ).reshape(-1, R)
        for i, idx in enumerate(kqi):
            it = int(idx.item())
            num_keys_q[it] += int(n_keys[i].item())
            reqs_keys[it] = num_keys_q[it]  # original stored the tensor element
        assert (seq_lens - num_keys_q >= 0).all()
        assert (seq_lens - num_keys_q < R).all()

    vals_should_quantize = vals_nq > R
    val_idx = None
    if vals_should_quantize.any():
        vqi = torch.where(vals_should_quantize)[0]
        n_vals = vals_nq[vqi] - R
        if not fb.is_extend:
            assert (n_vals == 1).all()
        val_idx = build_indices_ref(
            fb, vqi, n_vals,
            start_pos_fn=lambda it: int(num_vals_q[it].item()),
            device=device,
        )
        for i, idx in enumerate(vqi):
            it = int(idx.item())
            num_vals_q[it] += int(n_vals[i].item())
            reqs_vals[it] = num_vals_q[it]
            assert (seq_lens[it] - num_vals_q[it]) == R
    return key_idx, val_idx


# --------------------------------------------------------------------------- #
# NEW implementation: copied verbatim from model_runner.py (vectorized).
# --------------------------------------------------------------------------- #
def build_indices_new(fb, quantize_req_indices, tokens_per_req, start_positions):
    counts = tokens_per_req
    device = counts.device
    total_tokens = int(counts.sum())
    req_pool_idx = fb.req_pool_indices[quantize_req_indices]
    rows = torch.repeat_interleave(req_pool_idx, counts)
    seg_start = torch.cumsum(counts, 0) - counts
    within = torch.arange(total_tokens, device=device) - torch.repeat_interleave(
        seg_start, counts
    )
    cols = within + torch.repeat_interleave(start_positions, counts)
    return fb.req_to_token_pool.req_to_token[rows, cols]


def prepare_new(fb, R, num_keys_q, num_vals_q, reqs_keys, reqs_vals):
    seq_lens = fb.seq_lens
    keys_nq = seq_lens - num_keys_q
    vals_nq = seq_lens - num_vals_q

    if fb.is_extend:
        chunks = keys_nq // R
        keys_should_quantize = chunks > 0
        if keys_should_quantize.any():
            kqi = torch.where(keys_should_quantize)[0]
            n_keys = chunks[kqi] * R
    else:
        assert (keys_nq <= R).all()
        keys_should_quantize = keys_nq == R
        if keys_should_quantize.any():
            kqi = torch.where(keys_should_quantize)[0]
            n_keys = torch.full((len(kqi),), R, dtype=torch.int64, device=seq_lens.device)

    key_idx = None
    if keys_should_quantize.any():
        key_idx = build_indices_new(
            fb, kqi, n_keys, start_positions=num_keys_q[kqi]
        ).reshape(-1, R)
        num_keys_q[kqi] += n_keys
        updated = num_keys_q[kqi].tolist()
        for it, val in zip(kqi.tolist(), updated):
            reqs_keys[it] = val
        assert (seq_lens - num_keys_q >= 0).all()
        assert (seq_lens - num_keys_q < R).all()

    vals_should_quantize = vals_nq > R
    val_idx = None
    if vals_should_quantize.any():
        vqi = torch.where(vals_should_quantize)[0]
        n_vals = vals_nq[vqi] - R
        if not fb.is_extend:
            assert (n_vals == 1).all()
        val_idx = build_indices_new(fb, vqi, n_vals, start_positions=num_vals_q[vqi])
        num_vals_q[vqi] += n_vals
        updated = num_vals_q[vqi].tolist()
        for it, val in zip(vqi.tolist(), updated):
            reqs_vals[it] = val
        assert ((seq_lens[vqi] - num_vals_q[vqi]) == R).all()
    return key_idx, val_idx


# --------------------------------------------------------------------------- #
# Test driver: random batch, prefill + N decode steps, lockstep compare.
# --------------------------------------------------------------------------- #
def _make_fb(req_pool_indices, req_to_token, seq_lens, is_extend):
    return types.SimpleNamespace(
        req_pool_indices=req_pool_indices,
        req_to_token_pool=types.SimpleNamespace(req_to_token=req_to_token),
        seq_lens=seq_lens,
        is_extend=is_extend,
    )


def _eq(a, b):
    if a is None or b is None:
        assert a is None and b is None, f"None mismatch: {a} vs {b}"
        return
    assert a.shape == b.shape, f"shape {a.shape} vs {b.shape}"
    assert torch.equal(a, b), "index tensor mismatch"


def run_one(seed, R, batch_size, max_prompt, decode_steps):
    g = torch.Generator().manual_seed(seed)
    device = "cpu"

    # Distinct, shuffled req_pool rows so a wrong row/col is detectable.
    pool_capacity = batch_size + 5
    max_len = max_prompt + decode_steps + 8
    # Unique slot id per (req_pool_row, position) so any indexing bug shows up.
    req_to_token = (
        torch.arange(pool_capacity * max_len, dtype=torch.int64, device=device)
        .reshape(pool_capacity, max_len)
    )
    perm = torch.randperm(pool_capacity, generator=g)[:batch_size]
    req_pool_indices = perm.to(torch.int64)

    prompt_lens = torch.randint(1, max_prompt + 1, (batch_size,), generator=g)
    seq_lens = prompt_lens.clone().to(torch.int64)

    # Independent counter/req state for the two implementations.
    nkq_ref, nvq_ref = torch.zeros(batch_size, dtype=torch.int64), torch.zeros(batch_size, dtype=torch.int64)
    nkq_new, nvq_new = torch.zeros(batch_size, dtype=torch.int64), torch.zeros(batch_size, dtype=torch.int64)
    rk_ref, rv_ref = [0] * batch_size, [0] * batch_size
    rk_new, rv_new = [0] * batch_size, [0] * batch_size

    # ---- prefill ----
    fb = _make_fb(req_pool_indices, req_to_token, seq_lens.clone(), is_extend=True)
    k_ref, v_ref = prepare_ref(fb, R, nkq_ref, nvq_ref, rk_ref, rv_ref)
    k_new, v_new = prepare_new(fb, R, nkq_new, nvq_new, rk_new, rv_new)
    _eq(k_ref, k_new); _eq(v_ref, v_new)
    assert torch.equal(nkq_ref, nkq_new) and torch.equal(nvq_ref, nvq_new)

    # ---- decode steps ----
    for _ in range(decode_steps):
        seq_lens = seq_lens + 1
        fb = _make_fb(req_pool_indices, req_to_token, seq_lens.clone(), is_extend=False)
        k_ref, v_ref = prepare_ref(fb, R, nkq_ref, nvq_ref, rk_ref, rv_ref)
        k_new, v_new = prepare_new(fb, R, nkq_new, nvq_new, rk_new, rv_new)
        _eq(k_ref, k_new); _eq(v_ref, v_new)
        assert torch.equal(nkq_ref, nkq_new), "key counter drift"
        assert torch.equal(nvq_ref, nvq_new), "val counter drift"

    # New impl must store plain python ints; reference stored tensors.
    assert all(isinstance(x, int) for x in rk_new + rv_new), "expected python ints"


def test_equivalence_sweep():
    cfgs = [
        # (R, batch_size, max_prompt, decode_steps)
        (4, 1, 3, 20),
        (4, 8, 20, 30),
        (8, 16, 40, 25),
        (32, 6, 200, 40),
        (128, 4, 400, 60),
        (3, 5, 13, 50),   # R not a multiple of anything nice
    ]
    for seed, (R, bs, mp, ds) in enumerate(cfgs):
        run_one(seed=seed, R=R, batch_size=bs, max_prompt=mp, decode_steps=ds)


if __name__ == "__main__":
    test_equivalence_sweep()
    print("OK: vectorized KIVI prepare matches the reference loop on all configs.")
