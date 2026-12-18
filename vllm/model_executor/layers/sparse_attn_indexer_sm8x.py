# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 DSA indexer for CUDA GPUs without DeepGEMM (SM8x: Ampere, Ada).

The stock `sparse_attn_indexer` op scores keys with DeepGEMM's FP8/FP4
MQA-logits kernels, which exist only for SM90+. This module is the op's
BF16 subset for the other CUDA GPUs, built from Triton kernels and vLLM's
generic top-k kernels (`top_k_per_row_prefill`, `persistent_topk`):

* the BF16 index keys are written to the paged index K cache at the
  layer's slot mapping;
* prefill tokens are scored chunk by chunk over keys gathered from the cache
  (one dense logits kernel over the chunk's gathered keys, masked to each
  token's `[ks, ke)` causal range), then `top_k_per_row_prefill` keeps the
  best `topk` positions relative to the request start;
* decode tokens are scored one row each straight from the cache pages (a
  paged logits kernel), then the decode top-k backend selects per row.

The score of key `s` for token `t` is the DSA lightning-indexer score
`sum_h w[t, h] * relu(q[t, h] . k[s])`, accumulated in FP32. The output is
the same as the stock op's: request-relative key positions in
`topk_indices_buffer`, -1 filled.

No decode or prefill context parallelism, no candidate selection (DeepSeek
V4.1) and no FP8/FP4 caches.
"""

import functools

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.math_utils import cdiv, round_up

logger = init_logger(__name__)

# Dense prefill logits tile: BLOCK_M query tokens x BLOCK_N keys.
_PREFILL_BLOCK_M = 64
_PREFILL_BLOCK_N = 64
# Paged decode logits: keys per step; the heads are padded to the smallest
# tl.dot M dimension.
_DECODE_BLOCK_N = 64
_DOT_MIN_M = 16
# Keys copied per program by the prefill gather.
_GATHER_BLOCK_T = 64
# Decode programs per SM to aim for when splitting a row over programs.
_DECODE_PROGRAMS_PER_SM = 4


@functools.cache
def use_sm8x_bf16_indexer() -> bool:
    """Whether the DSA indexer runs this module's BF16 path: CUDA GPUs that
    DeepGEMM does not support (its MQA-logits kernels are SM90+)."""
    return current_platform.is_cuda() and not current_platform.support_deep_gemm()


def use_sm8x_int8_indexer(vllm_config=None) -> bool:
    """Whether the SM8x indexer uses the packed 132-byte INT8 K cache
    (`[K int8 (128) | 1 fp32 scale]`) instead of 256-byte BF16."""
    if not use_sm8x_bf16_indexer():
        return False
    cfg = vllm_config if vllm_config is not None else get_current_vllm_config_or_none()
    if cfg is None:
        return False
    cache_config = getattr(cfg, "cache_config", None)
    return getattr(cache_config, "cache_dtype", None) == "fp8_ds_mla"



@triton.jit
def _bf16_index_k_cache_write_kernel(
    k_ptr,
    k_stride,
    slot_mapping_ptr,
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    D: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot >= 0:
        d = tl.arange(0, D)
        x = tl.load(k_ptr + token.to(tl.int64) * k_stride + d)
        page = slot // page_size
        entry = slot % page_size
        dst = cache_ptr + page * cache_block_stride + entry * cache_entry_stride + d
        tl.store(dst, x)


def bf16_index_k_cache_write(
    k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor
) -> None:
    """Write BF16 keys `k[t]` at `slot_mapping[t]` (negative: skipped) of the
    paged `[num_pages, page_size, head_dim]` cache."""
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    assert k.dim() == 2 and k.stride(-1) == 1 and k.shape[0] >= num_tokens
    assert kv_cache.dim() == 3 and kv_cache.stride(-1) == 1
    assert kv_cache.shape[2] == k.shape[1] and kv_cache.dtype == k.dtype
    _bf16_index_k_cache_write_kernel[(num_tokens,)](
        k,
        k.stride(0),
        slot_mapping,
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        D=k.shape[1],
        num_warps=1,
    )


@triton.jit
def _bf16_index_k_gather_kernel(
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    block_table_ptr,
    block_table_stride,
    cu_seq_lens_ptr,
    out_ptr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    block = tl.program_id(1)
    start = tl.load(cu_seq_lens_ptr + req)
    end = tl.load(cu_seq_lens_ptr + req + 1)
    pos = block * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = pos < end - start
    page = tl.load(
        block_table_ptr + req.to(tl.int64) * block_table_stride + pos // page_size,
        mask=mask,
        other=0,
    ).to(tl.int64)
    entry = (pos % page_size).to(tl.int64)
    d = tl.arange(0, D)
    src = (
        cache_ptr
        + page[:, None] * cache_block_stride
        + entry[:, None] * cache_entry_stride
        + d[None, :]
    )
    x = tl.load(src, mask=mask[:, None], other=0.0)
    dst = out_ptr + (start + pos).to(tl.int64)[:, None] * D + d[None, :]
    tl.store(dst, x, mask=mask[:, None])


def bf16_index_k_gather(
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    num_reqs: int,
    max_seq_len: int,
) -> None:
    """Gather request `r`'s keys `[0, cu_seq_lens[r+1] - cu_seq_lens[r])` from
    the paged cache into `out[cu_seq_lens[r]:cu_seq_lens[r+1]]`."""
    if num_reqs == 0 or max_seq_len <= 0:
        return
    assert out.dim() == 2 and out.is_contiguous()
    assert block_table.stride(-1) == 1
    grid = (num_reqs, cdiv(max_seq_len, _GATHER_BLOCK_T))
    _bf16_index_k_gather_kernel[grid](
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        block_table,
        block_table.stride(0),
        cu_seq_lens,
        out,
        D=out.shape[1],
        BLOCK_T=_GATHER_BLOCK_T,
        num_warps=4,
    )


@triton.jit
def _bf16_mqa_logits_kernel(
    q_ptr,
    q_stride_t,
    q_stride_h,
    w_ptr,
    w_stride_t,
    k_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    out_stride,
    num_rows,
    num_keys,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_rows
    ks = tl.load(ks_ptr + rows, mask=row_mask, other=2147483647)
    ke = tl.load(ke_ptr + rows, mask=row_mask, other=0)
    n0 = pid_n * BLOCK_N
    # Skip tiles outside every row's key range: the top-k reads [ks, ke) only.
    if (n0 < tl.max(ke, axis=0)) & (n0 + BLOCK_N > tl.min(ks, axis=0)):
        cols = n0 + tl.arange(0, BLOCK_N)
        col_mask = cols < num_keys
        d = tl.arange(0, D)
        rows64 = rows.to(tl.int64)
        k_t = tl.load(
            k_ptr + cols.to(tl.int64)[None, :] * D + d[:, None],
            mask=col_mask[None, :],
            other=0.0,
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for h in tl.static_range(H):
            q = tl.load(
                q_ptr + rows64[:, None] * q_stride_t + h * q_stride_h + d[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            s = tl.dot(q, k_t)
            w = tl.load(
                w_ptr + rows64 * w_stride_t + h, mask=row_mask, other=0.0
            ).to(tl.float32)
            acc += tl.maximum(s, 0.0) * w[:, None]
        valid = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
        acc = tl.where(valid, acc, float("-inf"))
        tl.store(
            out_ptr + rows64[:, None] * out_stride + cols[None, :],
            acc,
            mask=row_mask[:, None] & col_mask[None, :],
        )


def bf16_mqa_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
) -> torch.Tensor:
    """FP32 logits `[rows, num_keys]` of `rows` tokens over gathered keys:
    column `n` of row `m` is the score of key `n` when `ks[m] <= n < ke[m]`,
    -inf elsewhere (tiles outside every row's range are left unwritten)."""
    num_rows, num_heads, head_dim = q.shape
    num_keys = k.shape[0]
    assert q.stride(-1) == 1 and k.is_contiguous() and k.shape[1] == head_dim
    logits = torch.empty((num_rows, num_keys), dtype=torch.float32, device=q.device)
    if num_rows == 0 or num_keys == 0:
        return logits
    grid = (cdiv(num_rows, _PREFILL_BLOCK_M), cdiv(num_keys, _PREFILL_BLOCK_N))
    _bf16_mqa_logits_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        k,
        ks,
        ke,
        logits,
        logits.stride(0),
        num_rows,
        num_keys,
        H=num_heads,
        D=head_dim,
        BLOCK_M=_PREFILL_BLOCK_M,
        BLOCK_N=_PREFILL_BLOCK_N,
        num_warps=4,
        num_stages=2,
    )
    return logits


@triton.jit
def _bf16_paged_mqa_logits_kernel(
    q_ptr,
    q_stride_t,
    q_stride_h,
    w_ptr,
    w_stride_t,
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    block_table_ptr,
    block_table_stride,
    row_ends_ptr,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    HP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    row64 = row.to(tl.int64)
    row_end = tl.load(row_ends_ptr + row)
    h = tl.arange(0, HP)
    d = tl.arange(0, D)
    head_mask = h < H
    q = tl.load(
        q_ptr + row64 * q_stride_t + h[:, None] * q_stride_h + d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    w = tl.load(w_ptr + row64 * w_stride_t + h, mask=head_mask, other=0.0).to(
        tl.float32
    )
    for n0 in range(split * BLOCK_N, row_end, NUM_SPLITS * BLOCK_N):
        pos = n0 + tl.arange(0, BLOCK_N)
        pos_mask = pos < row_end
        page = tl.load(
            block_table_ptr + row64 * block_table_stride + pos // page_size,
            mask=pos_mask,
            other=0,
        ).to(tl.int64)
        entry = (pos % page_size).to(tl.int64)
        k_t = tl.load(
            cache_ptr
            + page[None, :] * cache_block_stride
            + entry[None, :] * cache_entry_stride
            + d[:, None],
            mask=pos_mask[None, :],
            other=0.0,
        )
        s = tl.dot(q, k_t)
        logit = tl.sum(tl.maximum(s, 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + row64 * out_stride + pos, logit, mask=pos_mask)


def bf16_paged_mqa_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    num_sms: int,
) -> torch.Tensor:
    """FP32 logits `[rows, width]` of decode rows straight from the cache
    pages: column `n < row_ends[r]` of row `r` is the score of the request's
    key `n` (pages `block_table[r]`); later columns are left unwritten."""
    num_rows, num_heads, head_dim = q.shape
    assert q.stride(-1) == 1 and block_table.stride(-1) == 1
    assert kv_cache.dim() == 3 and kv_cache.stride(-1) == 1
    assert kv_cache.shape[2] == head_dim and num_heads <= _DOT_MIN_M
    logits = torch.empty((num_rows, width), dtype=torch.float32, device=q.device)
    if num_rows == 0:
        return logits
    # Static per (rows, width), so CUDA graphs capture one launch shape.
    num_splits = max(
        1,
        min(
            cdiv(width, _DECODE_BLOCK_N),
            cdiv(_DECODE_PROGRAMS_PER_SM * num_sms, num_rows),
        ),
    )
    _bf16_paged_mqa_logits_kernel[(num_rows, num_splits)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        block_table,
        block_table.stride(0),
        row_ends,
        logits,
        logits.stride(0),
        H=num_heads,
        HP=_DOT_MIN_M,
        D=head_dim,
        BLOCK_N=_DECODE_BLOCK_N,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return logits




@triton.jit
def _int8_index_k_cache_write_kernel(
    k_ptr,
    k_stride,
    slot_mapping_ptr,
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    D: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot >= 0:
        d = tl.arange(0, D)
        x = tl.load(k_ptr + token.to(tl.int64) * k_stride + d).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        scale = amax / 127.0
        q = tl.clamp(tldevice.rint(x / scale), -127.0, 127.0).to(tl.int8)
        page = slot // page_size
        entry = slot % page_size
        dst = cache_ptr + page * cache_block_stride + entry * cache_entry_stride
        tl.store(dst + d, q.to(tl.uint8, bitcast=True))
        tl.store((dst + D).to(tl.pointer_type(tl.float32)), scale)


def int8_index_k_cache_write(
    k: torch.Tensor, kv_cache: torch.Tensor, slot_mapping: torch.Tensor
) -> None:
    """Write INT8 keys `k[t]` + fp32 scale into 132-byte paged cache rows."""
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    d = k.shape[1]
    assert k.dim() == 2 and k.stride(-1) == 1 and k.shape[0] >= num_tokens
    assert kv_cache.dim() == 3 and kv_cache.stride(-1) == 1
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[2] == d + (d // 128) * 4
    _int8_index_k_cache_write_kernel[(num_tokens,)](
        k,
        k.stride(0),
        slot_mapping,
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        D=d,
        num_warps=1,
    )


@triton.jit
def _int8_index_k_gather_kernel(
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    block_table_ptr,
    block_table_stride,
    cu_seq_lens_ptr,
    out_ptr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    t0 = tl.program_id(1) * BLOCK_T
    start = tl.load(cu_seq_lens_ptr + req)
    end = tl.load(cu_seq_lens_ptr + req + 1)
    seq_len = end - start
    pos = t0 + tl.arange(0, BLOCK_T)
    mask = pos < seq_len
    page = tl.load(
        block_table_ptr + req.to(tl.int64) * block_table_stride + pos // page_size,
        mask=mask,
        other=0,
    ).to(tl.int64)
    entry = (pos % page_size).to(tl.int64)
    d = tl.arange(0, D)
    row = cache_ptr + page * cache_block_stride + entry * cache_entry_stride
    q_u8 = tl.load(row[:, None] + d[None, :], mask=mask[:, None], other=0)
    scale = tl.load(
        (row + D).to(tl.pointer_type(tl.float32)), mask=mask, other=0.0
    )
    x = (q_u8.to(tl.int8, bitcast=True).to(tl.float32) * scale[:, None]).to(
        tl.bfloat16
    )
    dst = out_ptr + (start + pos).to(tl.int64)[:, None] * D + d[None, :]
    tl.store(dst, x, mask=mask[:, None])


def int8_index_k_gather(
    kv_cache: torch.Tensor,
    out: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    num_reqs: int,
    max_seq_len: int,
) -> None:
    if num_reqs == 0 or max_seq_len <= 0:
        return
    assert out.dim() == 2 and out.is_contiguous()
    assert block_table.stride(-1) == 1
    grid = (num_reqs, cdiv(max_seq_len, _GATHER_BLOCK_T))
    _int8_index_k_gather_kernel[grid](
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        block_table,
        block_table.stride(0),
        cu_seq_lens,
        out,
        D=out.shape[1],
        BLOCK_T=_GATHER_BLOCK_T,
        num_warps=4,
    )


@triton.jit
def _int8_paged_mqa_logits_kernel(
    q_ptr,
    q_stride_t,
    q_stride_h,
    w_ptr,
    w_stride_t,
    cache_ptr,
    cache_block_stride,
    cache_entry_stride,
    page_size,
    block_table_ptr,
    block_table_stride,
    row_ends_ptr,
    out_ptr,
    out_stride,
    H: tl.constexpr,
    HP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    row64 = row.to(tl.int64)
    row_end = tl.load(row_ends_ptr + row)
    h = tl.arange(0, HP)
    d = tl.arange(0, D)
    head_mask = h < H
    q = tl.load(
        q_ptr + row64 * q_stride_t + h[:, None] * q_stride_h + d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    w = tl.load(w_ptr + row64 * w_stride_t + h, mask=head_mask, other=0.0).to(
        tl.float32
    )
    for n0 in range(split * BLOCK_N, row_end, NUM_SPLITS * BLOCK_N):
        pos = n0 + tl.arange(0, BLOCK_N)
        pos_mask = pos < row_end
        page = tl.load(
            block_table_ptr + row64 * block_table_stride + pos // page_size,
            mask=pos_mask,
            other=0,
        ).to(tl.int64)
        entry = (pos % page_size).to(tl.int64)
        row_ptr = cache_ptr + page * cache_block_stride + entry * cache_entry_stride
        k_u8 = tl.load(
            row_ptr[None, :] + d[:, None],
            mask=pos_mask[None, :],
            other=0,
        )
        k_scale = tl.load(
            (row_ptr + D).to(tl.pointer_type(tl.float32)),
            mask=pos_mask,
            other=0.0,
        )
        k_t = k_u8.to(tl.int8, bitcast=True).to(q.dtype)
        s = tl.dot(q, k_t) * k_scale[None, :]
        logit = tl.sum(tl.maximum(s, 0.0) * w[:, None], axis=0)
        tl.store(out_ptr + row64 * out_stride + pos, logit, mask=pos_mask)


def int8_paged_mqa_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    num_sms: int,
) -> torch.Tensor:
    num_rows, num_heads, head_dim = q.shape
    assert q.stride(-1) == 1 and block_table.stride(-1) == 1
    assert kv_cache.dim() == 3 and kv_cache.stride(-1) == 1
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[2] == head_dim + 4
    assert num_heads <= _DOT_MIN_M
    logits = torch.empty((num_rows, width), dtype=torch.float32, device=q.device)
    if num_rows == 0:
        return logits
    num_splits = max(
        1,
        min(
            cdiv(width, _DECODE_BLOCK_N),
            cdiv(_DECODE_PROGRAMS_PER_SM * num_sms, num_rows),
        ),
    )
    _int8_paged_mqa_logits_kernel[(num_rows, num_splits)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        kv_cache,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.shape[1],
        block_table,
        block_table.stride(0),
        row_ends,
        logits,
        logits.stride(0),
        H=num_heads,
        HP=_DOT_MIN_M,
        D=head_dim,
        BLOCK_N=_DECODE_BLOCK_N,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return logits


@functools.cache
def _num_sms(device: torch.device) -> int:
    from vllm.utils.platform_utils import num_compute_units

    return num_compute_units(device.index or 0)


def _reserve_profile_memory(
    device: torch.device,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
) -> None:
    """Allocate the op's peak transient memory once for the memory profile:
    the key-gather workspace, the top-k workspace, and the larger of a
    prefill chunk's FP32 logits and a decode step's."""
    from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
    from vllm.v1.worker.workspace import current_workspace_manager

    current_workspace_manager().get_simultaneous(
        ((total_seq_lens, head_dim), torch.bfloat16),
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
    )
    max_decode_tokens = 0
    if (cfg := get_current_vllm_config_or_none()) is not None:
        max_decode_tokens = min(
            cfg.scheduler_config.max_num_seqs,
            cfg.scheduler_config.max_num_batched_tokens,
        ) * (1 + cfg.num_speculative_tokens)
    logits_bytes = max(
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        max_decode_tokens * round_up(max_model_len, 64) * torch.float32.itemsize,
    )
    _ = torch.empty(logits_bytes, dtype=torch.uint8, device=device)


def _prefill_topk(
    metadata,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    topk_backend: str,
) -> None:
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.attention.backends.mla.indexer import dense_logits_rows
    from vllm.v1.worker.workspace import current_workspace_manager

    prefill = metadata.prefill
    assert prefill.shardq_gather_indices is None, (
        "The SM8x BF16 indexer supports no ShardQ prefill"
    )
    head_dim = q.shape[-1]
    max_keys = max(c.max_local_total_seq_lens for c in prefill.chunks)
    (k_all,) = current_workspace_manager().get_simultaneous(
        ((max_keys, head_dim), torch.bfloat16)
    )
    topk = get_indexer_topk(topk_backend)
    for chunk in prefill.chunks:
        assert chunk.pcp_deinterleave_idx is None
        num_keys = chunk.local_total_seq_lens
        k = k_all[:num_keys]
        if not chunk.skip_kv_gather and num_keys > 0:
            assert chunk.local_cu_seq_lens is not None
            gather_fn = (
                int8_index_k_gather
                if kv_cache.dtype == torch.uint8
                else bf16_index_k_gather
            )
            gather_fn(
                kv_cache,
                k,
                chunk.block_table,
                chunk.local_cu_seq_lens,
                chunk.num_reqs,
                chunk.max_seqlen_k,
            )
        row_start, row_end = chunk.token_start, chunk.token_end
        chunk_topk = topk_indices_buffer[row_start:row_end, :topk_tokens]
        if num_keys == 0 or row_end == row_start:
            chunk_topk.fill_(-1)
            continue
        # Uncompressed logits: each row is num_keys wide.
        step = dense_logits_rows(num_keys)
        for sub in range(0, row_end - row_start, step):
            rows = slice(sub, min(sub + step, row_end - row_start))
            tokens = slice(row_start + rows.start, row_start + rows.stop)
            row_ks = chunk.cu_seqlen_ks[rows]
            row_ke = chunk.cu_seqlen_ke[rows]
            logits = bf16_mqa_logits(q[tokens], weights[tokens], k, row_ks, row_ke)
            # Indices relative to each row's start: request-relative positions.
            topk.forward_prefill(logits, row_ks, row_ke, chunk_topk[rows], topk_tokens)
            del logits


def _decode_topk(
    metadata,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    topk_backend: str,
) -> None:
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk

    decode = metadata.decode
    rows = metadata.num_decode_tokens
    assert decode.global_seq_lens is None, "SM8x BF16 indexer: no DCP"
    assert not decode.requires_padding, (
        "SM8x BF16 indexer: decode rows must be flattened (one row per token)"
    )
    # One row per decode token: its own causal length and block table row
    # (flattened MTP decode), or one token per request (plain decode).
    row_ends = decode.seq_lens.reshape(-1)
    assert row_ends.numel() == rows, (
        f"SM8x BF16 indexer expects one decode row per token, got "
        f"seq_lens {tuple(decode.seq_lens.shape)} for {rows} tokens"
    )
    assert row_ends.dtype == torch.int32
    block_table = decode.block_table[:rows]
    # Capture runs with max_seq_len == max_model_len: graphs see full rows.
    width = min(round_up(max_model_len, 4), round_up(max(metadata.max_seq_len, 1), 64))
    paged_fn = (
        int8_paged_mqa_logits
        if kv_cache.dtype == torch.uint8
        else bf16_paged_mqa_logits
    )
    logits = paged_fn(
        q[:rows],
        weights[:rows],
        kv_cache,
        block_table,
        row_ends,
        width,
        _num_sms(q.device),
    )
    get_indexer_topk(topk_backend)(
        logits,
        row_ends,
        1,
        topk_indices_buffer[:rows, :topk_tokens],
        topk_tokens,
        metadata.max_seq_len,
    )


def sm8x_bf16_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    skip_topk_buffer_clear: bool,
    topk_backend: str,
) -> torch.Tensor:
    """The SM8x BF16 body of the `sparse_attn_indexer` op (see module doc).

    q: `[tokens, heads, head_dim]` BF16 queries; k: `[tokens, head_dim]` BF16
    keys to insert; weights: `[tokens, heads]` head weights (scale folded in).
    """
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    assert q.dtype == torch.bfloat16 and q.dim() == 3, (
        "The SM8x indexer takes BF16 queries [tokens, heads, head_dim]; FP8/FP4 "
        "indexers need DeepGEMM (SM90+)"
    )
    head_dim = q.shape[-1]
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        # Profiling run: reserve the transient memory of a real step.
        _reserve_profile_memory(q.device, head_dim, max_model_len, total_seq_lens)
        return topk_indices_buffer
    metadata = attn_metadata[k_cache_prefix]
    assert isinstance(metadata, DeepseekV32IndexerMetadata)
    assert kv_cache.dtype in (torch.bfloat16, torch.uint8), (
        f"SM8x indexer needs BF16 or INT8 uint8 K cache, got {kv_cache.dtype}"
    )

    slot_mapping = metadata.slot_mapping
    num_tokens = slot_mapping.shape[0]
    if not skip_k_cache_insert:
        assert k is not None
        write_fn = (
            int8_index_k_cache_write
            if kv_cache.dtype == torch.uint8
            else bf16_index_k_cache_write
        )
        write_fn(k[:num_tokens], kv_cache, slot_mapping)

    if not skip_topk_buffer_clear:
        topk_indices_buffer[: hidden_states.shape[0]] = -1
    if metadata.prefill is not None and metadata.prefill.chunks:
        _prefill_topk(
            metadata,
            kv_cache,
            q,
            weights,
            topk_tokens,
            topk_indices_buffer,
            topk_backend,
        )
    if metadata.num_decodes > 0 and metadata.num_decode_tokens > 0:
        assert metadata.decode is not None
        _decode_topk(
            metadata,
            kv_cache,
            q,
            weights,
            topk_tokens,
            max_model_len,
            topk_indices_buffer,
            topk_backend,
        )
    return topk_indices_buffer


@functools.cache
def warmup_sm8x_indexer_kernels(
    num_heads: int, head_dim: int, use_int8: bool, device_index: int
) -> None:
    """Pre-compile SM8x prefill & paged-decode indexer Triton kernels."""
    dev = torch.device(f"cuda:{device_index}")
    q = torch.zeros((4, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
    w = torch.ones((4, num_heads), dtype=torch.float32, device=dev)
    k = torch.zeros((64, head_dim), dtype=torch.bfloat16, device=dev)
    ks = torch.zeros((4,), dtype=torch.int32, device=dev)
    ke = torch.full((4,), 64, dtype=torch.int32, device=dev)
    _ = bf16_mqa_logits(q, w, k, ks, ke)
    bt = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    row_ends = torch.full((4,), 64, dtype=torch.int32, device=dev)
    num_sms = _num_sms(dev)
    if use_int8:
        cache = torch.zeros((2, 64, head_dim + 4), dtype=torch.uint8, device=dev)
        _ = int8_paged_mqa_logits(q, w, cache, bt, row_ends, 64, num_sms)
        _ = int8_paged_mqa_logits(q, w, cache, bt, row_ends, 4096, num_sms)
    else:
        cache = torch.zeros((2, 64, head_dim), dtype=torch.bfloat16, device=dev)
        _ = bf16_paged_mqa_logits(q, w, cache, bt, row_ends, 64, num_sms)
        _ = bf16_paged_mqa_logits(q, w, cache, bt, row_ends, 4096, num_sms)
