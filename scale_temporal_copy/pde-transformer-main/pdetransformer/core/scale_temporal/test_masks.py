"""mask 手算对拍 + temporal∩scale 性质 + KV cache 与整窗重算 allclose。

用法（在 ``pde-transformer-main`` 下）::

    python -m pdetransformer.core.scale_temporal.test_masks
"""

from __future__ import annotations

import sys

import torch

from pdetransformer.core.scale_temporal.model import ScaleTemporalTransformer
from pdetransformer.core.scale_temporal.stream_block import (
    block_lower_triangular_mask,
    build_sa_temporal_attn_bias,
)


def _visible(mask: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(mask) & (mask > -1e3)


def test_hand_2x2_bos_slot() -> None:
    """2 帧 × 2 尺度、每档 1 token：t0 即 BOS。"""
    scale_schedule = [(1, 1, 1), (1, 1, 1)]
    built = build_sa_temporal_attn_bias(scale_schedule, num_frames=2, attn_bias_type='temporal_scale')
    sa = built['sa'][0, 0]
    temporal = built['temporal'][0, 0]

    sa_hand = torch.tensor([
        [0.0, float('-inf')],
        [0.0, 0.0],
    ])
    # A=t0s0, B=t0s1, C=t1s0, D=t1s1
    temporal_hand = torch.tensor([
        [0.0, float('-inf'), float('-inf'), float('-inf')],
        [0.0, 0.0, float('-inf'), float('-inf')],
        [0.0, float('-inf'), 0.0, float('-inf')],
        [0.0, 0.0, 0.0, 0.0],
    ])
    if not torch.equal(_visible(sa), _visible(sa_hand)):
        raise AssertionError(f'sa visibility mismatch\n got={sa}\n hand={sa_hand}')
    if not torch.equal(_visible(temporal), _visible(temporal_hand)):
        raise AssertionError(
            f'temporal visibility mismatch (BOS=slot0)\n got={temporal}\n hand={temporal_hand}'
        )
    print('ok: 2x2 hand-computed sa / temporal (BOS slot 0)', flush=True)


def test_temporal_is_enma_intersect_scale() -> None:
    scale_schedule = [(1, 1, 1), (1, 1, 2)]
    num_frames = 3
    built = build_sa_temporal_attn_bias(
        scale_schedule, num_frames=num_frames, attn_bias_type='temporal_scale',
    )
    l_frame = int(built['l_frame'])
    l_end = int(built['l_end'])
    enma = block_lower_triangular_mask(l_frame, num_frames, use_float=True).reshape(1, 1, l_end, l_end)
    intersection = torch.minimum(built['scale_full'], enma)
    if not torch.equal(_visible(built['temporal']), _visible(intersection)):
        raise AssertionError('temporal != min(enma, tiled_scale)')
    enma_only = build_sa_temporal_attn_bias(
        scale_schedule, num_frames=num_frames, attn_bias_type='enma',
    )
    if torch.equal(_visible(enma_only['temporal']), _visible(built['temporal'])):
        raise AssertionError('enma and temporal_scale should differ when a frame has multiple scales')
    print('ok: temporal == enma ∩ scale', flush=True)


def test_cache_matches_recompute() -> None:
    torch.manual_seed(0)
    device = torch.device('cpu')
    num_frames = 4
    model = ScaleTemporalTransformer(
        sample_size=16,
        in_channels=2,
        out_channels=2,
        patch_size=8,
        num_scales=2,
        num_frames=num_frames,
        embed_dim=32,
        num_heads=4,
        depth=2,
        class_dropout_prob=0.0,
        max_constants=3,
        attn_bias_type='temporal_scale',
        use_kv_cache=True,
        method='stride',
    ).to(device).eval()

    batch = 2
    total = 6
    xs = torch.randn(batch, total, 2, 16, 16, device=device)
    labels = torch.tensor([0, 1], dtype=torch.long, device=device)
    constants = torch.randn(batch, 3, device=device)

    cache = None
    max_real = num_frames - 1
    with torch.no_grad():
        for t in range(total):
            pred_cache, cache = model.rollout_step(
                xs[:, t], cache, class_labels=labels, constants_norm=constants,
            )
            start = max(0, t + 1 - max_real)
            hist = xs[:, start:t + 1]
            pred_full = model.infer_from_history(
                hist, class_labels=labels, constants_norm=constants,
            )
            if not torch.allclose(pred_cache, pred_full, rtol=1e-4, atol=1e-5):
                err = (pred_cache - pred_full).abs().max().item()
                raise AssertionError(
                    f'cache vs recompute mismatch at t={t}, max abs {err}'
                )
            n_slots = cache.temporal_kv[0][0].shape[2] // model.l_frame
            if n_slots > num_frames:
                raise AssertionError(f'cache slots {n_slots} > num_frames={num_frames}')
    print('ok: KV cache matches full-window recompute (including slide)', flush=True)


def main() -> int:
    test_hand_2x2_bos_slot()
    test_temporal_is_enma_intersect_scale()
    test_cache_matches_recompute()
    print('test_masks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
