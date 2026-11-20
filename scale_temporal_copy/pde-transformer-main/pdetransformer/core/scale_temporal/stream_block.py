"""尺度因果 + temporal∩scale StreamAttnBlock（SDPA，无 flash-attn / RoPE / flex）。

时间轴：``BOSTemporalShift`` 把 ``[x0..x_{T-1}]`` 变成 ``[BOS, x0..x_{T-2}]``，
槽 k 预测第 k 帧。BOS 是时间槽 0，尺度布局与真实帧相同。
``attn_bias_type='temporal_scale'``：ENMA 块下三角 ∩ ``d_q >= d_k``。
尺度 SA 在每帧 ``L_frame`` 上做 ``d_q >= d_k``。推理时时间 SA 可走 KV cache。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.layers import DropPath
except ImportError:  # pragma: no cover
    from timm.layers import DropPath


ScaleSchedule = Sequence[Tuple[int, int, int]]
TemporalKV = Tuple[torch.Tensor, torch.Tensor]


class RolloutState:
    """推理缓存：每层时间 SA 的 K/V，以及窗口内已观测帧（不含 BOS）。"""

    def __init__(self, temporal_kv: List[TemporalKV], frames: List[torch.Tensor]):
        self.temporal_kv = temporal_kv
        self.frames = frames

ATTN_BIAS_TYPES = ('temporal_scale', 'enma')
_BLOCKED = -1.0e4


def _frame_token_count(scale_schedule: ScaleSchedule) -> int:
    return int(np.sum([np.prod(scale) for scale in scale_schedule]))


def scale_ids_for_frame(
    scale_schedule: ScaleSchedule,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """一帧每个 token 的尺度下标，粗=0 … 细=K-1，形状 ``(L_frame,)``。"""
    parts = [
        torch.full((int(np.prod(pn)),), i, device=device, dtype=dtype)
        for i, pn in enumerate(scale_schedule)
    ]
    if not parts:
        raise ValueError('scale_schedule must be non-empty')
    return torch.cat(parts, dim=0)


def block_lower_triangular_mask(block_size, block_num, use_float=False):
    """ENMA 块下三角：帧内全连，帧间因果。

    float 时可见为 0、不可见为 ``-inf``。
    """
    matrix_size = block_size * block_num
    lower_tri_mask = torch.tril(torch.ones(matrix_size, matrix_size, dtype=torch.bool))
    block = torch.ones(block_size, block_size, dtype=torch.bool)
    blocks = torch.block_diag(*[block for _ in range(block_num)])
    final_mask = torch.logical_or(lower_tri_mask, blocks)

    if use_float:
        return torch.zeros_like(final_mask, dtype=torch.float32).masked_fill_(~final_mask, float('-inf'))
    return ~final_mask


def _as_sdpa_mask(mask: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """SDPA 加法 mask：低精度把 ``-inf`` 换成有限大负数，避免 softmax NaN。"""
    if mask is None:
        return None
    out = mask.to(dtype=dtype)
    if dtype in (torch.float16, torch.bfloat16):
        blocked = torch.tensor(_BLOCKED, dtype=dtype, device=mask.device)
        out = torch.where(mask <= -1e20, blocked, out)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=_BLOCKED)
    return out


def build_sa_temporal_attn_bias(
    scale_schedule: ScaleSchedule,
    num_frames: int,
    attn_bias_type: str = 'temporal_scale',
    pad_to_multiplier: int = 1,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Union[torch.Tensor, int]]:
    """组装 ``sa``（单帧尺度因果）和 ``temporal``（时间∩尺度 或纯 ENMA）。

    ``temporal_scale``：全序列 ``d_q >= d_k`` 与 ENMA 块下三角取交。
    BOS 视为槽 0，尺度下标与真实帧相同。
    """
    if attn_bias_type not in ATTN_BIAS_TYPES:
        raise NotImplementedError(
            f"attn_bias_type must be one of {ATTN_BIAS_TYPES}, got {attn_bias_type!r}"
        )
    if num_frames < 1:
        raise ValueError(f'num_frames must be >= 1, got {num_frames}')

    l_frame = _frame_token_count(scale_schedule)
    l_end = l_frame * num_frames
    d_frame = scale_ids_for_frame(scale_schedule, dtype=torch.float32)
    d_sa = d_frame.view(1, l_frame, 1)
    attn_bias_sa = torch.where(d_sa >= d_sa.transpose(1, 2), 0., float('-inf')).reshape(
        1, 1, l_frame, l_frame,
    )

    enma_mask = block_lower_triangular_mask(l_frame, num_frames, use_float=True)
    enma_mask = enma_mask.reshape(1, 1, l_end, l_end)
    d_all = d_frame.repeat(num_frames).view(1, l_end, 1)
    scale_full = torch.where(d_all >= d_all.transpose(1, 2), 0., float('-inf')).reshape(
        1, 1, l_end, l_end,
    )
    if attn_bias_type == 'temporal_scale':
        attn_bias = torch.minimum(scale_full, enma_mask)
    else:
        attn_bias = enma_mask

    need_to_pad = (l_end + pad_to_multiplier - 1) // pad_to_multiplier * pad_to_multiplier - l_end
    if need_to_pad:
        attn_bias = F.pad(attn_bias, (0, need_to_pad, 0, need_to_pad), value=float('-inf'))
        attn_bias[0, 0, l_end:, 0] = 0
        attn_bias_sa = F.pad(attn_bias_sa, (0, need_to_pad, 0, need_to_pad), value=float('-inf'))
        attn_bias_sa[0, 0, l_frame:, 0] = 0

    if dtype is not None or device is not None:
        attn_bias = attn_bias.to(device=device, dtype=dtype)
        attn_bias_sa = attn_bias_sa.to(device=device, dtype=dtype)
        scale_full = scale_full.to(device=device, dtype=dtype)
        enma_mask = enma_mask.to(device=device, dtype=dtype)

    return {
        'sa': attn_bias_sa,
        'temporal': attn_bias,
        'scale_full': scale_full,
        'enma': enma_mask,
        'l_frame': l_frame,
        'l_end': l_end,
        'need_to_pad': need_to_pad,
    }


def build_decode_temporal_attn_bias(
    scale_schedule: ScaleSchedule,
    num_past_slots: int,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Decode 步：新帧 Q 对 ``past + new`` 的 temporal∩scale mask，形状 ``(1,1,L, S)``。

    新槽是最新时间，时间因果允许看见全部过去槽；再与 ``d_q >= d_k`` 取交。
    """
    if num_past_slots < 0:
        raise ValueError(f'num_past_slots must be >= 0, got {num_past_slots}')
    l_frame = _frame_token_count(scale_schedule)
    d = scale_ids_for_frame(scale_schedule, device=device, dtype=torch.float32)
    d_k = d.repeat(num_past_slots + 1)
    mask = torch.where(
        d[:, None] >= d_k[None, :],
        torch.zeros((), dtype=torch.float32, device=device),
        torch.full((), float('-inf'), dtype=torch.float32, device=device),
    ).view(1, 1, l_frame, -1)
    if dtype is not None or device is not None:
        mask = mask.to(device=device, dtype=dtype)
    return mask


def evict_oldest_real_frame_kv(kv: TemporalKV, l_frame: int) -> TemporalKV:
    """丢掉最旧真实帧（下标 1），保留 BOS（下标 0）。``k,v`` 为 ``(B,H,S,D)``。"""
    key, value = kv
    if key.shape[2] < 2 * l_frame:
        raise ValueError(
            f'cannot evict real frame from sequence length {key.shape[2]} < 2*L={2 * l_frame}'
        )
    key = torch.cat([key[:, :, :l_frame], key[:, :, 2 * l_frame:]], dim=2)
    value = torch.cat([value[:, :, :l_frame], value[:, :, 2 * l_frame:]], dim=2)
    return key, value


def evict_oldest_real_frame_cache(cache: List[TemporalKV], l_frame: int) -> List[TemporalKV]:
    return [evict_oldest_real_frame_kv(kv, l_frame) for kv in cache]


class BOSTemporalShift(nn.Module):
    """ENMA 式时间槽移位：BOS 只在整叠 StreamAttnBlock 之前加一次。

    训练 ``train_shift``：``[x0..x_{T-1}]`` → ``[BOS, x0..x_{T-2}]``，槽 k 预测 ``x_k``。
    推理 ``infer_prefix``：``[x0..x_{S-1}]`` → ``[BOS, x0..x_{S-1}]``，取最后一槽预测下一帧。
    """

    def __init__(self, l_frame: int, embed_dim: int):
        super().__init__()
        if l_frame < 1 or embed_dim < 1:
            raise ValueError(f'l_frame and embed_dim must be >= 1, got {(l_frame, embed_dim)}')
        self.l_frame = l_frame
        self.embed_dim = embed_dim
        self.bos = nn.Parameter(torch.randn(1, 1, l_frame, embed_dim))

    def _check_frames(self, x: torch.Tensor) -> Tuple[int, int, int, int]:
        if x.ndim != 4:
            raise ValueError(f'expected (B, S, L, C), got {tuple(x.shape)}')
        batch, slots, length, dim = x.shape
        if length != self.l_frame or dim != self.embed_dim:
            raise ValueError(
                f'expected L={self.l_frame}, C={self.embed_dim}, got {(length, dim)}'
            )
        return batch, slots, length, dim

    def train_shift(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, L, C)`` → ``(B, T*L, C)``，丢掉最后一帧并前置 BOS。"""
        batch, time, _, _ = self._check_frames(x)
        bos = self.bos.expand(batch, 1, -1, -1)
        tokens = torch.cat([bos, x[:, :-1]], dim=1)
        if tokens.shape[1] != time:
            raise RuntimeError(f'train_shift slot count {tokens.shape[1]} != T={time}')
        return tokens.flatten(1, 2)

    def infer_prefix(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, S, L, C)`` 已观测帧，不丢最后一帧 → ``(B, (S+1)*L, C)``。"""
        batch, slots, _, _ = self._check_frames(x)
        bos = self.bos.expand(batch, 1, -1, -1)
        tokens = torch.cat([bos, x], dim=1)
        if tokens.shape[1] != slots + 1:
            raise RuntimeError(f'infer_prefix slot count {tokens.shape[1]} != S+1={slots + 1}')
        return tokens.flatten(1, 2)

    def last_slot(self, seq: torch.Tensor) -> torch.Tensor:
        """``(B, S*L, C)`` → ``(B, L, C)``，取最后一槽（推理时预测下一帧）。"""
        if seq.ndim != 3 or seq.shape[1] % self.l_frame != 0:
            raise ValueError(f'expected (B, k*L, C) with L={self.l_frame}, got {tuple(seq.shape)}')
        return seq[:, -self.l_frame:]


class RMSNorm(nn.Module):
    """无仿射 RMSNorm；AdaLN 负责 scale / shift。"""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        y = x.float() * rms
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(dtype=x.dtype)


class FFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop) if drop > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, proj_drop: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim {embed_dim} not divisible by num_heads {num_heads}')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[TemporalKV] = None,
        return_kv: bool = False,
    ):
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        mask = _as_sdpa_mask(attn_mask, q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(batch, length, self.embed_dim)
        out = self.proj_drop(self.proj(out))
        if return_kv:
            return out, (k, v)
        return out


class CrossAttention(nn.Module):
    """Batched SDPA；``kv`` 为 ``(B, Lk, C)``，class token + constants tokens。"""

    def __init__(self, embed_dim: int, kv_dim: int, num_heads: int, proj_drop: float = 0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim {embed_dim} not divisible by num_heads {num_heads}')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q = nn.Linear(embed_dim, embed_dim, bias=True)
        self.kv = nn.Linear(kv_dim, embed_dim * 2, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        batch, length_q, _ = q_in.shape
        length_k = kv_in.shape[1]
        q = self.q(q_in).view(batch, length_q, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(kv_in).view(batch, length_k, 2, self.num_heads, self.head_dim).unbind(2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, length_q, self.embed_dim)
        return self.proj_drop(self.proj(out))


class StreamAttnBlock(nn.Module):
    """尺度 SA → 时间 SA → class/constants cross-attn → FFN，shared AdaLN。"""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        kv_dim: Optional[int] = None,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
        cross_attn_layer_scale: float = 1.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        kv_dim = embed_dim if kv_dim is None else kv_dim
        self.C = embed_dim
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.sa = SelfAttention(embed_dim, num_heads, proj_drop=drop)
        self.sa_temporal = SelfAttention(embed_dim, num_heads, proj_drop=drop)
        self.ca = CrossAttention(embed_dim, kv_dim, num_heads, proj_drop=drop)
        hidden = int(embed_dim * mlp_ratio)
        if hidden < 1:
            raise ValueError(f'FFN hidden dim must be >= 1, got {hidden}')
        self.ffn = FFN(embed_dim, hidden, drop=drop)
        self.ln_wo_grad = RMSNorm(embed_dim, eps=norm_eps, elementwise_affine=False)
        self.ca_norm = RMSNorm(embed_dim, eps=norm_eps, elementwise_affine=True)
        self.ada_gss = nn.Parameter(torch.randn(1, 1, 6, embed_dim) / embed_dim ** 0.5)
        self.ada_gss_temporal = nn.Parameter(torch.randn(1, 1, 3, embed_dim) / embed_dim ** 0.5)
        if cross_attn_layer_scale >= 0:
            self.ca_gamma = nn.Parameter(cross_attn_layer_scale * torch.ones(embed_dim))
        else:
            self.ca_gamma = 1.0

    @staticmethod
    def _sequence_to_scale_reshape(x: torch.Tensor, scale_schedule: ScaleSchedule) -> torch.Tensor:
        """``(B, T*L_frame, C)`` → ``(B*T, L_frame, C)``。训练与推理同一路径。"""
        l_frame = _frame_token_count(scale_schedule)
        batch, seq_len, dim = x.shape
        if seq_len % l_frame != 0:
            raise ValueError(f'seq_len {seq_len} not divisible by L_frame={l_frame}')
        num_frames = seq_len // l_frame
        return x.reshape(batch * num_frames, l_frame, dim)

    @staticmethod
    def _scale_to_sequence_reshape(
        x: torch.Tensor, batch: int, scale_schedule: ScaleSchedule,
    ) -> torch.Tensor:
        """``(B*T, L_frame, C)`` → ``(B, T*L_frame, C)``。"""
        del scale_schedule
        return x.reshape(batch, -1, x.shape[-1])

    def forward(
        self,
        x: torch.Tensor,
        cond_BD: torch.Tensor,
        ca_kv: torch.Tensor,
        attn_bias: Dict[str, torch.Tensor],
        scale_schedule: ScaleSchedule,
        cond_BD_temporal: torch.Tensor,
        past_temporal_kv: Optional[TemporalKV] = None,
        return_temporal_kv: bool = False,
    ):
        batch = x.shape[0]
        gamma1, gamma2, scale1, scale2, shift1, shift2 = (self.ada_gss + cond_BD).unbind(2)
        gamma_temporal, scale_temporal, shift_temporal = (
            self.ada_gss_temporal + cond_BD_temporal
        ).unbind(2)

        x_sa = self.ln_wo_grad(x).mul(scale1.add(1)).add(shift1)
        x_sa = self._sequence_to_scale_reshape(x_sa, scale_schedule)
        x_sa = self.sa(x_sa, attn_bias['sa'])
        x_sa = self._scale_to_sequence_reshape(x_sa, batch, scale_schedule)
        x = x + self.drop_path(x_sa * gamma1)

        x_temporal = self.ln_wo_grad(x).mul(scale_temporal.add(1)).add(shift_temporal)
        temporal_out = self.sa_temporal(
            x_temporal,
            attn_bias['temporal'],
            past_kv=past_temporal_kv,
            return_kv=return_temporal_kv,
        )
        if return_temporal_kv:
            x_temporal, temporal_kv = temporal_out
        else:
            x_temporal, temporal_kv = temporal_out, None
        x = x + self.drop_path(x_temporal * gamma_temporal)

        x_ca = self.ca(self.ca_norm(x), ca_kv)
        x = x + x_ca * self.ca_gamma
        x = x + self.drop_path(
            self.ffn(self.ln_wo_grad(x).mul(scale2.add(1)).add(shift2)) * gamma2
        )
        if return_temporal_kv:
            return x, temporal_kv
        return x
