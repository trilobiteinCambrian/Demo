"""Scale-Temporal Transformer：无相交子集 + BOS StreamAttnBlock，单帧 I/O 对齐 PDE-T。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config

from ..mixed_channels.pde_transformer import LabelEmbedder, PDEOutput
from .partition import MultiScaleFieldEncoder
from .stream_block import (
    BOSTemporalShift,
    RolloutState,
    StreamAttnBlock,
    TemporalKV,
    build_decode_temporal_attn_bias,
    build_sa_temporal_attn_bias,
)


class ScaleTemporalTransformer(ModelMixin, ConfigMixin):
    """``forward``：``(B,C,H,W)`` → 下一帧；``forward_window``：全窗 MSE。"""

    @register_to_config
    def __init__(
        self,
        sample_size: int = 128,
        in_channels: int = 2,
        out_channels: int = 2,
        patch_size: int = 8,
        num_scales: int = 3,
        num_frames: int = 8,
        embed_dim: int = 96,
        num_heads: int = 4,
        depth: int = 8,
        mlp_ratio: float = 4.0,
        num_classes: int = 1000,
        class_dropout_prob: float = 0.0,
        max_constants: int = 5,
        attn_bias_type: str = 'temporal_scale',
        use_kv_cache: bool = True,
        method: str = 'stride',
        connectivity: int = 8,
        drop: float = 0.0,
        drop_path: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        del kwargs
        self.sample_size = sample_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.max_constants = max_constants
        self.attn_bias_type = attn_bias_type
        self.use_kv_cache = use_kv_cache

        self.encoder = MultiScaleFieldEncoder(
            in_channels=in_channels,
            out_channels=out_channels,
            embed_dim=embed_dim,
            height=sample_size,
            width=sample_size,
            patch_size=patch_size,
            num_scales=num_scales,
            method=method,
            connectivity=connectivity,
        )
        l_frame = self.encoder.l_frame
        self.l_frame = l_frame
        self.scale_schedule = self.encoder.scale_schedule
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, l_frame, embed_dim))
        self.bos = BOSTemporalShift(l_frame=l_frame, embed_dim=embed_dim)
        self.y_embedder = LabelEmbedder(num_classes, embed_dim, class_dropout_prob)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 6 * embed_dim))
        self.cond_proj_t = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 3 * embed_dim))
        self.ca_kv_proj = nn.Linear(embed_dim, embed_dim)
        self.const_proj = nn.Linear(1, embed_dim)
        self.blocks = nn.ModuleList([
            StreamAttnBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                kv_dim=embed_dim,
                mlp_ratio=mlp_ratio,
                drop=drop,
                drop_path=drop_path,
            )
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(embed_dim)

        mask_train = build_sa_temporal_attn_bias(
            self.scale_schedule, num_frames, attn_bias_type=attn_bias_type,
        )
        mask_infer = build_sa_temporal_attn_bias(
            self.scale_schedule, 2, attn_bias_type=attn_bias_type,
        )
        self.register_buffer('mask_sa', mask_train['sa'], persistent=False)
        self.register_buffer('mask_temporal', mask_train['temporal'], persistent=False)
        self.register_buffer('mask_temporal_infer', mask_infer['temporal'], persistent=False)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.bos.bos, std=0.02)

    def _pad_constants(
        self,
        constants_norm: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if constants_norm is None:
            return torch.zeros(batch, self.max_constants, device=device, dtype=dtype)
        constants = constants_norm.to(device=device, dtype=dtype)
        if constants.ndim == 1:
            constants = constants.unsqueeze(0)
        if constants.ndim != 2:
            raise ValueError(f'constants_norm expected (B, C), got {tuple(constants.shape)}')
        if constants.shape[0] != batch:
            raise ValueError(f'constants_norm batch {constants.shape[0]} != {batch}')
        width = constants.shape[1]
        if width == self.max_constants:
            return constants
        if width < self.max_constants:
            pad = constants.new_zeros(batch, self.max_constants - width)
            return torch.cat([constants, pad], dim=1)
        return constants[:, :self.max_constants]

    def _condition(
        self,
        class_labels: Optional[torch.Tensor],
        constants_norm: Optional[torch.Tensor],
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        if class_labels is None:
            labels = torch.zeros(batch, dtype=torch.long, device=device)
        else:
            labels = class_labels.long().to(device).reshape(-1)
            if labels.numel() != batch:
                raise ValueError(f'class_labels batch {labels.numel()} != {batch}')
        y = self.y_embedder(labels, self.training).to(dtype=dtype)
        cond_bd = self.cond_proj(y).view(batch, 1, 6, self.embed_dim)
        cond_t = self.cond_proj_t(y).view(batch, 1, 3, self.embed_dim)
        class_tok = self.ca_kv_proj(y).unsqueeze(1)
        constants = self._pad_constants(constants_norm, batch, device, dtype)
        const_tok = self.const_proj(constants.unsqueeze(-1))
        ca_kv = torch.cat([class_tok, const_tok], dim=1)
        return cond_bd, cond_t, ca_kv

    def _attn_bias(self, num_frames: int) -> Dict[str, torch.Tensor]:
        sa = self.mask_sa
        if num_frames == self.num_frames:
            temporal = self.mask_temporal
        elif num_frames == 2:
            temporal = self.mask_temporal_infer
        else:
            built = build_sa_temporal_attn_bias(
                self.scale_schedule, num_frames, attn_bias_type=self.attn_bias_type,
                device=sa.device, dtype=sa.dtype,
            )
            sa = built['sa']
            temporal = built['temporal']
        return {'sa': sa, 'temporal': temporal}

    def _run_blocks(
        self,
        seq: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, length, _ = seq.shape
        if length % self.l_frame != 0:
            raise ValueError(f'seq length {length} not divisible by L_frame={self.l_frame}')
        num_frames = length // self.l_frame
        cond_bd, cond_t, ca_kv = self._condition(
            class_labels, constants_norm, batch, seq.device, seq.dtype,
        )
        attn_bias = self._attn_bias(num_frames)
        for block in self.blocks:
            seq = block(
                seq,
                cond_BD=cond_bd,
                ca_kv=ca_kv,
                attn_bias=attn_bias,
                scale_schedule=self.scale_schedule,
                cond_BD_temporal=cond_t,
            )
        return self.norm_out(seq)

    def _run_blocks_cached(
        self,
        seq: torch.Tensor,
        class_labels: Optional[torch.Tensor],
        constants_norm: Optional[torch.Tensor],
        cache: Optional[List[TemporalKV]],
    ) -> Tuple[torch.Tensor, List[TemporalKV]]:
        batch, length, _ = seq.shape
        if length % self.l_frame != 0:
            raise ValueError(f'seq length {length} not divisible by L_frame={self.l_frame}')
        cond_bd, cond_t, ca_kv = self._condition(
            class_labels, constants_norm, batch, seq.device, seq.dtype,
        )
        new_cache: List[TemporalKV] = []
        if cache is None:
            num_frames = length // self.l_frame
            attn_bias = self._attn_bias(num_frames)
            for block in self.blocks:
                seq, temporal_kv = block(
                    seq,
                    cond_BD=cond_bd,
                    ca_kv=ca_kv,
                    attn_bias=attn_bias,
                    scale_schedule=self.scale_schedule,
                    cond_BD_temporal=cond_t,
                    past_temporal_kv=None,
                    return_temporal_kv=True,
                )
                new_cache.append(temporal_kv)
        else:
            if length != self.l_frame:
                raise ValueError(
                    f'decode step expected one frame ({self.l_frame} tokens), got {length}'
                )
            if len(cache) != len(self.blocks):
                raise ValueError(f'cache layers {len(cache)} != depth {len(self.blocks)}')
            past_slots = cache[0][0].shape[2] // self.l_frame
            decode_mask = build_decode_temporal_attn_bias(
                self.scale_schedule, past_slots, device=seq.device, dtype=self.mask_sa.dtype,
            )
            attn_bias = {'sa': self.mask_sa, 'temporal': decode_mask}
            for block, past_kv in zip(self.blocks, cache):
                seq, temporal_kv = block(
                    seq,
                    cond_BD=cond_bd,
                    ca_kv=ca_kv,
                    attn_bias=attn_bias,
                    scale_schedule=self.scale_schedule,
                    cond_BD_temporal=cond_t,
                    past_temporal_kv=past_kv,
                    return_temporal_kv=True,
                )
                new_cache.append(temporal_kv)
        return self.norm_out(seq), new_cache

    def embed_window(self, x_btc: torch.Tensor) -> torch.Tensor:
        """``(B, T, C, H, W)`` → ``(B, T, L, C)``，含位置编码。"""
        tokens = self.encoder.embed(x_btc)
        return tokens + self.pos_embed

    def forward_window(
        self,
        x_btc: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """训练：``(B, T, C, H, W)`` → 同形状，槽 k 对齐第 k 帧。"""
        if x_btc.ndim != 5:
            raise ValueError(f'expected (B, T, C, H, W), got {tuple(x_btc.shape)}')
        tokens = self.embed_window(x_btc)
        seq = self.bos.train_shift(tokens)
        seq = self._run_blocks(seq, class_labels, constants_norm)
        pred_tokens = seq.reshape(x_btc.shape[0], x_btc.shape[1], self.l_frame, self.embed_dim)
        return self.encoder.decode_tokens(pred_tokens)

    def infer_from_history(
        self,
        x_btc: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """整窗重算：``(B, S, C, H, W)`` → 下一帧 ``(B, C, H, W)``。"""
        if x_btc.ndim != 5:
            raise ValueError(f'expected (B, S, C, H, W), got {tuple(x_btc.shape)}')
        tokens = self.embed_window(x_btc)
        seq = self.bos.infer_prefix(tokens)
        seq = self._run_blocks(seq, class_labels, constants_norm)
        last = self.bos.last_slot(seq).unsqueeze(1)
        return self.encoder.decode_tokens(last).squeeze(1)

    def _prefill(
        self,
        frames_btc: torch.Tensor,
        class_labels: Optional[torch.Tensor],
        constants_norm: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, List[TemporalKV]]:
        tokens = self.embed_window(frames_btc)
        seq = self.bos.infer_prefix(tokens)
        seq, kv = self._run_blocks_cached(seq, class_labels, constants_norm, cache=None)
        last = self.bos.last_slot(seq).unsqueeze(1)
        sample = self.encoder.decode_tokens(last).squeeze(1)
        return sample, kv

    def rollout_step(
        self,
        frame: torch.Tensor,
        cache: Optional[RolloutState],
        class_labels: Optional[torch.Tensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, RolloutState]:
        """一步推理：无 cache 时 prefill ``[BOS, x0]``；窗口满则丢掉最旧真实帧并重建 KV 后再 decode。"""
        if frame.ndim != 4:
            raise ValueError(f'expected (B, C, H, W), got {tuple(frame.shape)}')
        if not self.use_kv_cache:
            raise RuntimeError('rollout_step requires use_kv_cache=True; use infer_from_history')
        if cache is None:
            sample, kv = self._prefill(frame.unsqueeze(1), class_labels, constants_norm)
            return sample, RolloutState(kv, [frame])

        hist = list(cache.frames)
        kv = cache.temporal_kv
        if len(hist) + 1 >= self.num_frames:
            hist = hist[1:]
            if hist:
                hist_t = torch.stack(hist, dim=1)
                _, kv = self._prefill(hist_t, class_labels, constants_norm)
            else:
                sample, kv = self._prefill(frame.unsqueeze(1), class_labels, constants_norm)
                return sample, RolloutState(kv, [frame])

        seq = self.embed_window(frame.unsqueeze(1)).flatten(1, 2)
        seq, kv = self._run_blocks_cached(seq, class_labels, constants_norm, cache=kv)
        sample = self.encoder.decode_tokens(seq.unsqueeze(1)).squeeze(1)
        return sample, RolloutState(kv, hist + [frame])

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ):
        del timestep, cross_attention_kwargs
        if hidden_states.ndim != 4:
            raise ValueError(f'expected (B, C, H, W), got {tuple(hidden_states.shape)}')
        sample = self.infer_from_history(
            hidden_states.unsqueeze(1),
            class_labels=class_labels,
            constants_norm=constants_norm,
        )
        if not return_dict:
            return (sample,)
        return PDEOutput(sample=sample)
