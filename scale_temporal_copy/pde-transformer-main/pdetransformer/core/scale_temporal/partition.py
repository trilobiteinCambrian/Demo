"""规则网格上的无相交子集多尺度划分，接到 ``stream_block_PDE.py`` 的 ``scale_schedule``。

每个 patch 只属于一个尺度（SAR ``graph.scale`` 的差集语义），粗档是细网格的真子集，
不做 avg-pool。一帧序列按粗→细拼接，``L_frame = Hp * Wp``。

``method='stride'``：嵌套步长再差集。``method='guillard'``：patch 网格上的 Guillard 独立集粗化。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ScaleSchedule = List[Tuple[int, int, int]]


def _require_divisible(height: int, width: int, patch_size: int, num_scales: int, method: str) -> Tuple[int, int]:
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f'H,W must be divisible by patch_size, got {(height, width, patch_size)}')
    height_p, width_p = height // patch_size, width // patch_size
    if method == 'stride' and num_scales > 1:
        factor = 2 ** (num_scales - 1)
        if height_p % factor != 0 or width_p % factor != 0:
            raise ValueError(
                f'stride method needs Hp,Wp divisible by {factor}, got patch grid {(height_p, width_p)}'
            )
    return height_p, width_p


def grid_pos(height: int, width: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """行优先节点坐标，形状 ``(H*W, 2)``，值为 ``(y, x)``。"""
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)


def grid_edge_index(
    height: int,
    width: int,
    connectivity: int = 8,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """规则网格无向边（双向），按终点列排序，供 Guillard 的 ``split(indegree)`` 使用。"""
    if connectivity not in (4, 8):
        raise ValueError(f'connectivity must be 4 or 8, got {connectivity}')
    if connectivity == 8:
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    else:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    ys = torch.arange(height, device=device)
    xs = torch.arange(width, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    parts = []
    for dy, dx in offsets:
        ny, nx = yy + dy, xx + dx
        valid = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
        src = (yy * width + xx)[valid]
        dst = (ny * width + nx)[valid]
        parts.append(torch.stack([src, dst], dim=0))
    edge_index = torch.cat(parts, dim=1)
    return _sort_edges_by_dst(edge_index, num_nodes=height * width)


def _sort_edges_by_dst(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return edge_index
    src, dst = edge_index[0], edge_index[1]
    order = torch.argsort(dst.to(torch.int64) * num_nodes + src.to(torch.int64))
    src, dst = src[order], dst[order]
    pair = src.to(torch.int64) * num_nodes + dst.to(torch.int64)
    keep = torch.ones(pair.shape[0], dtype=torch.bool, device=pair.device)
    if pair.numel() > 1:
        keep[1:] = pair[1:] != pair[:-1]
    return torch.stack([src[keep], dst[keep]], dim=0)


def guillard_coarsening(
    pos: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: Optional[int] = None,
    max_iter: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """与 SAR ``guillard_coarsening`` 相同的独立集粗化 + 最近粗邻接父节点。

    Returns:
        coarse_mask: ``(num_nodes,)`` 保留为下一层的节点。
        idxHR_to_idxLR: 细节点 → 粗图下标。
    """
    if pos.shape[0] < 1:
        raise ValueError('Expected at least 1 node')
    if num_nodes is None:
        num_nodes = int(pos.shape[0])
    device = pos.device
    if edge_index.numel() == 0:
        coarse_mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
        idx = torch.arange(num_nodes, device=device)
        return coarse_mask, idx

    edge_index = _sort_edges_by_dst(edge_index, num_nodes=num_nodes)
    row, col = edge_index
    indegree = col.bincount(minlength=num_nodes)
    senders = row.split(indegree.tolist())
    coarse_mask = torch.ones(num_nodes, dtype=torch.bool, device=device)
    for coarse_node, s in zip(coarse_mask, senders):
        if coarse_node:
            coarse_mask[s] = False

    parents = torch.arange(num_nodes, device=device)
    for i, coarse_node, s in zip(range(num_nodes), coarse_mask, senders):
        if not coarse_node:
            dist = torch.norm(pos[i] - pos[s], dim=1)
            dist = dist.clone()
            dist[~coarse_mask[s]] = float('inf')
            if dist.numel() > 0 and dist.min() < float('inf'):
                parents[i] = s[dist.argmin()]
            else:
                parents[i] = -1

    n_iter = 0
    while (parents == -1).any():
        n_iter += 1
        for i, s in zip(range(num_nodes), senders):
            if parents[i] == -1:
                s_ok = s[parents[s] != -1]
                if s_ok.numel() == 0:
                    continue
                dist = torch.norm(pos[i] - pos[s_ok], dim=1)
                parents[i] = parents[s_ok[dist.argmin()]]
        if n_iter >= max_iter:
            raise RuntimeError(
                'Maximum number of iterations reached in Guillard coarsening during cluster creation.'
            )

    idxHR_to_idxLR = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
    idxHR_to_idxLR[coarse_mask] = torch.arange(int(coarse_mask.sum()), device=device)
    idxHR_to_idxLR = idxHR_to_idxLR[parents]
    return coarse_mask, idxHR_to_idxLR


def pool_edges(
    coarse_mask: torch.Tensor,
    idxHR_to_idxLR: torch.Tensor,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """把细边映射到粗图并去掉自环、重复边。"""
    coarse_num_nodes = int(coarse_mask.sum())
    if edge_index.numel() == 0 or coarse_num_nodes == 0:
        return edge_index.new_zeros((2, 0))
    coarse_edge_index = idxHR_to_idxLR[edge_index]
    keep = coarse_edge_index[0] != coarse_edge_index[1]
    coarse_edge_index = coarse_edge_index[:, keep]
    return _sort_edges_by_dst(coarse_edge_index, num_nodes=coarse_num_nodes)


def guillard_coarsening_grid(
    height: int,
    width: int,
    connectivity: int = 8,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对 ``height × width`` 网格做一次 Guillard 粗化。"""
    pos = grid_pos(height, width, device=device)
    edge_index = grid_edge_index(height, width, connectivity=connectivity, device=device)
    coarse_mask, idxHR_to_idxLR = guillard_coarsening(pos, edge_index, num_nodes=height * width)
    return coarse_mask, idxHR_to_idxLR, pos, edge_index


def build_stride_scale_map(
    height_p: int,
    width_p: int,
    num_scales: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """嵌套步长差集。``scale_map[i,j]``：0=最粗 … K-1=最细。"""
    if num_scales < 1:
        raise ValueError('num_scales must be >= 1')
    factor = 2 ** (num_scales - 1)
    if height_p % factor != 0 or width_p % factor != 0:
        raise ValueError(f'patch grid {(height_p, width_p)} not divisible by {factor}')
    ys = torch.arange(height_p, device=device)
    xs = torch.arange(width_p, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    scale_map = torch.full((height_p, width_p), num_scales - 1, dtype=torch.long, device=device)
    for k in reversed(range(num_scales)):
        stride = 2 ** (num_scales - 1 - k)
        member = (yy % stride == 0) & (xx % stride == 0)
        scale_map = torch.where(member, torch.as_tensor(k, device=device, dtype=torch.long), scale_map)
    return scale_map


def build_guillard_scale_map(
    height_p: int,
    width_p: int,
    num_scales: int,
    connectivity: int = 8,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """多次 Guillard 嵌套粗化后再取差集，标签 0=最粗 … K-1=最细。"""
    if num_scales < 1:
        raise ValueError('num_scales must be >= 1')
    n = height_p * width_p
    pos = grid_pos(height_p, width_p, device=device)
    edge_index = grid_edge_index(height_p, width_p, connectivity=connectivity, device=device)
    sar_scale = torch.ones(n, dtype=torch.long, device=device)
    cur_orig = torch.arange(n, device=device)
    cur_pos, cur_edge = pos, edge_index
    for i in range(num_scales - 1):
        if cur_pos.shape[0] <= 1:
            break
        coarse_mask, idxHR_to_idxLR = guillard_coarsening(cur_pos, cur_edge, num_nodes=cur_pos.shape[0])
        preserved = cur_orig[coarse_mask]
        sar_scale[preserved] = i + 2
        cur_edge = pool_edges(coarse_mask, idxHR_to_idxLR, cur_edge)
        cur_pos = cur_pos[coarse_mask]
        cur_orig = preserved
    return (num_scales - sar_scale).reshape(height_p, width_p)


def _coarsest_is_stride_rect(scale_map: torch.Tensor, num_scales: int) -> Optional[Tuple[int, int]]:
    """若最粗档恰好是 stride 格子，返回 ``(hp0, wp0)``，否则 None。"""
    height_p, width_p = scale_map.shape
    factor = 2 ** (num_scales - 1)
    if height_p % factor != 0 or width_p % factor != 0:
        return None
    hp0, wp0 = height_p // factor, width_p // factor
    ys = torch.arange(height_p, device=scale_map.device)
    xs = torch.arange(width_p, device=scale_map.device)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    expected = (yy % factor == 0) & (xx % factor == 0)
    if torch.equal(scale_map == 0, expected) and int(expected.sum()) == hp0 * wp0:
        return hp0, wp0
    return None


def scale_schedule_from_map(scale_map: torch.Tensor, num_scales: int) -> ScaleSchedule:
    """最粗且为矩形时用 ``(1, hp, wp)``，其余差集用 ``(1, 1, n_k)``。"""
    schedule: ScaleSchedule = []
    rect = _coarsest_is_stride_rect(scale_map, num_scales)
    for k in range(num_scales):
        n_k = int((scale_map == k).sum().item())
        if n_k == 0:
            raise ValueError(f'scale {k} is empty; coarsening dropped a level on this grid')
        if k == 0 and rect is not None:
            schedule.append((1, rect[0], rect[1]))
        else:
            schedule.append((1, 1, n_k))
    return schedule


def indices_from_scale_map(scale_map: torch.Tensor, num_scales: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按粗→细、档内行优先构造 gather / scatter / token_yx。"""
    height_p, width_p = scale_map.shape
    device = scale_map.device
    flat = scale_map.reshape(-1)
    chunks = []
    for k in range(num_scales):
        loc = torch.nonzero(flat == k, as_tuple=False).squeeze(-1)
        chunks.append(loc)
    gather_index = torch.cat(chunks, dim=0)
    length = gather_index.numel()
    scatter_index = torch.empty(length, dtype=torch.long, device=device)
    scatter_index[gather_index] = torch.arange(length, device=device)
    ys = torch.arange(height_p, device=device)
    xs = torch.arange(width_p, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    yx = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
    token_yx = yx[gather_index]
    return gather_index, scatter_index, token_yx


def unfold_patches(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """``(B, T, C, H, W)`` → ``(B, T, Hp, Wp, C*p*p)``。"""
    if x.ndim != 5:
        raise ValueError(f'expected (B,T,C,H,W), got {tuple(x.shape)}')
    batch, time, channels, height, width = x.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f'spatial {(height, width)} not divisible by patch_size={patch_size}')
    height_p, width_p = height // patch_size, width // patch_size
    patches = x.reshape(batch, time, channels, height_p, patch_size, width_p, patch_size)
    patches = patches.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
    return patches.reshape(batch, time, height_p, width_p, channels * patch_size * patch_size)


def fold_patches(patches: torch.Tensor, channels: int, patch_size: int) -> torch.Tensor:
    """``(B, T, Hp, Wp, C*p*p)`` → ``(B, T, C, H, W)``。"""
    if patches.ndim != 5:
        raise ValueError(f'expected (B,T,Hp,Wp,P), got {tuple(patches.shape)}')
    batch, time, height_p, width_p, dim = patches.shape
    expected = channels * patch_size * patch_size
    if dim != expected:
        raise ValueError(f'patch dim {dim} != C*p*p={expected}')
    x = patches.reshape(batch, time, height_p, width_p, channels, patch_size, patch_size)
    x = x.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
    return x.reshape(batch, time, channels, height_p * patch_size, width_p * patch_size)


class DisjointScalePartition(nn.Module):
    """缓存 ``scale_map`` 与 gather/scatter 下标，把完整场编成粗→细序列。"""

    def __init__(
        self,
        height: int,
        width: int,
        num_scales: int,
        patch_size: int = 1,
        method: str = 'stride',
        connectivity: int = 8,
    ) -> None:
        super().__init__()
        if method not in ('stride', 'guillard'):
            raise ValueError(f"method must be 'stride' or 'guillard', got {method}")
        if num_scales < 1:
            raise ValueError('num_scales must be >= 1')
        height_p, width_p = _require_divisible(height, width, patch_size, num_scales, method)
        self.height = height
        self.width = width
        self.height_p = height_p
        self.width_p = width_p
        self.num_scales = num_scales
        self.patch_size = patch_size
        self.method = method
        self.connectivity = connectivity

        if method == 'stride':
            scale_map = build_stride_scale_map(height_p, width_p, num_scales)
        else:
            scale_map = build_guillard_scale_map(
                height_p, width_p, num_scales, connectivity=connectivity,
            )
        schedule = scale_schedule_from_map(scale_map, num_scales)
        gather_index, scatter_index, token_yx = indices_from_scale_map(scale_map, num_scales)

        self.register_buffer('scale_map', scale_map)
        self.register_buffer('gather_index', gather_index)
        self.register_buffer('scatter_index', scatter_index)
        self.register_buffer('token_yx', token_yx)
        self.register_buffer('scale_schedule_tensor', torch.tensor(schedule, dtype=torch.long))

    @property
    def scale_schedule(self) -> ScaleSchedule:
        return [tuple(int(v) for v in row.tolist()) for row in self.scale_schedule_tensor]

    @property
    def l_frame(self) -> int:
        return int(self.gather_index.numel())

    @property
    def counts(self) -> List[int]:
        return [int(np.prod(s)) for s in self.scale_schedule]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, C, H, W)`` → ``(B, T, L_frame, C*p*p)``，按 ``scale_schedule`` 粗→细。"""
        patches = unfold_patches(x, self.patch_size)
        batch, time, height_p, width_p, dim = patches.shape
        if (height_p, width_p) != (self.height_p, self.width_p):
            raise ValueError(
                f'input spatial {(x.shape[-2], x.shape[-1])} != partition '
                f'{(self.height, self.width)}; set sample_size to match the data grid '
                f'(got patch grid {(height_p, width_p)}, expected {(self.height_p, self.width_p)})'
            )
        flat = patches.reshape(batch, time, self.height_p * self.width_p, dim)
        return flat[:, :, self.gather_index]

    def decode(self, tokens: torch.Tensor, channels: int) -> torch.Tensor:
        """``(B, T, L_frame, C*p*p)`` → ``(B, T, C, H, W)``。"""
        if tokens.ndim != 4 or tokens.shape[2] != self.l_frame:
            raise ValueError(f'expected (B,T,{self.l_frame},P), got {tuple(tokens.shape)}')
        batch, time, _, dim = tokens.shape
        flat = tokens.new_zeros(batch, time, self.height_p * self.width_p, dim)
        flat[:, :, self.gather_index] = tokens
        patches = flat.reshape(batch, time, self.height_p, self.width_p, dim)
        return fold_patches(patches, channels=channels, patch_size=self.patch_size)


class MultiScaleFieldEncoder(nn.Module):
    """Partition + patch 线性嵌入 / 解码。

    ``embed`` 给出 ``(B, T, L_frame, C)``；``forward`` 再展平为
    ``(B, T*L_frame, C)`` 供 StreamAttnBlock。``proj_out`` 把 token 投回
    ``C_out * p * p`` 后 ``decode`` 成场。
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        height: int = 128,
        width: int = 128,
        patch_size: int = 8,
        num_scales: int = 3,
        method: str = 'stride',
        connectivity: int = 8,
        out_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.embed_dim = embed_dim
        self.partition = DisjointScalePartition(
            height=height,
            width=width,
            num_scales=num_scales,
            patch_size=patch_size,
            method=method,
            connectivity=connectivity,
        )
        patch_dim_in = in_channels * patch_size * patch_size
        patch_dim_out = self.out_channels * patch_size * patch_size
        self.proj = nn.Linear(patch_dim_in, embed_dim)
        self.proj_out = nn.Linear(embed_dim, patch_dim_out)

    @property
    def scale_schedule(self) -> ScaleSchedule:
        return self.partition.scale_schedule

    @property
    def l_frame(self) -> int:
        return self.partition.l_frame

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, C, H, W)`` → ``(B, T, L_frame, embed_dim)``。"""
        return self.proj(self.partition.encode(x))

    def decode_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """``(B, T, L_frame, embed_dim)`` → ``(B, T, C_out, H, W)``。"""
        return self.partition.decode(self.proj_out(tokens), channels=self.out_channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ScaleSchedule]:
        embedded = self.embed(x)
        batch, time, length, dim = embedded.shape
        return embedded.reshape(batch, time * length, dim), self.scale_schedule
