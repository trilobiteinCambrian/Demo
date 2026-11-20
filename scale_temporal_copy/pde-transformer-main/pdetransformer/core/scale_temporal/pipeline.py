"""Scale-Temporal 视频 pipeline：每次调用重置 KV cache，逐步 ``rollout_step``。

不依赖 ``DiffusionPipeline``，避免导入时拖入 huggingface_hub；接口对齐 ``VideoPipelineDirect``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


@dataclass
class VideoPipelineOutput:
    videos: np.ndarray


class VideoPipelineScaleTemporal(nn.Module):
    """与 ``VideoPipelineDirect`` 同签名，但追加历史 KV 而不是单帧马尔可夫。"""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    @torch.no_grad()
    def forward(
        self,
        data: torch.Tensor,
        num_frames: int = 10,
        output_type: Optional[str] = '',
        return_dict: bool = True,
        class_labels: Optional[torch.Tensor] = None,
        constants_norm: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[VideoPipelineOutput, Tuple]:
        del output_type, kwargs
        frames = [data.cpu().numpy()]
        previous_frame = data.to(next(self.unet.parameters()).device)
        if class_labels is not None:
            class_labels = class_labels.to(previous_frame.device)
        if constants_norm is not None:
            constants_norm = constants_norm.to(device=previous_frame.device, dtype=previous_frame.dtype)

        cache = None
        for _ in tqdm(range(num_frames)):
            sample, cache = self.unet.rollout_step(
                previous_frame,
                cache,
                class_labels=class_labels,
                constants_norm=constants_norm,
            )
            previous_frame = sample
            frames.append(sample.cpu().numpy())

        vid = np.array(frames)
        vid = np.swapaxes(vid, 0, 1)
        if not return_dict:
            return (vid,)
        return VideoPipelineOutput(videos=vid)
