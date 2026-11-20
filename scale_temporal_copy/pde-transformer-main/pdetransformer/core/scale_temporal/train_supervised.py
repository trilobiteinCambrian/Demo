"""全窗 MSE 监督训练；``predict`` 用 KV cache 滑窗 rollout，29-step 评估对齐 PDE-T。"""

from typing import Union

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import mse_loss
from tqdm import tqdm

from ..mixed_channels.train_supervised import SingleStepSupervised


class ScaleTemporalSupervised(SingleStepSupervised):
    """``training_step`` 对 ``batch['data']`` 全窗 MSE；rollout 走 ``rollout_step``。"""

    def __init__(
        self,
        model: Union[dict, nn.Module],
        ckpt_path=None,
        ignore_keys=None,
        image_key=0,
        monitor=None,
        detect_zero_grad=False,
        normalize_channels=False,
        optimizer='adamw',
    ):
        super().__init__(
            model=model,
            ckpt_path=ckpt_path,
            ignore_keys=ignore_keys,
            image_key=image_key,
            monitor=monitor,
            detect_zero_grad=detect_zero_grad,
            normalize_channels=normalize_channels,
            optimizer=optimizer,
        )

    def _window_and_cond(self, batch):
        data: torch.Tensor = batch['data']
        if data.ndim != 5:
            raise ValueError(f'expected batch["data"] (B, T, C, H, W), got {tuple(data.shape)}')
        labels = batch['physical_metadata']['PDE']
        if torch.is_tensor(labels) and labels.ndim > 1:
            labels = labels[:, 0]
        elif not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=data.device)
        max_constants = getattr(self.model, 'max_constants', 5)
        constants = batch.get('constants_norm')
        if constants is None:
            constants = torch.zeros(data.shape[0], max_constants, device=data.device, dtype=data.dtype)
        else:
            constants = torch.as_tensor(constants, device=data.device, dtype=data.dtype)
            if constants.ndim == 1:
                constants = constants.unsqueeze(0)
        return data, labels, constants

    def _maybe_normalize(self, pred: torch.Tensor, target: torch.Tensor):
        if not self.normalize_channels:
            return pred, target
        mean = target.mean(dim=(-2, -1), keepdim=True)
        std = target.std(dim=(-2, -1), keepdim=True) + 1e-4
        target = (target - mean) / std
        pred = (pred - pred.mean(dim=(-2, -1), keepdim=True)) / (
            pred.std(dim=(-2, -1), keepdim=True) + 1e-4
        )
        return pred, target

    def training_step(self, batch, batch_idx):
        data, labels, constants = self._window_and_cond(batch)
        pred = self.model.forward_window(data, class_labels=labels, constants_norm=constants)
        pred, target = self._maybe_normalize(pred, data)
        loss = mse_loss(pred, target)
        self.log(
            'loss', loss.item(), prog_bar=True, logger=True,
            on_step=True, on_epoch=True, sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        data, labels, constants = self._window_and_cond(batch)
        pred = self.model.forward_window(data, class_labels=labels, constants_norm=constants)
        pred, target = self._maybe_normalize(pred, data)
        loss = mse_loss(pred, target)
        self.log(
            'val/loss', loss.item(), prog_bar=True, logger=True,
            on_step=True, on_epoch=True, sync_dist=True,
        )
        return {'val/loss': loss}

    def predict(self, batch, device, num_frames=20, generator=None,
                output_type='numpy', num_inference_steps=100, return_dict=True,
                reference_boundary=False, batch_dim=True, trim: int = 0):
        del output_type, num_inference_steps, return_dict, generator
        boundary_slice = 0

        with torch.no_grad():
            input_0, input_1, labels = self.get_input(batch, batch_dim=batch_dim, trim=trim)
            input_0 = input_0.to(device)
            input_1 = input_1.to(device)[:, :num_frames - 1]
            labels = labels.to(device)

            constants = batch.get('constants_norm') if isinstance(batch, dict) else None
            if constants is None:
                max_constants = getattr(self.model, 'max_constants', 5)
                constants = torch.zeros(
                    input_0.shape[0], max_constants, device=device, dtype=input_0.dtype,
                )
            else:
                constants = torch.as_tensor(constants, device=device, dtype=input_0.dtype)
                if constants.ndim == 1:
                    constants = constants.unsqueeze(0)

            frames = [input_0.cpu()]
            previous_frame = input_0
            cache = None

            for i in tqdm(range(num_frames - 1)):
                x0, cache = self.model.rollout_step(
                    previous_frame,
                    cache,
                    class_labels=labels,
                    constants_norm=constants,
                )
                x0 = self.postprocess_output(x0, batch['physical_metadata'])

                if reference_boundary:
                    if len(x0.shape) == 4:
                        x0[:, :, 0:boundary_slice, :] = input_1[:, i, :, 0:boundary_slice, :]
                        x0[:, :, -boundary_slice:, :] = input_1[:, i, :, -boundary_slice:, :]
                        x0[:, :, :, 0:boundary_slice] = input_1[:, i, :, :, 0:boundary_slice]
                        x0[:, :, :, -boundary_slice:] = input_1[:, i, :, :, -boundary_slice:]

                previous_frame = x0
                frames.append(x0.cpu())

            vid = np.array([frame.numpy() for frame in frames])
            vid = np.swapaxes(vid, 0, 1)

            reference = np.array(torch.concat([frames[0].unsqueeze(1), input_1.cpu()], dim=1))

            if not batch_dim:
                vid = vid[0]
                reference = reference[0]

        return vid, reference
