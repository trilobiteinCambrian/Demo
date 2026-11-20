from pathlib import Path
from typing import List, Union

from torch.nn.functional import mse_loss

from ...utils import instantiate_from_config
import torch.nn as nn
import lightning
import torch
from tqdm import tqdm
import numpy as np

class SingleStepSupervised(lightning.LightningModule):
    def __init__(self,
                 model: Union[dict, nn.Module],
                 ckpt_path=None,
                 ignore_keys=None,
                 image_key=0,
                 monitor=None,
                 detect_zero_grad=False,
                 normalize_channels=False,
                 optimizer='adamw',
                 ):
        super(SingleStepSupervised, self).__init__()

        self.image_key = image_key
        self.optimizer = optimizer
        self.normalize_channels = normalize_channels

        if isinstance(model, dict):
            self.model: nn.Module = instantiate_from_config(model)
        else:
            self.model = model

        if monitor is not None:
            self.monitor = monitor
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

        self.downsample_factor = 1
        self.detect_zero_grad = detect_zero_grad

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                conditioning: torch.Tensor = None) -> torch.Tensor:

        return self.model(x, t)

    def get_pipeline_args(self):
        return {
            "unet": self.model,
        }

    def init_from_ckpt(self, path: str, ignore_keys:List[str]=None):
        if ignore_keys is None:
            ignore_keys = list()

        if Path(path).is_dir():
            path = Path(path).joinpath("last.ckpt")
        else:
            path = Path(path)

        if path.is_file():
            sd = torch.load(path, map_location="cpu")["state_dict"]
            keys = list(sd.keys())
            for k in keys:
                for ik in ignore_keys:
                    if k.startswith(ik):
                        print("Deleting key {} from state_dict.".format(k))
                        del sd[k]
            self.load_state_dict(sd, strict=False)
            print(f"Restored from {path}")

    def get_input(self, batch, batch_dim=True, trim:int=0):

        data: torch.Tensor = batch["data"]
        meta_data_loading: dict = batch["loading_metadata"]
        meta_data_physical: dict = batch["physical_metadata"]

        if batch_dim:
            x: torch.Tensor = data[:, 0+trim]
            y: torch.Tensor = data[:, 1+trim:]

            task_idx = meta_data_physical['PDE'][:, 0]

        else:
            x: torch.Tensor = data[0+trim]
            y: torch.Tensor = data[1+trim:]
            task_idx = meta_data_physical['PDE']

            x = torch.unsqueeze(x, 0)
            y = torch.unsqueeze(y, 0)

            if not torch.is_tensor(task_idx):
                task_idx = torch.tensor(task_idx)

        if self.downsample_factor > 1:
            # downsample with average pooling
            x = nn.functional.avg_pool2d(x, self.downsample_factor)

            num_batches = y.shape[0]
            y = y.reshape(-1, y.shape[-3], y.shape[-2], y.shape[-1])
            y = nn.functional.avg_pool2d(y, self.downsample_factor)
            y = y.reshape(num_batches, -1, y.shape[-3], y.shape[-2], y.shape[-1])

        return x, y, task_idx

    def test_step(self, batch, batch_idx):

        return 0, {}


    def training_step(self, batch, batch_idx):

        input, target, labels = self.get_input(batch)

        pred = self.model(input, class_labels=labels).sample

        # select last frame as target
        target = target[:, -1]

        if self.normalize_channels:
            # normalize channels (mean, std)
            target = ((target - target.mean(dim=(2, 3), keepdim=True))
                      / (target.std(dim=(2, 3), keepdim=True) + 1e-4))
            pred = ((pred - target.mean(dim=(2, 3), keepdim=True))
                    / (target.std(dim=(2, 3), keepdim=True)+ 1e-4))

        loss = mse_loss(pred, target)

        self.log("loss", loss.item(), prog_bar=True,
                 logger=True, on_step=True, on_epoch=True, sync_dist=True)

        return loss

    def validation_step(self, batch, batch_idx):

        input, target, labels = self.get_input(batch)

        pred = self.model(input, class_labels=labels).sample

        # select last frame as target
        target = target[:, -1]

        if self.normalize_channels:
            # normalize channels (mean, std)
            target = ((target - target.mean(dim=(2, 3), keepdim=True))
                      / (target.std(dim=(2, 3), keepdim=True) + 1e-4))
            pred = ((pred - pred.mean(dim=(2, 3), keepdim=True))
                    / (pred.std(dim=(2, 3), keepdim=True)+ 1e-4))

        loss = mse_loss(pred, target)

        self.log("val/loss", loss.item(), prog_bar=True,
                 logger=True, on_step=True, on_epoch=True, sync_dist=True)

        return {"val/loss": loss}

    def on_after_backward(self):
        if self.detect_zero_grad:
            for name, param in self.named_parameters():
                if param.grad is None:
                    print('Detected params without gradient: ', name)

    def configure_optimizers(self):

        if self.optimizer == 'adamw':

            opt = torch.optim.AdamW(self.parameters(), lr=self.learning_rate,
                                    weight_decay=1e-15)

        elif self.optimizer == 'adabelief':

            from adabelief_pytorch import AdaBelief # noqa
            opt = AdaBelief(self.parameters(), lr=self.learning_rate)

        else:

            raise ValueError(f"Optimizer {self.optimizer} not supported;")

        return [opt]

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def predict_step(self, previous_frame,
                     num_inference_steps=100,
                     generator=None, **kwargs):

        pred = self.model(previous_frame, **kwargs).sample

        return pred

    def postprocess_output(self, x0, physical_metadata):

        fields = physical_metadata['Fields'].to(x0.device)
        fields = fields > 0 # if field id > 0, then it corresponds to a physical field, padded otherwise
        # set padded values to zero

        if len(fields.shape) == 1:
            fields = fields.unsqueeze(0)

        x0 = torch.einsum('bc..., bc -> bc...', x0, fields)

        return x0

    def predict_raw(self, input_0,
                    input_1,
                    labels,
                    device,
                    num_frames=20,
                    generator=None,):

        num_inference_steps = 100

        with torch.no_grad():

            input_0 = input_0.to(device)
            input_1 = input_1.to(device)[:, :num_frames - 1]
            labels = labels.to(device)

            if generator is None:
                generator = (torch.Generator(device=input_0.device)
                             .manual_seed(2024))

            frames = [input_0.cpu()]
            previous_frame = input_0

            for i in tqdm(range(num_frames - 1)):

                x0 = self.predict_step(previous_frame, generator=generator, class_labels=labels,
                                       num_inference_steps=num_inference_steps)

                previous_frame = x0
                frames.append(x0.cpu())

            vid = np.array([frame.numpy() for frame in frames])
            vid = np.swapaxes(vid, 0, 1)

            reference = np.array(torch.concat([frames[0].unsqueeze(1),
                                               input_1.cpu()], dim=1))

        return vid, reference

    def predict(self, batch, device, num_frames=20, generator=None,
                output_type='numpy', num_inference_steps=100, return_dict=True,
                reference_boundary=False, batch_dim=True, trim:int=0):

        boundary_slice = 0

        with torch.no_grad():

            input_0, input_1, labels = self.get_input(batch, batch_dim=batch_dim, trim=trim)

            input_0 = input_0.to(device)
            input_1 = input_1.to(device)[:, :num_frames-1]
            labels = labels.to(device)

            if generator is None:
                generator = (torch.Generator(device=input_0.device)
                             .manual_seed(2024))

            frames = [input_0.cpu()]
            previous_frame = input_0

            for i in tqdm(range(num_frames-1)):

                x0 = self.predict_step(previous_frame, generator=generator, class_labels=labels,
                                       num_inference_steps=num_inference_steps)
                x0 = self.postprocess_output(x0, batch['physical_metadata'])

                # fill boundaries with reference
                if reference_boundary:

                    if len(x0.shape) == 4: # 2D
                        x0[:, :, 0:boundary_slice, :] = input_1[:, i, :, 0:boundary_slice, :]
                        x0[:, :, -boundary_slice:, :] = input_1[:, i, :, -boundary_slice:, :]
                        x0[:, :, :, 0:boundary_slice] = input_1[:, i, :, :, 0:boundary_slice]
                        x0[:, :, :, -boundary_slice:] = input_1[:, i, :, :, -boundary_slice:]

                    if len(x0.shape) == 5: # 3D
                        x0[:, :, 0:boundary_slice, :, :] = input_1[:, i, :, 0:boundary_slice, :, :]
                        x0[:, :, -boundary_slice:, :, :] = input_1[:, i, :, -boundary_slice:, :, :]
                        x0[:, :, :, 0:boundary_slice, :] = input_1[:, i, :, :, 0:boundary_slice, :]
                        x0[:, :, :, -boundary_slice:, :] = input_1[:, i, :, :, -boundary_slice:, :]
                        x0[:, :, :, :, 0:boundary_slice] = input_1[:, i, :, :, :, 0:boundary_slice]
                        x0[:, :, :, :, -boundary_slice:] = input_1[:, i, :, :, :, -boundary_slice:]

                previous_frame = x0
                frames.append(x0.cpu())

            vid = np.array([frame.numpy() for frame in frames])
            vid = np.swapaxes(vid, 0, 1)

            reference = np.array(torch.concat([frames[0].unsqueeze(1),
                                               input_1.cpu()], dim=1))

            if not batch_dim:
                vid = vid[0]
                reference = reference[0]

        return vid, reference


class CausalWindowSupervised(SingleStepSupervised):
    """Shifted-window MSE: input data[:, :-1] predicts data[:, 1:], mean over T frames.

    Rollout feeds the most recent ``context_frames`` and takes the last time index.
    """

    def __init__(self,
                 model: Union[dict, nn.Module],
                 ckpt_path=None,
                 ignore_keys=None,
                 image_key=0,
                 monitor=None,
                 detect_zero_grad=False,
                 normalize_channels=False,
                 optimizer='adamw',
                 context_frames: int = 5,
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
        if context_frames < 1:
            raise ValueError(f"context_frames must be >= 1, got {context_frames}")
        self.context_frames = int(context_frames)

    def _shifted_window(self, batch):
        data: torch.Tensor = batch["data"]
        if data.ndim != 5:
            raise ValueError(f'expected batch["data"] (B, T, C, H, W), got {tuple(data.shape)}')
        if data.shape[1] < 2:
            raise ValueError(f"need at least 2 frames to form a shifted window, got T={data.shape[1]}")

        labels = batch["physical_metadata"]["PDE"]
        if torch.is_tensor(labels) and labels.ndim > 1:
            labels = labels[:, 0]
        elif not torch.is_tensor(labels):
            labels = torch.as_tensor(labels, device=data.device)

        x = data[:, :-1]
        target = data[:, 1:]
        return x, target, labels

    def _maybe_normalize_window(self, pred: torch.Tensor, target: torch.Tensor):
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
        x, target, labels = self._shifted_window(batch)
        pred = self.model(x, class_labels=labels).sample
        pred, target = self._maybe_normalize_window(pred, target)
        loss = mse_loss(pred, target)
        self.log(
            "loss", loss.item(), prog_bar=True, logger=True,
            on_step=True, on_epoch=True, sync_dist=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x, target, labels = self._shifted_window(batch)
        pred = self.model(x, class_labels=labels).sample
        pred, target = self._maybe_normalize_window(pred, target)
        loss = mse_loss(pred, target)
        self.log(
            "val/loss", loss.item(), prog_bar=True, logger=True,
            on_step=True, on_epoch=True, sync_dist=True,
        )
        return {"val/loss": loss}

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

            frames = [input_0.cpu()]
            # Keep a time axis so the causal backbone does not squeeze T away.
            history = input_0.unsqueeze(1)

            for i in tqdm(range(num_frames - 1)):
                pred = self.model(history, class_labels=labels).sample
                x0 = self.postprocess_output(pred[:, -1], batch['physical_metadata'])

                if reference_boundary:
                    if len(x0.shape) == 4:
                        x0[:, :, 0:boundary_slice, :] = input_1[:, i, :, 0:boundary_slice, :]
                        x0[:, :, -boundary_slice:, :] = input_1[:, i, :, -boundary_slice:, :]
                        x0[:, :, :, 0:boundary_slice] = input_1[:, i, :, :, 0:boundary_slice]
                        x0[:, :, :, -boundary_slice:] = input_1[:, i, :, :, -boundary_slice:]

                    if len(x0.shape) == 5:
                        x0[:, :, 0:boundary_slice, :, :] = input_1[:, i, :, 0:boundary_slice, :, :]
                        x0[:, :, -boundary_slice:, :, :] = input_1[:, i, :, -boundary_slice:, :, :]
                        x0[:, :, :, 0:boundary_slice, :] = input_1[:, i, :, :, 0:boundary_slice, :]
                        x0[:, :, :, -boundary_slice:, :] = input_1[:, i, :, :, -boundary_slice:, :]
                        x0[:, :, :, :, 0:boundary_slice] = input_1[:, i, :, :, :, 0:boundary_slice]
                        x0[:, :, :, :, -boundary_slice:] = input_1[:, i, :, :, :, -boundary_slice:]

                history = torch.cat([history, x0.unsqueeze(1)], dim=1)[:, -self.context_frames:]
                frames.append(x0.cpu())

            vid = np.array([frame.numpy() for frame in frames])
            vid = np.swapaxes(vid, 0, 1)

            reference = np.array(torch.concat([frames[0].unsqueeze(1),
                                               input_1.cpu()], dim=1))

            if not batch_dim:
                vid = vid[0]
                reference = reference[0]

        return vid, reference

