import os
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from load_and_preprocess_data import (
    load_and_preprocess_data,
    build_full_graph_from_data,
    inverse_normalize_max_min,
    sum_prod_by_well,
    apply_prediction,
)
from model import SubsurfaceGNN
from sgnn_dataset import SGNNDataset
from torch_geometric.loader import DataLoader


# -----------------------------------------------------
# 1. 参数设置
# -----------------------------------------------------
Nt = 20
time_start = 20
warmup = True
use_residual = False
use_norm = True
predict_delta = True          # True: 头输出相对变化量；False: 头输出下一时刻的值
warmup_epochs = 20
total_epochs = 3000
resume_epoch = 2000          # 0 表示从头训
resume_lr = 1e-4
num_train_time_step = 20
seed = 42
gpu_id = 0

checkpoint_dir = "/home/wcc/repos/9W6_surrogate/total_TF_t+1"


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup(rank, world_size, local_rank):
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model):
    return model.module if isinstance(model, DDP) else model


def log(*args, **kwargs):
    print(*args, flush=True, **kwargs)


def aligned_epoch_steps(local_len, device, world_size):
    """各 rank 本 epoch 的 backward 次数对齐到 max(len)。"""
    if world_size <= 1:
        return local_len
    n = torch.tensor([local_len], device=device, dtype=torch.long)
    dist.all_reduce(n, op=dist.ReduceOp.MAX)
    return int(n.item())


def iter_aligned_batches(loader, local_len, steps_per_epoch):
    """少的 rank 循环复用本卡 DataLoader，补到 steps_per_epoch。"""
    it = iter(loader)
    for step in range(steps_per_epoch):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        yield batch, step >= local_len


def main(rank, world_size, local_rank):
    setup(rank, world_size, local_rank)
    set_seed(seed)
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main and not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if world_size > 1:
        dist.barrier()

    # -----------------------------------------------------
    # 2. 读取数据
    # -----------------------------------------------------
    grid_info, node_info, node_norm_info, edge_info, edge_norm_info, normalize_info = \
        load_and_preprocess_data(
            num_time_step=Nt,
            time_start=time_start,
            num_train_time_step=num_train_time_step,
            device=device,
            predict_delta=predict_delta,
        )

    used_node_info = node_norm_info if use_norm else node_info
    used_edge_info = edge_norm_info if use_norm else edge_info

    num_case = grid_info["num_case"]
    case_ids = [c for c in range(num_case) if c % world_size == rank]
    dataset = SGNNDataset(
        grid_info=grid_info,
        node_info=used_node_info,
        edge_info=used_edge_info,
        case_ids=case_ids,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"rank {rank} 没有分到任何 case")

    # 已按 case 分片，不能再用 world_size 做窗口级 DistributedSampler
    sampler = DistributedSampler(
        dataset, num_replicas=1, rank=0, shuffle=True, seed=seed + rank
    )
    train_loader = DataLoader(dataset, batch_size=1, sampler=sampler)
    local_len = len(train_loader)
    steps_per_epoch = aligned_epoch_steps(local_len, device, world_size)

    if is_main:
        sample = dataset[0]
        n_total = num_case * dataset.num_train_time_step
        log(f"训练集样本数量: {n_total}")
        log(
            f"dataset[0] x={tuple(sample.x.shape)} "
            f"y_prod={tuple(sample.y_prod.shape)} "
            f"y_state={tuple(sample.y_state.shape)} "
            f"edge_index={tuple(sample.edge_index.shape)} "
            f"edge_attr={tuple(sample.edge_attr.shape)}"
        )
        log(
            f"DDP world_size={world_size}，device={device}，按 case_idx % world_size 分片；"
            f"rank0 cases={case_ids} 单步样本={local_len}，epoch 对齐步数={steps_per_epoch}"
        )

    node_attr, edge_attr, _, y_prod, y_state, _q_base = build_full_graph_from_data(
        node_info=used_node_info,
        edge_info=used_edge_info,
        case_idx=case_ids[0],
        time_step=0,
    )

    y_prod_max = normalize_info['y_prod_max'].to(device)
    y_prod_min = normalize_info['y_prod_min'].to(device)
    y_state_max = normalize_info['y_state_max'].to(device)
    y_state_min = normalize_info['y_state_min'].to(device)
    num_well = grid_info["num_well"]
    well_xy = grid_info["well_xy"]
    if is_main:
        log(f"油井数={num_well}，油井层节点={int(grid_info['prod_well_mask'].sum())}")
        log(
            f"teacher_forcing=True predict_delta={predict_delta} "
            f"产量损失=井总产水/产油 MSE"
        )
        for i, (wx, wy) in enumerate(well_xy.tolist()):
            log(f"  well {i}: X={wx:.0f} Y={wy:.0f}")

    # -----------------------------------------------------
    # 3. 初始化模型和优化器
    # -----------------------------------------------------
    model = SubsurfaceGNN(
        node_input_dim=node_attr.shape[1],
        edge_input_dim=edge_attr.shape[1],
        encoder_hidden_dim=[128, 128],
        node_latent_dim=node_attr.shape[1],
        edge_latent_dim=128,
        edge_hidden_dim=[128],
        node_hidden_dim=[128],
        processor_layers=3,
        decoder_hidden_dim=[128, 128],
        prod_output_dim=y_prod.shape[1],
        state_output_dim=y_state.shape[1],
        num_groups=1,
        dropout_rate_encoder=0.1,
        dropout_rate_processor=0.0,
        dropout_rate_decoder=0.1,
        activation_fn=nn.ELU,
        aggr='add',
        use_residual=use_residual
    ).to(device)
    if predict_delta:
        for dec in (model.decoder_prod, model.decoder_state):
            last = dec.model[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)

    start_epoch = 0
    if resume_epoch > 0:
        resume_path = os.path.join(
            checkpoint_dir, f"now_sgnn_checkpoint_epoch{resume_epoch}.pth"
        )
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"resume checkpoint 不存在: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"])
        for group in optimizer.param_groups:
            group["lr"] = resume_lr
            group["initial_lr"] = resume_lr
        if is_main:
            log(
                f"Resumed from {resume_path}, epoch={start_epoch}, "
                f"new lr={resume_lr:g} (不加载旧 scheduler)"
            )

    if start_epoch > 0:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - start_epoch
        )
    elif warmup:
        scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[scheduler_warmup, scheduler_cosine],
            milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs
        )

    criterion = nn.MSELoss()

    # -----------------------------------------------------
    # 4. 训练
    # -----------------------------------------------------
    for epoch in range(start_epoch, total_epochs):
        model.train()
        sampler.set_epoch(epoch)

        epoch_sse = torch.zeros(4, device=device)
        epoch_sst = torch.zeros(4, device=device)
        epoch_well_abs = torch.zeros(2, device=device)
        epoch_well_sse = torch.zeros(num_well, 2, device=device)
        epoch_well_sum = torch.zeros(num_well, 2, device=device)
        epoch_well_sq = torch.zeros(num_well, 2, device=device)
        epoch_total_loss = 0.0
        epoch_prod_loss = 0.0
        epoch_state_loss = 0.0
        metric_steps = 0
        num_real_batches = 0

        for batch, is_pad in iter_aligned_batches(train_loader, local_len, steps_per_epoch):
            batch = batch.to(device)
            well_mask = batch.prod_well_mask.bool()
            optimizer.zero_grad()
            raw_prod, raw_state = model(
                batch.x, batch.edge_attr, batch.edge_index,
                prod_well_mask=well_mask,
            )
            pred_prod, pred_state = apply_prediction(
                batch.x, raw_prod, raw_state, predict_delta, batch.q_base
            )
            pred_tot = sum_prod_by_well(pred_prod, batch.well_id, num_well)
            truth_tot = sum_prod_by_well(batch.y_prod, batch.well_id, num_well)
            prod_loss = criterion(pred_tot[:, 0], truth_tot[:, 0]) + 10*criterion(pred_tot[:, 1], truth_tot[:, 1])
            state_loss = criterion(pred_state, batch.y_state)
            total_loss = prod_loss + state_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if is_pad:
                continue
            epoch_total_loss += total_loss.item()
            epoch_prod_loss += prod_loss.item()
            epoch_state_loss += state_loss.item()
            num_real_batches += 1

            with torch.no_grad():
                if use_norm:
                    pred_prod_real = inverse_normalize_max_min(
                        pred_prod, y_prod_max, y_prod_min
                    )
                    truth_prod_real = inverse_normalize_max_min(
                        batch.y_prod, y_prod_max, y_prod_min
                    )
                    pred_state_real = inverse_normalize_max_min(
                        pred_state, y_state_max, y_state_min
                    )
                    truth_state_real = inverse_normalize_max_min(
                        batch.y_state, y_state_max, y_state_min
                    )
                else:
                    pred_prod_real = pred_prod
                    truth_prod_real = batch.y_prod
                    pred_state_real = pred_state
                    truth_state_real = batch.y_state

                pred_well = sum_prod_by_well(pred_prod_real, batch.well_id, num_well)
                truth_well = sum_prod_by_well(truth_prod_real, batch.well_id, num_well)
                sse_prod = torch.sum((pred_well - truth_well) ** 2, dim=0)
                sst_prod = torch.sum(
                    (truth_well - truth_well.mean(0, keepdim=True)) ** 2, dim=0
                )
                sse_state = torch.sum((pred_state_real - truth_state_real) ** 2, dim=0)
                sst_state = torch.sum(
                    (truth_state_real - truth_state_real.mean(0, keepdim=True)) ** 2, dim=0
                )
                epoch_sse[:2] += sse_prod
                epoch_sst[:2] += sst_prod
                epoch_sse[2:] += sse_state
                epoch_sst[2:] += sst_state
                epoch_well_abs += torch.mean(torch.abs(pred_well - truth_well), dim=0)
                epoch_well_sse += (pred_well - truth_well) ** 2
                epoch_well_sum += truth_well
                epoch_well_sq += truth_well ** 2
                metric_steps += 1

        stats = torch.tensor(
            [epoch_total_loss, epoch_prod_loss, epoch_state_loss,
             float(num_real_batches), float(metric_steps)],
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(epoch_sse, op=dist.ReduceOp.SUM)
            dist.all_reduce(epoch_sst, op=dist.ReduceOp.SUM)
            dist.all_reduce(epoch_well_abs, op=dist.ReduceOp.SUM)
            dist.all_reduce(epoch_well_sse, op=dist.ReduceOp.SUM)
            dist.all_reduce(epoch_well_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(epoch_well_sq, op=dist.ReduceOp.SUM)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        (
            epoch_total_loss, epoch_prod_loss, epoch_state_loss,
            num_batches, metric_steps,
        ) = stats.tolist()
        num_batches = max(num_batches, 1e-12)
        metric_steps = max(metric_steps, 1e-12)

        epoch_r2 = 1.0 - epoch_sse / (epoch_sst + 1e-12)
        well_sst = epoch_well_sq - (epoch_well_sum ** 2) / metric_steps
        well_r2 = 1.0 - epoch_well_sse / (well_sst + 1e-12)
        if is_main:
            lr_now = optimizer.param_groups[0]["lr"]
            log(
                f"[Epoch {epoch+1:04d}] "
                f"LR={lr_now:.6e} | "
                f"Loss={epoch_total_loss/num_batches:.6f} | "
                f"Prod={epoch_prod_loss/num_batches:.6f} | "
                f"State={epoch_state_loss/num_batches:.6f} | "
                f"R²-Qw={epoch_r2[0]:.4f} R²-Qo={epoch_r2[1]:.4f} "
                f"R²-P={epoch_r2[2]:.4f} R²-Sw={epoch_r2[3]:.4f} | "
                f"WellΔQw={epoch_well_abs[0]/metric_steps:.4f} "
                f"WellΔQo={epoch_well_abs[1]/metric_steps:.4f}"
            )
            log("WellR² (单步真值输入，跨本 epoch 时间步):")
            for i, (wx, wy) in enumerate(well_xy.tolist()):
                log(
                    f"  well {i} (X={wx:.0f},Y={wy:.0f}): "
                    f"R²-Qo={well_r2[i, 1].item():.4f} R²-Qw={well_r2[i, 0].item():.4f}"
                )

        scheduler.step()

        if is_main and ((epoch + 1) % 100 == 0 or (epoch + 1) == total_epochs):
            torch.save(
                {
                    'model_state_dict': unwrap_model(model).state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'normalize_info': normalize_info,
                    'predict_delta': predict_delta,
                    'epoch': epoch + 1,
                },
                os.path.join(checkpoint_dir, f'sgnn_checkpoint_epoch{epoch+1}.pth')
            )


if __name__ == "__main__":
    # 单卡: python train_full+PDE.py
    # 双卡: torchrun --nproc_per_node=2 train_full+PDE.py
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", gpu_id))
    try:
        main(rank, world_size, local_rank)
    finally:
        cleanup()
