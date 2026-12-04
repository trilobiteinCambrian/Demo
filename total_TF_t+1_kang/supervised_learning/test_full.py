import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from load_and_preprocess_data_test import (
    load_and_preprocess_data,
    build_full_graph_from_data,
    inverse_normalize_max_min,
    normalize_max_min,
    sum_prod_by_well,
    apply_prediction,
)
# from load_and_preprocess_data import (
#     load_and_preprocess_data,
#     build_full_graph_from_data,
#     inverse_normalize_max_min,
#     normalize_max_min,
#     sum_prod_by_well,
#     apply_prediction,
# )
from model import SubsurfaceGNN

Nt = 20
time_start = 20
warmup = True
use_residual = False
use_norm = True
predict_delta = False          # True: 头输出相对变化量；False: 头输出下一时刻的值
num_train_time_step = 20
seed = 42
epoch = 2000

checkpoint_dir =  "/home/wcc/repos/9W6_surrogate/total_TF_t+1/supervised_learning"
checkpoint_path = os.path.join(checkpoint_dir, f"now_sgnn_checkpoint_epoch{epoch}.pth")
save_dir = os.path.join(checkpoint_dir, "test_full_dataset_test")
static_csv = "/home/wcc/repos/9W6_surrogate/static_valid_data.csv"
plot_z = 10

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def series_r2(pred, truth):
    """一条时间序列的 R²。"""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    sse = np.sum((pred - truth) ** 2)
    sst = np.sum((truth - truth.mean()) ** 2)
    return float(1.0 - sse / (sst + 1e-12))


def well_series_r2(pred_tot, truth_tot):
    """pred/truth: [T, 2] -> (r2_qw, r2_qo)。"""
    return series_r2(pred_tot[:, 0], truth_tot[:, 0]), series_r2(pred_tot[:, 1], truth_tot[:, 1])


def r2_from_sse_sst(sse, sst):
    sse = np.asarray(sse, dtype=np.float64)
    sst = np.asarray(sst, dtype=np.float64)
    return 1.0 - sse / (sst + 1e-12)


def format_train_metrics(prefix, r2, well_mae):
    """对齐 train_full+PDE.py epoch 日志中的 R² / WellΔ 字段。"""
    r2 = np.asarray(r2, dtype=np.float64)
    well_mae = np.asarray(well_mae, dtype=np.float64)
    return (
        f"{prefix} | "
        f"R²-Qw={r2[0]:.4f} R²-Qo={r2[1]:.4f} "
        f"R²-P={r2[2]:.4f} R²-Sw={r2[3]:.4f} | "
        f"WellΔQw={well_mae[0]:.4f} WellΔQo={well_mae[1]:.4f}"
    )


def step_sse_sst(pred_well, truth_well, pred_state, y_state):
    """与训练相同：产油/产水是分井 20 层求和，P/Sw 在全体节点上。返回 sse/sst [4]。"""
    sse_prod = torch.sum((pred_well - truth_well) ** 2, dim=0)
    sst_prod = torch.sum((truth_well - truth_well.mean(0, keepdim=True)) ** 2, dim=0)
    sse_state = torch.sum((pred_state - y_state) ** 2, dim=0)
    sst_state = torch.sum((y_state - y_state.mean(0, keepdim=True)) ** 2, dim=0)
    sse = torch.cat([sse_prod, sse_state], dim=0)
    sst = torch.cat([sst_prod, sst_state], dim=0)
    return sse, sst


def print_case_well_r2(title, well_pred, well_truth, well_xy):
    """well_pred/truth: [T, n_well, 2]。"""
    print(title)
    for i, (wx, wy) in enumerate(np.asarray(well_xy)):
        r2_qw, r2_qo = well_series_r2(well_pred[:, i], well_truth[:, i])
        print(
            f"  well {i} (X={wx:.0f},Y={wy:.0f}): "
            f"R²-Qo={r2_qo:.4f} R²-Qw={r2_qw:.4f}"
        )


def print_case_step_metrics(case_idx, r2_steps, well_mae_steps):
    """每个时间步一行，对齐训练日志指标。"""
    n_step = r2_steps.shape[0]
    for t in range(n_step):
        print(
            format_train_metrics(
                f"case {case_idx:02d} t={t:03d}",
                r2_steps[t],
                well_mae_steps[t],
            )
        )


def print_train_aligned_pooled(sse, sst, well_abs, n_case, title_t, title_all):
    """sse/sst 跨 case 加总后再算 R²；WellΔ 对 case 数（及步数）取平均。"""
    n_step = sse.shape[0]
    print(f"\n=== {title_t} ===")
    for t in range(n_step):
        r2 = r2_from_sse_sst(sse[t], sst[t])
        well_mae = well_abs[t] / max(n_case, 1)
        print(format_train_metrics(f"t={t:03d}", r2, well_mae))

    r2_all = r2_from_sse_sst(sse.sum(axis=0), sst.sum(axis=0))
    n_metric = max(n_case * n_step, 1)
    well_mae_all = well_abs.sum(axis=0) / n_metric
    print(f"\n=== {title_all} ===")
    print(format_train_metrics("all cases/steps", r2_all, well_mae_all))


def print_aggregate_summary(well_pred, well_truth, well_xy, step_metrics=None):
    """跨 case 汇总 WellΔ、单井 R²，以及对齐训练日志的逐步/全局指标。"""
    diff = well_pred - well_truth
    print("\n=== 全局汇总 (所有 case / 步 / 井) ===")
    print(
        f"WellΔQw MAE={np.mean(np.abs(diff[..., 0])):.4f}  "
        f"WellΔQo MAE={np.mean(np.abs(diff[..., 1])):.4f}"
    )

    print("\n=== 每 case 平均 WellΔ ===")
    for case_idx in range(well_pred.shape[0]):
        case_diff = diff[case_idx]
        print(
            f"  case {case_idx:02d}: "
            f"WellΔQw={np.mean(np.abs(case_diff[..., 0])):.4f}  "
            f"WellΔQo={np.mean(np.abs(case_diff[..., 1])):.4f}"
        )

    print("\n=== 每井 R² 均值 (跨 case) ===")
    well_xy = np.asarray(well_xy)
    for i, (wx, wy) in enumerate(well_xy):
        r2_qw_list, r2_qo_list = [], []
        for case_idx in range(well_pred.shape[0]):
            r2_qw, r2_qo = well_series_r2(
                well_pred[case_idx, :, i], well_truth[case_idx, :, i]
            )
            r2_qw_list.append(r2_qw)
            r2_qo_list.append(r2_qo)
        print(
            f"  well {i} (X={wx:.0f},Y={wy:.0f}): "
            f"R²-Qo={np.mean(r2_qo_list):.4f}  R²-Qw={np.mean(r2_qw_list):.4f}"
        )

    if step_metrics is None:
        return
    sse = np.asarray(step_metrics["sse"], dtype=np.float64)
    sst = np.asarray(step_metrics["sst"], dtype=np.float64)
    well_mae = np.asarray(step_metrics["well_mae"], dtype=np.float64)
    print_train_aligned_pooled(
        sse.sum(axis=0),
        sst.sum(axis=0),
        well_mae.sum(axis=0),
        sse.shape[0],
        "每时间步 (跨 case，对齐训练日志)",
        "全局 (所有 case/步，对齐训练日志)",
    )


def plot_one_well_curve(pred_tot, truth_tot, out_path, case_idx, well_idx, wx, wy):
    """一张图两行：Qo、Qw；真值蓝实线，预测橙虚线；右上角标 R²。"""
    t = np.arange(pred_tot.shape[0])
    r2_qw, r2_qo = well_series_r2(pred_tot, truth_tot)
    series = (
        (truth_tot[:, 1], pred_tot[:, 1], "Qo", r2_qo),
        (truth_tot[:, 0], pred_tot[:, 0], "Qw", r2_qw),
    )

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True, constrained_layout=True)
    for ax, (y_true, y_pred, name, r2) in zip(axes, series):
        ax.plot(t, y_true, color="tab:blue", linestyle="-", label="Truth")
        ax.plot(t, y_pred, color="tab:orange", linestyle="--", label="Pred")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
        ax.text(
            0.98,
            0.95,
            f"$R^2$={r2:.4f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    axes[-1].set_xlabel("t")
    fig.suptitle(f"case={case_idx}  well={well_idx}  (X={wx:.0f}, Y={wy:.0f})")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_well_curves(well_pred, well_truth, well_xy, out_dir):
    n_case = well_pred.shape[0]
    os.makedirs(out_dir, exist_ok=True)
    for case_idx in range(n_case):
        for well_idx, (wx, wy) in enumerate(np.asarray(well_xy)):
            out_path = os.path.join(
                out_dir,
                f"case{case_idx}_well{well_idx}_X{wx:.0f}_Y{wy:.0f}.png",
            )
            plot_one_well_curve(
                well_pred[case_idx, :, well_idx],
                well_truth[case_idx, :, well_idx],
                out_path,
                case_idx,
                well_idx,
                wx,
                wy,
            )
            print(f"saved {out_path}")


def layer_gather_index(well_id, well_mask, num_well):
    """油井层节点在 well_mask 内的下标，[num_well, n_layer]。同井内按出现顺序即 Z=1..n。"""
    ids = well_id[well_mask].detach().cpu().numpy()
    counts = np.bincount(ids, minlength=num_well)
    n_layer = int(counts[0]) if counts.size else 0
    if counts.size != num_well or n_layer == 0 or not np.all(counts == n_layer):
        raise RuntimeError(f"每口井层数应一致，实际 {counts.tolist()}")
    index = np.empty((num_well, n_layer), dtype=np.int64)
    for well_idx in range(num_well):
        index[well_idx] = np.flatnonzero(ids == well_idx)
    return index


def plot_one_well_layer_curves(pred, truth, out_path, case_idx, well_idx, wx, wy):
    """pred/truth: [T, n_layer, 2]。20 行层 × 2 列 Qw/Qo；真值蓝实线，预测橙虚线。"""
    n_step, n_layer, _ = pred.shape
    t = np.arange(n_step)
    fig, axes = plt.subplots(
        n_layer, 2, figsize=(8, 0.72 * n_layer), sharex=True, constrained_layout=True
    )
    axes[0, 0].set_title("Qw")
    axes[0, 1].set_title("Qo")
    for z in range(n_layer):
        for col, ch in enumerate((0, 1)):
            ax = axes[z, col]
            y_true = truth[:, z, ch]
            y_pred = pred[:, z, ch]
            r2 = series_r2(y_pred, y_true)
            ax.plot(t, y_true, color="tab:blue", linestyle="-", label="Truth")
            ax.plot(t, y_pred, color="tab:orange", linestyle="--", label="Pred")
            ax.set_ylabel(f"Z={z + 1}", fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
            ax.text(
                0.98,
                0.95,
                f"$R^2$={r2:.4f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
            )
            if z == 0:
                ax.legend(loc="upper left", fontsize=7)
    for col, ch in enumerate((0, 1)):
        lo = float(min(truth[:, :, ch].min(), pred[:, :, ch].min()))
        hi = float(max(truth[:, :, ch].max(), pred[:, :, ch].max()))
        if hi <= lo:
            hi = lo + 1e-6
        pad = 0.05 * (hi - lo)
        for z in range(n_layer):
            axes[z, col].set_ylim(lo - pad, hi + pad)
    axes[-1, 0].set_xlabel("t")
    axes[-1, 1].set_xlabel("t")
    fig.suptitle(
        f"case={case_idx}  well={well_idx}  layers  (X={wx:.0f}, Y={wy:.0f})"
    )
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_one_well_layer_heatmap(pred, truth, out_path, case_idx, well_idx, wx, wy):
    """pred/truth: [T, n_layer, 2]。行 Qw/Qo，列真值、预测、绝对误差。"""
    n_step, n_layer, _ = pred.shape
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    channels = ((0, "Qw"), (1, "Qo"))
    for row, (ch, name) in enumerate(channels):
        y_true = truth[:, :, ch].T
        y_pred = pred[:, :, ch].T
        err = np.abs(y_pred - y_true)
        r2 = series_r2(pred[:, :, ch].reshape(-1), truth[:, :, ch].reshape(-1))
        shared_lo = float(min(y_true.min(), y_pred.min()))
        shared_hi = float(max(y_true.max(), y_pred.max()))
        if shared_hi <= shared_lo:
            shared_hi = shared_lo + 1e-6
        err_hi = float(err.max())
        if err_hi <= 0:
            err_hi = 1e-6
        panels = (
            (y_true, "Truth", shared_lo, shared_hi, "viridis"),
            (y_pred, "Pred", shared_lo, shared_hi, "viridis"),
            (err, "|Pred-Truth|", 0.0, err_hi, "magma"),
        )
        for col, (data, title, lo, hi, cmap) in enumerate(panels):
            ax = axes[row, col]
            image = ax.imshow(
                data,
                aspect="auto",
                origin="upper",
                interpolation="nearest",
                vmin=lo,
                vmax=hi,
                cmap=cmap,
            )
            ax.set_title(f"{name} {title}" + (f"  $R^2$={r2:.4f}" if col == 0 else ""))
            ax.set_xlabel("t")
            ax.set_ylabel("Z")
            ax.set_yticks(np.arange(n_layer))
            ax.set_yticklabels([str(z) for z in range(1, n_layer + 1)], fontsize=7)
            ax.set_xticks(np.arange(0, n_step, max(n_step // 5, 1)))
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        f"case={case_idx}  well={well_idx}  layers  (X={wx:.0f}, Y={wy:.0f})"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_node_xyz(static_path):
    """静态表行序与 npy 节点序一致，返回 X/Y/Z。"""
    static_df = pd.read_csv(static_path, usecols=["X", "Y", "Z"])
    return (
        static_df["X"].to_numpy(dtype=np.int64),
        static_df["Y"].to_numpy(dtype=np.int64),
        static_df["Z"].to_numpy(dtype=np.int64),
    )


def scatter_xy_layer(values, node_x, node_y, node_z, z_layer):
    """把某一 Z 层的节点值铺到 X-Y 平面，无效网格为 nan。"""
    chosen = node_z == int(z_layer)
    if not np.any(chosen):
        raise ValueError(f"没有 Z={z_layer} 的节点")
    field = np.full((int(node_y.max()), int(node_x.max())), np.nan, dtype=np.float32)
    field[node_y[chosen] - 1, node_x[chosen] - 1] = np.asarray(values, dtype=np.float32)[chosen]
    return field


def plot_layer_pressure_saturation(
    pred_state,
    truth_state,
    node_x,
    node_y,
    node_z,
    out_path,
    z_layer,
    case_idx,
    time_step,
):
    """2 行 3 列：压力、水饱和度 × 真实值、预测值、误差。"""
    pred = pred_state.detach().cpu().numpy()
    truth = truth_state.detach().cpu().numpy()
    rows = (("Pressure", 0, "viridis"), ("Water saturation", 1, "viridis"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for row, (name, channel, cmap) in enumerate(rows):
        truth_field = scatter_xy_layer(truth[:, channel], node_x, node_y, node_z, z_layer)
        pred_field = scatter_xy_layer(pred[:, channel], node_x, node_y, node_z, z_layer)
        error_field = pred_field - truth_field
        shared = np.nanmin([np.nanmin(truth_field), np.nanmin(pred_field)]), np.nanmax(
            [np.nanmax(truth_field), np.nanmax(pred_field)]
        )
        error_limit = float(np.nanmax(np.abs(error_field)))
        if error_limit == 0.0:
            error_limit = 1.0
        panels = (
            (truth_field, "Truth", cmap, shared[0], shared[1]),
            (pred_field, "Prediction", cmap, shared[0], shared[1]),
            (error_field, "Error", "coolwarm", -error_limit, error_limit),
        )
        for col, (field, title, panel_cmap, vmin, vmax) in enumerate(panels):
            image = axes[row, col].imshow(
                field, origin="lower", cmap=panel_cmap, vmin=vmin, vmax=vmax, aspect="auto"
            )
            axes[row, col].set_title(f"{name} {title}")
            axes[row, col].set_xlabel("X")
            fig.colorbar(image, ax=axes[row, col], fraction=0.046)
        axes[row, 0].set_ylabel("Y")
    fig.suptitle(f"case {case_idx}  t={time_step}  Z={z_layer}")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_layer_node_figures(layer_pred, layer_truth, well_xy, out_dir):
    """每口井各一张层节点折线图和一张热力图。"""
    os.makedirs(out_dir, exist_ok=True)
    n_case = layer_pred.shape[0]
    for case_idx in range(n_case):
        for well_idx, (wx, wy) in enumerate(np.asarray(well_xy)):
            pred = layer_pred[case_idx, :, well_idx]
            truth = layer_truth[case_idx, :, well_idx]
            curve_path = os.path.join(
                out_dir,
                f"case{case_idx}_well{well_idx}_layers_X{wx:.0f}_Y{wy:.0f}.png",
            )
            heat_path = os.path.join(
                out_dir,
                f"case{case_idx}_well{well_idx}_layers_heat_X{wx:.0f}_Y{wy:.0f}.png",
            )
            plot_one_well_layer_curves(
                pred, truth, curve_path, case_idx, well_idx, wx, wy
            )
            plot_one_well_layer_heatmap(
                pred, truth, heat_path, case_idx, well_idx, wx, wy
            )
            print(f"saved {curve_path}")
            print(f"saved {heat_path}")


def apply_checkpoint_norm(node_info, edge_info, normalize_info):
    """用 checkpoint 中的 min/max 重算归一化张量，与训练尺度一致。"""
    if not use_norm:
        return node_info, edge_info
    return {
        "input_attr": normalize_max_min(
            node_info["input_attr"],
            normalize_info["input_max"],
            normalize_info["input_min"],
        ),
        "y_prod": normalize_max_min(
            node_info["y_prod"],
            normalize_info["y_prod_max"],
            normalize_info["y_prod_min"],
        ),
        "y_state": normalize_max_min(
            node_info["y_state"],
            normalize_info["y_state_max"],
            normalize_info["y_state_min"],
        ),
        "q_base": normalize_max_min(
            node_info["q_base"],
            normalize_info["y_prod_max"],
            normalize_info["y_prod_min"],
        ),
    }, {
        "edge_index": edge_info["edge_index"],
        "edge_attr": normalize_max_min(
            edge_info["edge_attr"],
            normalize_info["edge_attr_max"],
            normalize_info["edge_attr_min"],
        ),
    }


def main(smoke=False):
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    verbose = smoke

    print(f"Loaded checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    normalize_info = checkpoint["normalize_info"]
    print(f"Using normalize_info from checkpoint epoch {checkpoint['epoch']}")
    ckpt_delta = checkpoint.get("predict_delta", normalize_info.get("predict_delta"))
    if ckpt_delta is not None and bool(ckpt_delta) != bool(predict_delta):
        raise ValueError(
            f"checkpoint predict_delta={bool(ckpt_delta)} 与脚本开关 {predict_delta} 不一致"
        )
    print(f"predict_delta={predict_delta}，推理每步输入使用真值")

    grid_info, node_info, _, edge_info, _, _ = load_and_preprocess_data(
        num_time_step=Nt,
        time_start=time_start,
        num_train_time_step=num_train_time_step,
        device=device,
        predict_delta=predict_delta,
    )
    used_node_info, used_edge_info = apply_checkpoint_norm(
        node_info, edge_info, normalize_info
    )

    node_attr, edge_attr, _, y_prod, y_state, _q_base = build_full_graph_from_data(
        node_info=used_node_info,
        edge_info=used_edge_info,
        case_idx=0,
        time_step=0,
    )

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
        aggr="add",
        use_residual=use_residual,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_prod_max = normalize_info["y_prod_max"].to(device)
    y_prod_min = normalize_info["y_prod_min"].to(device)
    y_state_max = normalize_info["y_state_max"].to(device)
    y_state_min = normalize_info["y_state_min"].to(device)

    well_mask_cpu = grid_info["prod_well_mask"].bool()
    well_mask = well_mask_cpu.to(device)
    well_id = grid_info["well_id"].to(device)
    well_xy = grid_info["well_xy"].cpu().numpy()
    num_well = grid_info["num_well"]
    print(f"油井数={num_well}，油井层节点={int(well_mask_cpu.sum())}")
    for i, (wx, wy) in enumerate(well_xy):
        print(f"  well {i}: X={wx:.0f} Y={wy:.0f}")
    layer_index = layer_gather_index(grid_info["well_id"], well_mask_cpu, num_well)
    n_layer = layer_index.shape[1]

    num_case = 30
    n_rollout = 2 if smoke else num_train_time_step
    print(
        f"评估 case0（共 {num_case} case），rollout {n_rollout} 步，"
        f"每步输入为真值 (dataset_test.npy)"
    )
    well_pred = np.empty((num_case, n_rollout, num_well, 2), dtype=np.float32)
    well_truth = np.empty_like(well_pred)
    field_pred = np.empty((num_case, n_rollout, 78720, 2), dtype=np.float32)
    field_truth = np.empty_like(field_pred)
    layer_pred = np.empty(
        (num_case, n_rollout, num_well, n_layer, 2), dtype=np.float32
    )
    layer_truth = np.empty_like(layer_pred)
    step_sse = np.empty((num_case, n_rollout, 4), dtype=np.float64)
    step_sst = np.empty_like(step_sse)
    step_r2 = np.empty((num_case, n_rollout, 4), dtype=np.float32)
    step_well_mae = np.empty((num_case, n_rollout, 2), dtype=np.float32)

    edge_attr_dev = used_edge_info["edge_attr"].to(device)
    edge_index_dev = used_edge_info["edge_index"].to(device)
    node_x, node_y, node_z = load_node_xyz(static_csv)

    with torch.no_grad():
        for case_idx in range(num_case):
            for t in range(n_rollout):
                x, _, _, y_prod_t, y_state_t, q_base = build_full_graph_from_data(
                    node_info=used_node_info,
                    edge_info=used_edge_info,
                    case_idx=case_idx,
                    time_step=t,
                )
                x = x.to(device)
                y_prod_t = y_prod_t.to(device)
                y_state_t = y_state_t.to(device)
                q_base = q_base.to(device)

                raw_prod, raw_state = model(
                    x, edge_attr_dev, edge_index_dev, prod_well_mask=well_mask
                )
                pred_prod, pred_state = apply_prediction(
                    x, raw_prod, raw_state, predict_delta, q_base
                )
                if use_norm:
                    pred_prod = inverse_normalize_max_min(pred_prod, y_prod_max, y_prod_min)
                    y_prod_t = inverse_normalize_max_min(y_prod_t, y_prod_max, y_prod_min)
                    pred_state = inverse_normalize_max_min(pred_state, y_state_max, y_state_min)
                    y_state_t = inverse_normalize_max_min(y_state_t, y_state_max, y_state_min)
                if case_idx == 0 and t == 0:
                    state_map_path = os.path.join(
                        save_dir, f"case0_t000_Z{plot_z}_ps.png"
                    )
                    plot_layer_pressure_saturation(
                        pred_state,
                        y_state_t,
                        node_x,
                        node_y,
                        node_z,
                        state_map_path,
                        plot_z,
                        case_idx,
                        t,
                    )
                    print(f"pressure/saturation map saved to: {state_map_path}")

                pred_tot = sum_prod_by_well(pred_prod, well_id, num_well)
                truth_tot = sum_prod_by_well(y_prod_t, well_id, num_well)

                well_diff = pred_tot - truth_tot
                well_mae = torch.mean(torch.abs(well_diff), dim=0)
                sse, sst = step_sse_sst(
                    pred_tot, truth_tot, pred_state, y_state_t
                )
                r2 = r2_from_sse_sst(sse.cpu().numpy(), sst.cpu().numpy())
                well_mae_np = well_mae.cpu().numpy()
                step_sse[case_idx, t] = sse.cpu().numpy()
                step_sst[case_idx, t] = sst.cpu().numpy()
                step_r2[case_idx, t] = r2
                step_well_mae[case_idx, t] = well_mae_np
                print(
                    format_train_metrics(
                        f"case {case_idx:02d} t={t:03d}", r2, well_mae_np
                    )
                )
                if verbose:
                    mae_prod = torch.mean(
                        torch.abs(pred_prod[well_mask] - y_prod_t[well_mask]), dim=0
                    )
                    mae_state = torch.mean(torch.abs(pred_state - y_state_t), dim=0)
                    dqw = " ".join(f"{v:.4f}" for v in well_diff[:, 0].tolist())
                    dqo = " ".join(f"{v:.4f}" for v in well_diff[:, 1].tolist())
                    print(
                        f"  井点 MAE Qw={mae_prod[0]:.4f} Qo={mae_prod[1]:.4f} "
                        f"P={mae_state[0]:.4f} Sw={mae_state[1]:.6f}"
                    )
                    print(f"  ΔQw(pred-truth)=[{dqw}]")
                    print(f"  ΔQo(pred-truth)=[{dqo}]")
                well_pred[case_idx, t] = pred_tot.cpu().numpy()
                well_truth[case_idx, t] = truth_tot.cpu().numpy()
                pred_layer = pred_prod[well_mask].cpu().numpy()
                truth_layer = y_prod_t[well_mask].cpu().numpy()
                layer_pred[case_idx, t] = pred_layer[layer_index]
                layer_truth[case_idx, t] = truth_layer[layer_index]

                field_pred[case_idx, t] = pred_state.cpu().numpy()
                field_truth[case_idx, t] = y_state_t.cpu().numpy()

            case_diff = well_pred[case_idx] - well_truth[case_idx]
            print(
                f"case {case_idx:02d} 完成 | "
                f"WellΔQw={np.mean(np.abs(case_diff[..., 0])):.4f}  "
                f"WellΔQo={np.mean(np.abs(case_diff[..., 1])):.4f}"
            )
            print_case_well_r2(
                f"[case {case_idx} 前{n_rollout}步单井时间序列]",
                well_pred[case_idx],
                well_truth[case_idx],
                well_xy,
            )

    step_metrics = {
        "sse": step_sse,
        "sst": step_sst,
        "r2": step_r2,
        "well_mae": step_well_mae,
    }
    print_aggregate_summary(well_pred, well_truth, well_xy, step_metrics)

    well_totals = {
        "pred": well_pred,
        "truth": well_truth,
        "diff": well_pred - well_truth,
        "well_xy": well_xy,
        "well_id": grid_info["well_id"].cpu().numpy(),
        "step_metrics": step_metrics,
        "layer_pred": layer_pred,
        "layer_truth": layer_truth,
    }
    field_totals = {
        "pred": field_pred,
        "truth": field_truth,
        "diff": field_pred - field_truth,
    }
    np.save(os.path.join(save_dir, "well_totals.npy"), well_totals)
    np.save(os.path.join(save_dir, "field_totals.npy"), field_totals)
    print(f"well_totals saved to: {save_dir}")
    print(f"well_totals pred/truth/diff shape: {well_pred.shape}")
    print(f"well_totals layer_pred/layer_truth shape: {layer_pred.shape}")
    if not smoke:
        plot_well_curves(well_pred, well_truth, well_xy, save_dir)
        # plot_layer_node_figures(layer_pred, layer_truth, well_xy, save_dir)


def plot_from_saved():
    well_totals = np.load(os.path.join(save_dir, "well_totals.npy"), allow_pickle=True).item()
    os.makedirs(save_dir, exist_ok=True)
    well_pred = well_totals["pred"][:1]
    well_truth = well_totals["truth"][:1]
    well_xy = well_totals["well_xy"]
    step_metrics = well_totals.get("step_metrics")
    if step_metrics is not None:
        step_metrics = {
            key: np.asarray(value)[:1] if np.ndim(value) > 0 else value
            for key, value in step_metrics.items()
        }
    print(f"只出 case0 图，pred/truth shape={well_pred.shape}")
    for case_idx in range(well_pred.shape[0]):
        if step_metrics is not None:
            print_case_step_metrics(
                case_idx,
                step_metrics["r2"][case_idx],
                step_metrics["well_mae"][case_idx],
            )
        print_case_well_r2(
            f"[case {case_idx} 前{well_pred.shape[1]}步单井时间序列]",
            well_pred[case_idx],
            well_truth[case_idx],
            well_xy,
        )
    print_aggregate_summary(well_pred, well_truth, well_xy, step_metrics)
    plot_well_curves(well_pred, well_truth, well_xy, save_dir)
    layer_pred = well_totals.get("layer_pred")
    layer_truth = well_totals.get("layer_truth")
    # if layer_pred is None or layer_truth is None:
    #     print("well_totals.npy 没有层井节点序列，需要重跑全量测试后才能出层节点对比图")
    # else:
    #     plot_layer_node_figures(
    #         np.asarray(layer_pred)[:1],
    #         np.asarray(layer_truth)[:1],
    #         well_xy,
    #         save_dir,
    #     )


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args and args[0] == "--plot-only":
        plot_from_saved()
    else:
        main(smoke="--smoke" in args)
