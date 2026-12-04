import os

import numpy as np
import pandas as pd
import torch

from load_and_preprocess_data import (
    N_FEAT,
    N_INPUT,
    N_NODE,
    N_PROD,
    N_STATE,
    P_SW_SLICE,
    ROLLOUT_STEPS,
    align_residual_channel_minmax,
    apply_norm_residual,
    apply_prediction,
    assemble_input_and_targets,
    build_full_graph_from_data,
    build_rollout_window_from_data,
    calculate_max_and_min,
    inverse_normalize_max_min,
    normalize_max_min,
    prod_to_input,
    state_to_input_ps,
    sum_prod_by_well,
)

N_CASE = 30


def _repo_root():
    return os.path.dirname(os.path.abspath(__file__))


def load_and_preprocess_data(num_time_step: int,
                             time_start: int,
                             num_train_time_step: int,
                             device: torch.device,
                             predict_delta: bool = True):
    """
    从 dataset_test.npy 与有效节点邻接表读入多 case 图数据。
    节点张量保留在 CPU，避免把整表复制到 GPU。
    predict_delta 为 True 时，输入里的压力/饱和度与状态监督共用 min/max，
    t 时刻层产量 q_base 与产量监督共用 min/max。q_base 不进入网络。
    """
    if num_train_time_step > num_time_step:
        raise ValueError("num_train_time_step out of range")
    if num_train_time_step < 1:
        raise ValueError("num_train_time_step 必须 >= 1")

    repo_root = "/home/wcc/repos/9W6_surrogate/"
    dataset_path = os.path.join(repo_root, "dataset_test.npy")
    adj_path = os.path.join(repo_root, "static_adj_info_df.csv")

    data = torch.from_numpy(np.load(dataset_path)).to(torch.float32)
    if data.ndim != 4 or data.shape[1] != N_NODE or data.shape[3] != N_FEAT:
        raise ValueError(
            f"dataset.npy shape 应为 [>= {N_CASE}, {N_NODE}, Nt, {N_FEAT}]，实际 {tuple(data.shape)}"
        )
    if data.shape[0] < N_CASE:
        raise ValueError(f"case 数不足: 需要 {N_CASE}，实际 {data.shape[0]}")
    data = data[:N_CASE]
    need_t = time_start + num_time_step + 1
    if data.shape[2] < need_t:
        raise ValueError("num_time_step out of range")

    data = data[:, :, time_start:need_t, :]
    if data.shape != (N_CASE, N_NODE, num_time_step + 1, N_FEAT):
        raise ValueError(
            f"时间切片后 shape 应为 {(N_CASE, N_NODE, num_time_step + 1, N_FEAT)}，实际 {tuple(data.shape)}"
        )

    input_attr, y_prod, y_state, q_base = assemble_input_and_targets(data)
    del data
    if input_attr.shape[-1] != N_INPUT or y_prod.shape[-1] != N_PROD or y_state.shape[-1] != N_STATE:
        raise ValueError("特征切分后通道数不正确")

    prod_well_mask, well_id, well_xy = load_prod_well_index(repo_root)
    num_well = int(well_xy.shape[0])

    train_input = input_attr[:, :, :num_train_time_step, :]
    train_prod = y_prod[:, prod_well_mask, :num_train_time_step, :]
    train_state = y_state[:, :, :num_train_time_step, :]
    train_q = q_base[:, prod_well_mask, :num_train_time_step, :]

    input_max, input_min = calculate_max_and_min(train_input)
    y_prod_max, y_prod_min = calculate_max_and_min(train_prod)
    y_state_max, y_state_min = calculate_max_and_min(train_state)
    if predict_delta:
        q_max, q_min = calculate_max_and_min(train_q)
        y_prod_max = torch.maximum(y_prod_max, q_max)
        y_prod_min = torch.minimum(y_prod_min, q_min)
        input_max, input_min, y_state_max, y_state_min = align_residual_channel_minmax(
            input_max, input_min, y_state_max, y_state_min
        )

    input_attr_norm = normalize_max_min(input_attr, input_max, input_min)
    y_prod_norm = normalize_max_min(y_prod, y_prod_max, y_prod_min)
    y_state_norm = normalize_max_min(y_state, y_state_max, y_state_min)
    q_base_norm = normalize_max_min(q_base, y_prod_max, y_prod_min)

    grid_info = {
        "num_node": N_NODE,
        "num_case": N_CASE,
        "num_time_step": num_time_step,
        "num_train_time_step": num_train_time_step,
        "rollout_steps": ROLLOUT_STEPS,
        "predict_delta": bool(predict_delta),
        "num_well": num_well,
        "prod_well_mask": prod_well_mask,
        "well_id": well_id,
        "well_xy": well_xy,
    }

    node_info = {
        "input_attr": input_attr,
        "y_prod": y_prod,
        "y_state": y_state,
        "q_base": q_base,
    }
    node_norm_info = {
        "input_attr": input_attr_norm,
        "y_prod": y_prod_norm,
        "y_state": y_state_norm,
        "q_base": q_base_norm,
    }

    adj = pd.read_csv(adj_path)
    required_adj_cols = ["源节点编号", "目的节点编号", "边传导率", "边方向"]
    missing = [name for name in required_adj_cols if name not in adj.columns]
    if missing:
        raise ValueError(f"{adj_path} 缺少列: {missing}")

    src = torch.tensor(adj["源节点编号"].values, dtype=torch.long)
    dst = torch.tensor(adj["目的节点编号"].values, dtype=torch.long)
    trans = torch.tensor(adj["边传导率"].values, dtype=torch.float32)
    direction = torch.tensor(adj["边方向"].values, dtype=torch.long)
    if src.min() < 0 or dst.min() < 0 or src.max() >= N_NODE or dst.max() >= N_NODE:
        raise ValueError("边端点编号超出有效节点范围 [0, 78720)")

    edge_index = torch.stack([src, dst], dim=0)
    num_edge = edge_index.shape[1]
    edge_attr = torch.zeros(num_edge, 4, dtype=torch.float32)
    edge_attr[:, 0] = trans
    edge_attr[direction == 0, 1] = 1
    edge_attr[direction == 1, 2] = 1
    edge_attr[direction == 2, 3] = 1

    edge_attr_max, edge_attr_min = calculate_max_and_min(edge_attr)
    edge_attr_norm = normalize_max_min(edge_attr, edge_attr_max, edge_attr_min)

    edge_info = {
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }
    edge_norm_info = {
        "edge_index": edge_index,
        "edge_attr": edge_attr_norm,
    }

    normalize_info = {
        "input_max": input_max,
        "input_min": input_min,
        "y_prod_max": y_prod_max,
        "y_prod_min": y_prod_min,
        "y_state_max": y_state_max,
        "y_state_min": y_state_min,
        "edge_attr_max": edge_attr_max,
        "edge_attr_min": edge_attr_min,
        "predict_delta": bool(predict_delta),
    }

    _ = device  # 节点/边张量保留 CPU，训练循环里再 batch.to(device)
    return grid_info, node_info, node_norm_info, edge_info, edge_norm_info, normalize_info


def load_prod_well_index(repo_root):
    """从静态表构建油井层 mask 与按 (X,Y) 编号的 well_id。"""
    static_path = os.path.join(repo_root, "static_valid_data.csv")
    static_df = pd.read_csv(static_path, usecols=["X", "Y", "Z", "节点类型编码"])
    if len(static_df) != N_NODE:
        raise ValueError(f"静态行数应为 {N_NODE}，实际 {len(static_df)}")
    node_type = static_df["节点类型编码"].to_numpy()
    xy = static_df[["X", "Y"]].to_numpy(dtype=np.float32)
    prod_well_mask = torch.tensor(node_type == 2.0)
    well_id = torch.full((N_NODE,), -1, dtype=torch.long)
    oil_idx = np.flatnonzero(node_type == 2.0)
    if oil_idx.size == 0:
        raise ValueError("静态数据中没有节点类型编码=2 的油井层")
    uniques, codes = np.unique(xy[oil_idx], axis=0, return_inverse=True)
    well_id[oil_idx] = torch.from_numpy(np.asarray(codes, dtype=np.int64))
    well_xy = torch.from_numpy(np.asarray(uniques, dtype=np.float32))
    return prod_well_mask, well_id, well_xy
