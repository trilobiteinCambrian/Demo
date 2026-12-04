import os

import numpy as np
import pandas as pd
import torch

N_CASE = 120
N_NODE = 78720
N_FEAT = 17
N_INPUT = 13
N_PROD = 2
N_STATE = 2

# npy 17 通道：0:9 静态，9:11 注水/流压，11:13 压力/饱和度，13:15 层产量，15:17 已对齐的 t+1 压力/饱和度
NPY_STATIC_SLICE = slice(0, 9)
NPY_CTRL_SLICE = slice(9, 11)
NPY_PS_SLICE = slice(11, 13)
NPY_PROD_SLICE = slice(13, 15)
NPY_STATE_SLICE = slice(15, 17)
# 组装后 13 维输入末两维是 t 压力、t 水饱和度
P_SW_SLICE = slice(11, 13)
ROLLOUT_STEPS = 8


def _repo_root():
    return os.path.dirname(os.path.abspath(__file__))


def load_and_preprocess_data(num_time_step: int,
                             time_start: int,
                             num_train_time_step: int,
                             device: torch.device,
                             predict_delta: bool = True):
    """
    从 dataset.npy 与有效节点邻接表读入多 case 图数据。
    节点张量保留在 CPU，避免把整表复制到 GPU。
    predict_delta 为 True 时，输入里的压力/饱和度与状态监督共用 min/max，
    t 时刻层产量 q_base 与产量监督共用 min/max。q_base 不进入网络。
    """
    if num_train_time_step > num_time_step:
        raise ValueError("num_train_time_step out of range")
    if num_train_time_step < 1:
        raise ValueError("num_train_time_step 必须 >= 1")

    repo_root = "/data/case_96000_data/"
    dataset_path = os.path.join(repo_root, "dataset_training_120.npy")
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


def assemble_input_and_targets(data):
    """
    从 [..., T+1, 17] 的 npy 窗口组装模型输入与监督。
    输入 13 维：单元深度、孔隙度、孔隙体积、束缚水体积、X/Y/Z 渗透率、
    节点类型编码、净毛比、t+1 层注水量、t+1 层井底流压、t 压力、t 水饱和度。
    层产量不进入输入。q_base 是 t 时刻层产水/产油，只在 predict_delta 时作为残差基准。
    层监督为 t+1 产水/产油以及 npy 中已对齐的 t+1 压力/水饱和度。
    井总产水/产油由油井层按 well_id 对 20 层求和得到。
    """
    if data.ndim != 4 or data.shape[-1] != N_FEAT or data.shape[2] < 2:
        raise ValueError(
            f"assemble 需要 [C, N, T+1, {N_FEAT}] 且 T+1>=2，实际 {tuple(data.shape)}"
        )
    t_len = data.shape[2] - 1
    static = data[:, :, :t_len, NPY_STATIC_SLICE]
    ctrl_next = data[:, :, 1:t_len + 1, NPY_CTRL_SLICE]
    ps = data[:, :, :t_len, NPY_PS_SLICE]
    prod_all = data[:, :, :, NPY_PROD_SLICE]
    y_state = data[:, :, :t_len, NPY_STATE_SLICE]
    input_attr = torch.cat([static, ctrl_next, ps], dim=-1)
    y_prod = prod_all[:, :, 1:t_len + 1]
    q_base = prod_all[:, :, :t_len]
    if (
        input_attr.shape[-1] != N_INPUT
        or y_prod.shape[-1] != N_PROD
        or y_state.shape[-1] != N_STATE
        or q_base.shape[-1] != N_PROD
        or input_attr.shape[2] != t_len
        or y_prod.shape[2] != t_len
        or y_state.shape[2] != t_len
        or q_base.shape[2] != t_len
    ):
        raise ValueError(
            f"组装后通道/时间不正确: x={tuple(input_attr.shape)} "
            f"y_prod={tuple(y_prod.shape)} y_state={tuple(y_state.shape)} "
            f"q_base={tuple(q_base.shape)}"
        )
    return input_attr, y_prod, y_state, q_base


def sum_prod_by_well(prod, well_id, num_well):
    """
    将层产量按 well_id 沿 Z 加总。
    :param prod: [N, 2]
    :param well_id: [N]，油井层为 0..num_well-1，其余 -1
    :return: [num_well, 2]
    """
    mask = well_id >= 0
    totals = torch.zeros(num_well, prod.shape[-1], device=prod.device, dtype=prod.dtype)
    totals.index_add_(0, well_id[mask], prod[mask])
    return totals


def build_full_graph_from_data(node_info: dict,
                               edge_info: dict,
                               case_idx: int,
                               time_step: int):
    """取出某一个 case、某一个时间步的图。"""
    x = node_info["input_attr"][case_idx, :, time_step, :].contiguous()
    y_prod = node_info["y_prod"][case_idx, :, time_step, :].contiguous()
    y_state = node_info["y_state"][case_idx, :, time_step, :].contiguous()
    q_base = node_info["q_base"][case_idx, :, time_step, :].contiguous()
    return x, edge_info["edge_attr"], edge_info["edge_index"], y_prod, y_state, q_base


def build_rollout_window_from_data(node_info: dict,
                                   edge_info: dict,
                                   case_idx: int,
                                   time_start: int,
                                   rollout_steps: int):
    """取出 [time_start, time_start+K) 窗口，x/y 最后一维为时间。"""
    t1 = time_start + rollout_steps
    x = node_info["input_attr"][case_idx, :, time_start:t1, :].permute(0, 2, 1).contiguous()
    y_prod = node_info["y_prod"][case_idx, :, time_start:t1, :].permute(0, 2, 1).contiguous()
    y_state = node_info["y_state"][case_idx, :, time_start:t1, :].permute(0, 2, 1).contiguous()
    q_base = node_info["q_base"][case_idx, :, time_start:t1, :].permute(0, 2, 1).contiguous()
    return x, edge_info["edge_attr"], edge_info["edge_index"], y_prod, y_state, q_base


def apply_norm_residual(x, delta_prod, delta_state, q_base):
    """归一化空间残差：产量 t+1 = q_base + Δ，压力/饱和度 t+1 = 输入 t + Δ。"""
    pred_prod = q_base + delta_prod
    pred_state = x[:, P_SW_SLICE] + delta_state
    return pred_prod, pred_state


def apply_prediction(x, raw_prod, raw_state, predict_delta: bool, q_base=None):
    """
    把产量头、状态头还原成 t+1。
    predict_delta 为 True 时头输出相对变化量：产量相对 q_base，压力/饱和度相对输入中的 t。
    为 False 时头输出就是下一时刻的值。
    """
    if predict_delta:
        if q_base is None:
            raise ValueError("predict_delta 需要 t 时刻层产量 q_base")
        return apply_norm_residual(x, raw_prod, raw_state, q_base)
    return raw_prod, raw_state


def align_residual_channel_minmax(input_max, input_min, y_state_max, y_state_min):
    """压力/饱和度输入与状态监督共用一套 min/max，使 t+Δ 与真值在同一尺度。"""
    input_max = input_max.clone()
    input_min = input_min.clone()
    input_max[P_SW_SLICE] = torch.maximum(input_max[P_SW_SLICE], y_state_max)
    input_min[P_SW_SLICE] = torch.minimum(input_min[P_SW_SLICE], y_state_min)
    y_state_max = input_max[P_SW_SLICE].clone()
    y_state_min = input_min[P_SW_SLICE].clone()
    return input_max, input_min, y_state_max, y_state_min


def state_to_input_ps(pred_state, y_state_max, y_state_min, input_max, input_min, use_norm=True):
    """把状态头的 P/Sw 转到输入通道 11–12 的数值空间。"""
    if not use_norm:
        return pred_state
    phys = inverse_normalize_max_min(pred_state, y_state_max, y_state_min)
    return normalize_max_min(phys, input_max[P_SW_SLICE], input_min[P_SW_SLICE])


def prod_to_input(pred_prod, y_prod_max, y_prod_min, input_max, input_min, use_norm=True):
    """层产量不在输入里，不再映射到输入通道。"""
    _ = (y_prod_max, y_prod_min, input_max, input_min, use_norm)
    return pred_prod


def calculate_max_and_min(x):
    """
    计算最后一维各通道的最大值和最小值。
    :param x: [..., dim_x]
    :return: 最大值 ([dim_x]), 最小值 ([dim_x])
    """
    flat = x.reshape(-1, x.shape[-1])
    return flat.max(dim=0).values, flat.min(dim=0).values


def normalize_max_min(x, x_max, x_min, eps=1e-8):
    """
    对 x 做 min-max 归一化，x_max / x_min 沿最后一维广播。
    """
    denom = x_max - x_min
    denom = torch.where(denom.abs() < eps, torch.ones_like(denom), denom)
    return (x - x_min) / denom


def inverse_normalize_max_min(x, x_max, x_min):
    """对 x 做 min-max 反归一化。"""
    return x * (x_max - x_min) + x_min
