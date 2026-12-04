"""用冻结的 SubsurfaceGNN 做单步真值注水环境。

每一步从 npy 读取时刻 t 的压力和水饱和度，把策略给出的 t+1 井总注水
分配到层上之后前向一次。预测出的压力和饱和度不写回下一步输入。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from empirical_guardrails import dynamic_iw_bounds, project_box_sum_upper
from layer_injection_map import N_INJ, N_LAYER, allocate_layer_injection, cap_layer_injection

SL_DIR = Path(__file__).resolve().parents[1] / "supervised_learning"
if str(SL_DIR) not in sys.path:
    sys.path.insert(0, str(SL_DIR))

from model import SubsurfaceGNN

N_NODE = 78720
N_FEAT = 17
N_INPUT = 13
N_PROD = 8
N_WELL = N_PROD + N_INJ
OBS_DIM = 118
TIME_START = 20
HORIZON = 20
IW_MAX = 70.0
TOTAL_IW_CAP = 575.0
MAX_IW_DELTA = 10.0

CH_KX = 4
CH_KY = 5
CH_KZ = 6
CH_INJ = 9
CH_BHP = 10
CH_P = 11
CH_SW = 12
CH_QW = 13
CH_QO = 14

DEFAULT_CHECKPOINT = (
    "/home/wcc/repos/9W6_surrogate/total_TF_t+1/supervised_learning/"
    "now_sgnn_checkpoint_epoch2000.pth"
)
DEFAULT_NPY = "/data/case_96000_data/dataset_training_120.npy"
DEFAULT_TEST_NPY = "/home/wcc/repos/9W6_surrogate/dataset_test.npy"
DEFAULT_STATIC = "/data/case_96000_data/static_valid_data.csv"
DEFAULT_ADJ = "/data/case_96000_data/static_adj_info_df.csv"

# 与静态表按 (X, Y) 升序一致。生产井在观测里排在注水井前面。
EXPECTED_PROD_XY = np.array(
    [
        [11.0, 42.0],
        [11.0, 59.0],
        [15.0, 77.0],
        [21.0, 25.0],
        [26.0, 42.0],
        [26.0, 95.0],
        [27.0, 59.0],
        [27.0, 77.0],
    ],
    dtype=np.float64,
)
EXPECTED_INJ_XY = np.array(
    [
        [16.0, 86.0],
        [17.0, 33.0],
        [17.0, 103.0],
        [18.0, 49.0],
        [20.0, 68.0],
        [26.0, 34.0],
        [28.0, 52.0],
        [31.0, 68.0],
        [31.0, 82.0],
        [31.0, 100.0],
    ],
    dtype=np.float64,
)


def _as_float_vector(value, size: int, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape {(size,)}, got {array.shape}")
    return array


def normalize_max_min(values: np.ndarray, vmin: np.ndarray, vmax: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """沿最后一维做 min-max。分母过小的通道保持平移后除以 1。"""
    low = np.asarray(vmin, dtype=np.float32)
    high = np.asarray(vmax, dtype=np.float32)
    denom = high - low
    denom = np.where(np.abs(denom) < eps, np.ones_like(denom), denom)
    return (np.asarray(values, dtype=np.float32) - low) / denom


def _well_nodes(static: pd.DataFrame, code: float, expected_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回按 (X, Y)、Z 排序的井层节点下标，形状 [n_well, 20]。"""
    node_type = static["节点类型编码"].to_numpy()
    mask = np.isclose(node_type, code)
    idx = np.flatnonzero(mask)
    xy = static.loc[mask, ["X", "Y"]].to_numpy(dtype=np.float64)
    z = static.loc[mask, "Z"].to_numpy(dtype=np.float64)
    wells = np.unique(xy, axis=0)
    if wells.shape != expected_xy.shape or not np.allclose(wells, expected_xy):
        raise ValueError(f"节点类型 {code} 的井口坐标与约定不一致: {wells.tolist()}")
    nodes = np.empty((wells.shape[0], N_LAYER), dtype=np.int64)
    for well_i, (x_well, y_well) in enumerate(wells):
        selected = np.flatnonzero(np.isclose(xy[:, 0], x_well) & np.isclose(xy[:, 1], y_well))
        order = np.argsort(z[selected])
        ordered = idx[selected[order]]
        ordered_z = z[selected[order]]
        if ordered.shape != (N_LAYER,) or not np.allclose(ordered_z, np.arange(1, N_LAYER + 1)):
            raise ValueError(f"井 ({x_well}, {y_well}) 的层不是 Z=1…{N_LAYER}")
        nodes[well_i] = ordered
    return wells, nodes


def load_well_index(static_csv: str | Path) -> dict[str, np.ndarray]:
    static = pd.read_csv(static_csv, usecols=["X", "Y", "Z", "节点类型编码"])
    if len(static) != N_NODE:
        raise ValueError(f"静态节点数应为 {N_NODE}，实际 {len(static)}")
    _, prod_nodes = _well_nodes(static, 2.0, EXPECTED_PROD_XY)
    _, inj_nodes = _well_nodes(static, 1.0, EXPECTED_INJ_XY)
    obs_nodes = np.concatenate([prod_nodes, inj_nodes], axis=0)
    if obs_nodes.shape != (N_WELL, N_LAYER):
        raise ValueError(f"观测井层下标应为 {(N_WELL, N_LAYER)}，实际 {obs_nodes.shape}")
    well_id = np.full(N_NODE, -1, dtype=np.int64)
    for well_i in range(N_PROD):
        well_id[prod_nodes[well_i]] = well_i
    prod_mask = well_id >= 0
    return {
        "prod_nodes": prod_nodes,
        "inj_nodes": inj_nodes,
        "obs_nodes": obs_nodes,
        "well_id": well_id,
        "prod_mask": prod_mask,
    }


def load_normalized_edges(adj_csv: str | Path, edge_min: np.ndarray, edge_max: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    adj = pd.read_csv(adj_csv)
    required = ["源节点编号", "目的节点编号", "边传导率", "边方向"]
    missing = [name for name in required if name not in adj.columns]
    if missing:
        raise ValueError(f"{adj_csv} 缺少列: {missing}")
    src = torch.tensor(adj["源节点编号"].to_numpy(), dtype=torch.long)
    dst = torch.tensor(adj["目的节点编号"].to_numpy(), dtype=torch.long)
    if int(src.min()) < 0 or int(dst.min()) < 0 or int(src.max()) >= N_NODE or int(dst.max()) >= N_NODE:
        raise ValueError("边端点编号超出有效节点范围")
    trans = torch.tensor(adj["边传导率"].to_numpy(), dtype=torch.float32)
    direction = adj["边方向"].to_numpy()
    edge_attr = torch.zeros(trans.shape[0], 4, dtype=torch.float32)
    edge_attr[:, 0] = trans
    edge_attr[direction == 0, 1] = 1
    edge_attr[direction == 1, 2] = 1
    edge_attr[direction == 2, 3] = 1
    norm = torch.from_numpy(normalize_max_min(edge_attr.numpy(), edge_min, edge_max))
    return torch.stack([src, dst], dim=0), norm


def build_frozen_sgnn(checkpoint_path: str | Path, device: torch.device) -> tuple[SubsurfaceGNN, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if bool(checkpoint.get("predict_delta", True)):
        raise RuntimeError("checkpoint predict_delta 必须为 False，当前权重才会直接输出 t+1 绝对值")
    normalize_info = checkpoint["normalize_info"]
    model = SubsurfaceGNN(
        node_input_dim=N_INPUT,
        edge_input_dim=4,
        encoder_hidden_dim=[128, 128],
        node_latent_dim=N_INPUT,
        edge_latent_dim=128,
        edge_hidden_dim=[128],
        node_hidden_dim=[128],
        processor_layers=3,
        decoder_hidden_dim=[128, 128],
        prod_output_dim=2,
        state_output_dim=2,
        num_groups=1,
        dropout_rate_encoder=0.1,
        dropout_rate_processor=0.0,
        dropout_rate_decoder=0.1,
        activation_fn=nn.ELU,
        aggr="add",
        use_residual=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, normalize_info


def compose_physical_input(
    now: np.ndarray,
    nxt: np.ndarray,
    layer_iw: np.ndarray,
    inj_nodes: np.ndarray,
) -> np.ndarray:
    """组装未归一化的 13 维节点特征。通道 11、12 始终是 npy 在 t 的真值。"""
    if now.shape != (N_NODE, N_FEAT) or nxt.shape != (N_NODE, N_FEAT):
        raise ValueError(f"帧形状应为 {(N_NODE, N_FEAT)}，实际 {now.shape} / {nxt.shape}")
    features = np.zeros((N_NODE, N_INPUT), dtype=np.float32)
    features[:, 0:9] = now[:, 0:9]
    features[inj_nodes, CH_INJ] = np.asarray(layer_iw, dtype=np.float32)
    features[:, CH_BHP] = nxt[:, CH_BHP]
    features[:, CH_P] = now[:, CH_P]
    features[:, CH_SW] = now[:, CH_SW]
    return features


def observation_from_frames(
    now: np.ndarray,
    nxt: np.ndarray,
    obs_nodes: np.ndarray,
    inj_nodes: np.ndarray,
    input_min: np.ndarray,
    input_max: np.ndarray,
    iw_max: float,
    predicted_ps: np.ndarray | None = None,
    executed_iw: np.ndarray | None = None,
) -> np.ndarray:
    """18 口井的压力、饱和度、流压、渗透率，外加 10 口注水井的 t 时刻井总注水。"""
    def well_mean(frame: np.ndarray, channel: int) -> np.ndarray:
        return frame[:, channel][obs_nodes].mean(axis=1).astype(np.float32)

    if predicted_ps is None:
        pressure_phys = well_mean(now, CH_P)
        saturation_phys = well_mean(now, CH_SW)
    else:
        if predicted_ps.shape != (N_NODE, 2):
            raise ValueError(f"predicted_ps 形状应为 {(N_NODE, 2)}，实际 {predicted_ps.shape}")
        pressure_phys = predicted_ps[:, 0][obs_nodes].mean(axis=1).astype(np.float32)
        saturation_phys = predicted_ps[:, 1][obs_nodes].mean(axis=1).astype(np.float32)
    pressure = normalize_max_min(pressure_phys, input_min[CH_P], input_max[CH_P])
    saturation = normalize_max_min(saturation_phys, input_min[CH_SW], input_max[CH_SW])
    bhp = normalize_max_min(well_mean(nxt, CH_BHP), input_min[CH_BHP], input_max[CH_BHP])
    if executed_iw is None:
        injection = now[:, CH_INJ][inj_nodes].sum(axis=1).astype(np.float32) / float(iw_max)
    else:
        executed = np.asarray(executed_iw, dtype=np.float32).reshape(-1)
        if executed.shape != (N_INJ,):
            raise ValueError(f"executed_iw 形状应为 {(N_INJ,)}，实际 {executed.shape}")
        injection = executed / float(iw_max)
    kx = normalize_max_min(well_mean(now, CH_KX), input_min[CH_KX], input_max[CH_KX])
    ky = normalize_max_min(well_mean(now, CH_KY), input_min[CH_KY], input_max[CH_KY])
    kz = normalize_max_min(well_mean(now, CH_KZ), input_min[CH_KZ], input_max[CH_KZ])
    observation = np.concatenate([pressure, saturation, bhp, injection, kx, ky, kz]).astype(np.float32)
    if observation.shape != (OBS_DIM,):
        raise RuntimeError(f"观测维数应为 {OBS_DIM}，实际 {observation.shape}")
    return observation


class SGNNReservoirEnv:
    """冻结 SGNN 环境。k=0 用真值压力和饱和度，之后用上一拍预测。"""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        npy_path: str | Path = DEFAULT_NPY,
        static_csv: str | Path = DEFAULT_STATIC,
        adj_csv: str | Path = DEFAULT_ADJ,
        case_ids: list[int] | np.ndarray | None = None,
        device: torch.device | None = None,
        oil_price: float = 440.286753,
        water_cost: float = 31.447625,
        injection_cost: float = 31.447625,
        reward_scale: float = 10000.0,
        dt_days: float = 30.0,
        annual_discount: float = 0.0,
        iw_max: float = IW_MAX,
        time_start: int = TIME_START,
        horizon: int = HORIZON,
        data: np.ndarray | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.oil_price = float(oil_price)
        self.water_cost = float(water_cost)
        self.injection_cost = float(injection_cost)
        self.reward_scale = float(reward_scale)
        self.dt_days = float(dt_days)
        self.annual_discount = float(annual_discount)
        self.iw_max = float(iw_max)
        self.time_start = int(time_start)
        self.horizon = int(horizon)
        if self.iw_max <= 0.0:
            raise ValueError("iw_max must be positive")
        if self.time_start < 0:
            raise ValueError('time_start must be nonnegative')
        if self.horizon < 1:
            raise ValueError("horizon must be positive")

        self.data = np.load(npy_path, mmap_mode="r") if data is None else data
        if self.data.ndim != 4 or self.data.shape[1] != N_NODE or self.data.shape[3] != N_FEAT or self.data.shape[0] < 1:
            raise ValueError(f"npy 形状应为 [N, {N_NODE}, T, {N_FEAT}]，实际 {self.data.shape}")
        if self.data.shape[2] <= self.time_start + self.horizon:
            raise ValueError("npy 时间轴盖不住 t=time_start…time_start+horizon")
        n_case = int(self.data.shape[0])
        self.case_ids = np.arange(n_case, dtype=np.int64) if case_ids is None else np.asarray(case_ids, dtype=np.int64)
        if self.case_ids.size == 0 or np.any(self.case_ids < 0) or np.any(self.case_ids >= n_case):
            raise ValueError(f"case_ids 必须落在 0…{n_case - 1}")

        self.model, normalize_info = build_frozen_sgnn(checkpoint_path, self.device)
        self.input_min = _as_float_vector(normalize_info["input_min"], N_INPUT, "input_min")
        self.input_max = _as_float_vector(normalize_info["input_max"], N_INPUT, "input_max")
        self.y_prod_min = _as_float_vector(normalize_info["y_prod_min"], 2, "y_prod_min")
        self.y_prod_max = _as_float_vector(normalize_info["y_prod_max"], 2, "y_prod_max")
        self.y_state_min = _as_float_vector(normalize_info["y_state_min"], 2, "y_state_min")
        self.y_state_max = _as_float_vector(normalize_info["y_state_max"], 2, "y_state_max")
        edge_min = _as_float_vector(normalize_info["edge_attr_min"], 4, "edge_attr_min")
        edge_max = _as_float_vector(normalize_info["edge_attr_max"], 4, "edge_attr_max")

        wells = load_well_index(static_csv)
        self.prod_nodes = wells["prod_nodes"]
        self.inj_nodes = wells["inj_nodes"]
        self.obs_nodes = wells["obs_nodes"]
        self.prod_mask = torch.from_numpy(wells["prod_mask"]).to(self.device)
        edge_index, edge_attr = load_normalized_edges(adj_csv, edge_min, edge_max)
        self.edge_index = edge_index.to(self.device)
        self.edge_attr = edge_attr.to(self.device)

        self.case_id = int(self.case_ids[0])
        self.k = 0
        self.predicted_ps: np.ndarray | None = None
        self.executed_iw: np.ndarray | None = None
        self.observation_dim = OBS_DIM
        self.action_dim = N_INJ

    def _read_pair(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        now = np.asarray(self.data[self.case_id, :, t, :], dtype=np.float32)
        nxt = np.asarray(self.data[self.case_id, :, t + 1, :], dtype=np.float32)
        return now, nxt

    def truth_field_rates(self, t_next: int) -> tuple[float, float, float]:
        """测试集在 t+1 的全场注水、产油、产水。"""
        frame = np.asarray(self.data[self.case_id, :, int(t_next), :], dtype=np.float32)
        injection = float(frame[:, CH_INJ][self.inj_nodes].sum())
        oil = float(frame[:, CH_QO][self.prod_nodes].sum())
        water = float(frame[:, CH_QW][self.prod_nodes].sum())
        return injection, oil, water

    def period_npv(self, oil: float, water: float, injection: float, step_id: int) -> float:
        """一步现金流乘 30 天和年折现，与奖励同一口径、不含 reward_scale。"""
        discount = (1.0 + self.annual_discount) ** (-(int(step_id) * self.dt_days) / 365.0)
        cash = self.oil_price * float(oil) - self.water_cost * float(water) - self.injection_cost * float(injection)
        return cash * self.dt_days * discount

    def observation(self) -> np.ndarray:
        t = self.time_start + self.k
        now, nxt = self._read_pair(t)
        return observation_from_frames(
            now, nxt, self.obs_nodes, self.inj_nodes, self.input_min, self.input_max, self.iw_max,
            predicted_ps=self.predicted_ps,
            executed_iw=self.executed_iw,
        )

    def reset(self, case_id: int | None = None) -> np.ndarray:
        if case_id is None:
            case_id = int(self.case_ids[np.random.randint(self.case_ids.size)])
        case_id = int(case_id)
        if case_id < 0 or case_id >= int(self.data.shape[0]):
            raise ValueError(f"case_id 超出 npy 范围: {case_id}")
        self.case_id = case_id
        self.k = 0
        self.predicted_ps = None
        self.executed_iw = None
        return self.observation()

    @torch.no_grad()
    def step(self, action_norm: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        if self.k >= self.horizon:
            raise RuntimeError("episode 已经结束")
        t = self.time_start + self.k
        t_next = t + 1
        action = np.clip(np.asarray(action_norm, dtype=np.float32).reshape(N_INJ), 0.0, 1.0)
        proposed = action * self.iw_max
        now, nxt = self._read_pair(t)
        if self.executed_iw is None:
            previous_iw = now[:, CH_INJ][self.inj_nodes].sum(axis=1).astype(np.float32)
        else:
            previous_iw = self.executed_iw
        lower, upper = dynamic_iw_bounds(
            previous_iw, lower=0.0, upper=self.iw_max, max_delta=MAX_IW_DELTA
        )
        layer_hist = nxt[:, CH_INJ][self.inj_nodes]
        iw = project_box_sum_upper(proposed, lower=lower, upper=upper, total_cap=TOTAL_IW_CAP)
        layer_iw = cap_layer_injection(
            allocate_layer_injection(iw, layer_hist), float(self.input_max[CH_INJ])
        )
        iw = layer_iw.sum(axis=1).astype(np.float32)
        physical = compose_physical_input(now, nxt, layer_iw, self.inj_nodes)
        normalized = normalize_max_min(physical, self.input_min, self.input_max)
        pred_prod, pred_state = self.model(
            torch.from_numpy(normalized).to(self.device),
            self.edge_attr,
            self.edge_index,
            prod_well_mask=self.prod_mask,
        )
        if tuple(pred_prod.shape) != (N_NODE, 2) or tuple(pred_state.shape) != (N_NODE, 2):
            raise RuntimeError(f"代理输出形状异常: {tuple(pred_prod.shape)} {tuple(pred_state.shape)}")
        prod_phys = (
            pred_prod.detach().float().cpu().numpy() * (self.y_prod_max - self.y_prod_min) + self.y_prod_min
        )
        state_norm = pred_state.detach().float().cpu().numpy()
        self.predicted_ps = state_norm * (self.y_state_max - self.y_state_min) + self.y_state_min
        well_prod = prod_phys[self.prod_nodes].sum(axis=1)
        qw = float(well_prod[:, 0].sum())
        qo = float(well_prod[:, 1].sum())
        iw_sum = float(iw.sum())
        discount = (1.0 + self.annual_discount) ** (-(self.k * self.dt_days) / 365.0)
        raw_reward = (
            self.oil_price * qo - self.water_cost * qw - self.injection_cost * iw_sum
        )
        reward = raw_reward * self.dt_days * discount / max(self.reward_scale, 1e-12)
        info = {
            "case_id": int(self.case_id),
            "k": int(self.k),
            "time_t": float(t),
            "time_tplus1": float(t_next),
            "iw_phys": iw.copy(),
            "layer_iw": layer_iw.copy(),
            "qo_sum": qo,
            "qw_sum": qw,
            "iw_sum": iw_sum,
            "raw_reward": float(raw_reward),
            "pred_prod_shape": tuple(pred_prod.shape),
            "pred_state_shape": tuple(pred_state.shape),
            "input_pressure": physical[:, CH_P].copy(),
        }
        self.executed_iw = iw.copy()
        self.k += 1
        done = self.k >= self.horizon
        if done:
            next_observation = np.zeros(OBS_DIM, dtype=np.float32)
        else:
            next_observation = self.observation()
        return next_observation, float(reward), bool(done), info


def verify_history_step(env: SGNNReservoirEnv | None = None) -> None:
    """用 case 0、t=20 的历史井总注水核对映射、输出形状和真值衔接。"""
    if env is None:
        env = SGNNReservoirEnv(case_ids=np.array([0], dtype=np.int64))
    observation = env.reset(0)
    if observation.shape != (OBS_DIM,) or not np.isfinite(observation).all():
        raise RuntimeError(f"初始观测异常: shape={observation.shape}")
    now, nxt = env._read_pair(TIME_START)
    layer_hist = nxt[:, CH_INJ][env.inj_nodes]
    well_total = layer_hist.sum(axis=1).astype(np.float32)
    mapped = allocate_layer_injection(well_total, layer_hist)
    if float(np.max(np.abs(mapped - layer_hist))) >= 1e-4:
        raise RuntimeError("历史井总注水映射后的层注水与 npy 通道 9 不一致")
    if float(np.max(np.abs(mapped.sum(axis=1) - well_total))) >= 1e-4:
        raise RuntimeError("映射后的层注水之和不等于井总注水")
    expected_input = compose_physical_input(now, nxt, mapped, env.inj_nodes)
    if not np.array_equal(expected_input[:, CH_P], now[:, CH_P]):
        raise RuntimeError("输入通道 11 没有使用 t 时刻的压力真值")

    next_observation, _reward, done, info = env.step(well_total / env.iw_max)
    if done or info["time_t"] != float(TIME_START) or info["time_tplus1"] != float(TIME_START + 1):
        raise RuntimeError(f"第一步时刻异常: done={done} info_t={info['time_t']}")
    if info["pred_prod_shape"] != (N_NODE, 2) or info["pred_state_shape"] != (N_NODE, 2):
        raise RuntimeError(f"输出形状异常: {info['pred_prod_shape']} {info['pred_state_shape']}")
    if float(np.max(np.abs(info["layer_iw"]))) > float(env.input_max[CH_INJ]) + 1e-3:
        raise RuntimeError("层注水超过通道 9 的训练最大值")
    previous_iw = now[:, CH_INJ][env.inj_nodes].sum(axis=1).astype(np.float32)
    if float(info["iw_sum"]) > TOTAL_IW_CAP + 1e-3:
        raise RuntimeError("第一步全场注水超过 575")
    if float(np.max(np.abs(info["iw_phys"] - previous_iw))) > MAX_IW_DELTA + 1e-3:
        raise RuntimeError("第一步单井注水变化超过 10")
    if not np.allclose(info["iw_phys"], info["layer_iw"].sum(axis=1), atol=1e-3):
        raise RuntimeError("执行的井总注水不等于缩层后的层注水之和")
    if not np.allclose(info["input_pressure"], now[:, CH_P]):
        raise RuntimeError("第一步前向使用的压力不是 npy 真值")
    if env.predicted_ps is None or env.predicted_ps.shape != (N_NODE, 2):
        raise RuntimeError("第一步之后没有保存预测压力和饱和度")
    pressure = normalize_max_min(
        env.predicted_ps[:, 0][env.obs_nodes].mean(axis=1), env.input_min[CH_P], env.input_max[CH_P]
    )
    saturation = normalize_max_min(
        env.predicted_ps[:, 1][env.obs_nodes].mean(axis=1), env.input_min[CH_SW], env.input_max[CH_SW]
    )
    expected_ps = np.concatenate([pressure, saturation]).astype(np.float32)
    if not np.allclose(next_observation[:36], expected_ps):
        raise RuntimeError("下一步观测的压力和饱和度不是上一拍预测的井平均")
    if env.executed_iw is None or not np.allclose(next_observation[54:64], info["iw_phys"] / env.iw_max):
        raise RuntimeError("下一步观测的井总注水不是本步执行的动作")

    for _ in range(HORIZON - 1):
        carried_iw = env.executed_iw.copy()
        _next_observation, _reward, done, info = env.step(np.zeros(N_INJ, dtype=np.float32))
        truth_pressure = np.asarray(env.data[0, :, int(info["time_t"]), CH_P], dtype=np.float32)
        if not np.allclose(info["input_pressure"], truth_pressure):
            raise RuntimeError(f"k={info['k']} 的输入压力不是 npy 在 t 的真值")
        if float(info["iw_sum"]) > TOTAL_IW_CAP + 1e-3:
            raise RuntimeError(f"k={info['k']} 的全场注水超过 575")
        if float(np.max(np.abs(info["iw_phys"] - carried_iw))) > MAX_IW_DELTA + 1e-3:
            raise RuntimeError(f"k={info['k']} 的单井注水变化超过 10")
        if float(np.max(info["layer_iw"])) > float(env.input_max[CH_INJ]) + 1e-3:
            raise RuntimeError(f"k={info['k']} 的层注水超过通道 9 训练最大值")
    if not done or env.k != HORIZON:
        raise RuntimeError(f"20 步后 episode 未结束: done={done} k={env.k}")
    print(
        "history check passed: "
        f"obs={OBS_DIM} action={N_INJ} "
        f"prod={info['pred_prod_shape']} state={info['pred_state_shape']}",
        flush=True,
    )

