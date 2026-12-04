"""Safe, support-aware surrogate environment for IW-only SAC optimization.

This module intentionally leaves the original TAC environment unchanged.  It
adds a stateful IW observation, hard control projection, and a train-support
penalty around the frozen reservoir surrogate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


# Running a script from TAC otherwise resolves the legacy TAC/models package
# before the project-root models package that contains the BHP-aware wrapper.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_TEXT = str(PROJECT_ROOT)
if PROJECT_ROOT_TEXT in sys.path:
    sys.path.remove(PROJECT_ROOT_TEXT)
sys.path.insert(0, PROJECT_ROOT_TEXT)

from train_surrogate_sac import (
    ReservoirMemmapDataset,
    build_sequences,
    denorm_np,
    filter_indices_by_time,
    load_checkpoint,
    resolve_iw_range,
    select_model_input,
)

try:
    from models_xyz.sparse_well_control_dual_output import SparseWellControlTokenNetFromU
except ModuleNotFoundError:
    from models.sparse_well_control_dual_output import SparseWellControlTokenNetFromU


def project_box_simplex(
    values: np.ndarray,
    target_sum: float,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    atol: float = 1e-7,
) -> np.ndarray:
    """Project values onto {x | lower <= x <= upper, sum(x) = target_sum}."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    lower = np.asarray(lower, dtype=np.float32).reshape(-1)
    upper = np.asarray(upper, dtype=np.float32).reshape(-1)
    if values.size == 0:
        raise ValueError("cannot project an empty action")
    if lower.shape != values.shape or upper.shape != values.shape or np.any(lower > upper):
        raise ValueError("invalid projection bounds")
    minimum, maximum = float(lower.sum()), float(upper.sum())
    if not minimum - atol <= float(target_sum) <= maximum + atol:
        raise ValueError(f"infeasible normalized total {target_sum}; expected [{minimum}, {maximum}]")
    target = float(np.clip(target_sum, minimum, maximum))
    if abs(target - minimum) <= atol:
        return lower.copy()
    if abs(target - maximum) <= atol:
        return upper.copy()
    lo = float((values - upper).min())
    hi = float((values - lower).max())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        total = float(np.clip(values - mid, lower, upper).sum())
        if total > target:
            lo = mid
        else:
            hi = mid
    result = np.clip(values - 0.5 * (lo + hi), lower, upper)
    # One residual correction avoids visible floating-point total errors in logs.
    residual = target - float(result.sum())
    if abs(residual) > atol:
        free = np.flatnonzero((result > lower + atol) & (result < upper - atol))
        if free.size:
            result[free] += residual / float(free.size)
            result = np.clip(result, lower, upper)
    return result.astype(np.float32, copy=False)


def project_capped_simplex(values: np.ndarray, target_sum: float, *, atol: float = 1e-7) -> np.ndarray:
    """Project values onto {x | 0 <= x_i <= 1, sum(x) = target_sum}."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    return project_box_simplex(values, target_sum, np.zeros_like(values), np.ones_like(values), atol=atol)


def bounded_increment_action(
    raw_action: np.ndarray,
    previous_iw: np.ndarray,
    max_delta_norm: float,
    target_sum_norm: float,
) -> np.ndarray:
    """Map raw SAC [0,1] output to a bounded proposal then enforce total IW."""
    raw = np.asarray(raw_action, dtype=np.float32).reshape(-1)
    previous = np.asarray(previous_iw, dtype=np.float32).reshape(-1)
    if raw.shape != previous.shape:
        raise ValueError(f"raw/previous action shapes differ: {raw.shape} vs {previous.shape}")
    if max_delta_norm < 0.0:
        raise ValueError("max_delta_norm must be non-negative")
    delta = (np.clip(raw, 0.0, 1.0) * 2.0 - 1.0) * float(max_delta_norm)
    lower = np.clip(previous - float(max_delta_norm), 0.0, 1.0)
    upper = np.clip(previous + float(max_delta_norm), 0.0, 1.0)
    proposal = np.clip(previous + delta, lower, upper)
    return project_box_simplex(proposal, target_sum_norm, lower, upper)


def derive_qw_from_qo_water_cut(
    rates_norm: np.ndarray,
    stats: dict,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert normalized [Qo, water-cut] predictions to physical Qo, WC and Qw."""
    rates = np.asarray(rates_norm, dtype=np.float32)
    if rates.ndim != 2 or rates.shape[1] != 2:
        raise ValueError(f"expected normalized [n_prod, 2] rates, got {rates.shape}")
    qo = denorm_np(rates[:, 0], stats["qo_min"], stats["qo_max"])
    water_cut = denorm_np(rates[:, 1], stats["wr_min"], stats["wr_max"])
    water_cut = np.clip(water_cut, 0.0, 1.0 - float(eps))
    qw = qo * water_cut / np.maximum(1.0 - water_cut, float(eps))
    return (
        np.asarray(qo, dtype=np.float32),
        np.asarray(water_cut, dtype=np.float32),
        np.asarray(qw, dtype=np.float32),
    )


def load_safe_surrogate(args: argparse.Namespace, device: torch.device):
    """Load a checkpoint while retaining the BHP-input configuration."""
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    meta = ckpt["meta"]
    ckpt_args = ckpt.get("args", {})
    model_in_channels = int(args.model_in_channels or ckpt_args.get("model_in_channels", 3))
    variant = str(ckpt.get("model_variant", ckpt_args.get("model_variant", "base"))).lower()
    model = SparseWellControlTokenNetFromU(
        meta=meta,
        field_in_channels=model_in_channels,
        posw_out_channels=meta["state_channels"],
        token_dim=int(ckpt_args.get("token_dim", args.token_dim)),
        base_channels=int(ckpt_args.get("base_channels", args.base_channels)),
        num_downsamples=int(ckpt_args.get("num_downsamples", args.num_downsamples)),
        num_heads=int(ckpt_args.get("num_heads", args.num_heads)),
        dropout=float(ckpt_args.get("dropout", 0.0)),
        use_prod_bhp=variant == "bhp",
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, meta, model_in_channels


class SafeSurrogateReservoirEnv:
    """Frozen-surrogate rollout environment with executable IW controls."""

    def __init__(
        self,
        surrogate,
        dataset: ReservoirMemmapDataset,
        sequences: list[list[int]],
        train_indices: Sequence[int],
        model_in_channels: int,
        horizon: int,
        device: torch.device,
        oil_price: float,
        water_cost: float,
        injection_cost: float,
        reward_scale: float,
        dt_days: float,
        annual_discount: float,
        iw_min: float,
        iw_max: float,
        max_iw_delta: float,
        support_weight: float,
        support_threshold: float,
        support_k: int,
    ) -> None:
        self.surrogate, self.dataset, self.sequences = surrogate, dataset, sequences
        self.model_in_channels, self.horizon, self.device = int(model_in_channels), int(horizon), device
        self.oil_price, self.water_cost, self.injection_cost = map(float, (oil_price, water_cost, injection_cost))
        self.reward_scale, self.dt_days, self.annual_discount = map(float, (reward_scale, dt_days, annual_discount))
        self.iw_min, self.iw_max = float(iw_min), float(iw_max)
        self.iw_span = self.iw_max - self.iw_min
        self.max_delta_norm = float(max_iw_delta) / self.iw_span
        self.support_weight, self.support_threshold, self.support_k = float(support_weight), float(support_threshold), int(support_k)
        if not 0.0 <= self.max_delta_norm <= 1.0:
            raise ValueError("--max-iw-delta must lie within the physical IW range")
        if self.support_k <= 0:
            raise ValueError("--support-k must be positive")
        self.meta, self.stats = dataset.meta, dataset.meta["stats"]
        self.n_prod, self.n_inj = int(self.meta["n_prod"]), int(self.meta["n_inj"])
        self.field_state_dim = int(self.surrogate.net.field_encoder.token_proj.out_channels)
        self.observation_dim = self.field_state_dim + self.n_inj + self.n_prod + 2
        self.x_all: np.ndarray | None = None
        self.sequence: list[int] | None = None
        self.previous_iw: np.ndarray | None = None
        self.episode_target_sum_norm: float | None = None
        self.episode_target_total_phys: float | None = None
        self.step_id = 0
        self.support_features: np.ndarray | None = None
        self.support_actions: np.ndarray | None = None
        if self.support_weight > 0.0:
            self.build_support_bank(train_indices)

    @torch.no_grad()
    def encode_field(self, x_all: np.ndarray) -> np.ndarray:
        x = select_model_input(torch.from_numpy(x_all[None]).to(self.device), self.model_in_channels)
        tokens, _ = self.surrogate.net.field_encoder(x)
        return tokens.mean(dim=1)[0].detach().cpu().numpy().astype(np.float32)

    @staticmethod
    def _unit_feature(field: np.ndarray, bhp: np.ndarray) -> np.ndarray:
        norm = max(float(np.linalg.norm(field)), 1e-8)
        return np.concatenate([field / norm, bhp], axis=0).astype(np.float32)

    def build_support_bank(self, train_indices: Sequence[int]) -> None:
        features, actions = [], []
        with torch.no_grad():
            for index in map(int, train_indices):
                x, u, _, _ = self.dataset.get_numpy(index)
                field = self.encode_field(np.asarray(x, dtype=np.float32))
                bhp = np.asarray(u[: self.n_prod], dtype=np.float32)
                features.append(self._unit_feature(field, bhp))
                actions.append(np.asarray(u[self.n_prod : self.n_prod + self.n_inj], dtype=np.float32))
        if not features:
            raise RuntimeError("Safe-SAC support bank has no training transitions")
        self.support_features = np.stack(features).astype(np.float32)
        self.support_actions = np.stack(actions).astype(np.float32)

    def _set_episode_iw_target(self) -> None:
        """Fix total injection to the initial feasible control for one rollout episode."""
        assert self.previous_iw is not None
        self.episode_target_sum_norm = float(np.sum(self.previous_iw))
        self.episode_target_total_phys = float(
            np.sum(self.iw_min + self.previous_iw * self.iw_span)
        )

    def _current_bhp(self) -> np.ndarray:
        """Return prescribed producer BHP(t+1) aligned with the current transition."""
        assert self.sequence is not None
        _, u, _, _ = self.dataset.get_numpy(int(self.sequence[self.step_id]))
        return np.asarray(u[: self.n_prod], dtype=np.float32)

    def encode_observation(self) -> np.ndarray:
        assert self.x_all is not None and self.previous_iw is not None
        assert self.episode_target_total_phys is not None
        field = self.encode_field(self.x_all)
        bhp = self._current_bhp()
        phase = np.array([self.step_id / max(self.horizon, 1)], dtype=np.float32)
        target_feature = np.array([self.episode_target_total_phys / (self.n_inj * self.iw_max)], dtype=np.float32)
        return np.concatenate([field, self.previous_iw, bhp, phase, target_feature]).astype(np.float32)

    def reset(self, seq: Sequence[int] | None = None) -> np.ndarray:
        self.sequence = list(map(int, seq if seq is not None else self.sequences[np.random.randint(len(self.sequences))]))
        if len(self.sequence) < self.horizon:
            raise RuntimeError("selected Safe-SAC sequence is shorter than horizon")
        x, u, _, _ = self.dataset.get_numpy(self.sequence[0])
        self.x_all = np.asarray(x, dtype=np.float32).copy()
        self.previous_iw = np.asarray(u[self.n_prod : self.n_prod + self.n_inj], dtype=np.float32).copy()
        self.step_id = 0
        self._set_episode_iw_target()
        return self.encode_observation()

    def control_support_distance(self, executed_iw: np.ndarray) -> float:
        if self.support_weight <= 0.0:
            return 0.0
        assert self.x_all is not None
        assert self.support_features is not None and self.support_actions is not None
        query = self._unit_feature(self.encode_field(self.x_all), self._current_bhp())
        distances = np.sum((self.support_features - query[None]) ** 2, axis=1)
        k = min(self.support_k, distances.size)
        nearest = np.argpartition(distances, k - 1)[:k]
        action_distances = np.linalg.norm(self.support_actions[nearest] - executed_iw[None], axis=1)
        return float(np.mean(action_distances))

    @torch.no_grad()
    def step(self, raw_action: np.ndarray):
        assert self.x_all is not None and self.previous_iw is not None
        assert self.episode_target_sum_norm is not None and self.episode_target_total_phys is not None
        raw = np.asarray(raw_action, dtype=np.float32).reshape(self.n_inj)
        executed = bounded_increment_action(raw, self.previous_iw, self.max_delta_norm, self.episode_target_sum_norm)
        support_distance = self.control_support_distance(executed)
        support_penalty = self.support_weight * max(0.0, support_distance - self.support_threshold) ** 2

        x = select_model_input(torch.from_numpy(self.x_all[None]).to(self.device), self.model_in_channels)
        iw = torch.from_numpy(executed[None]).to(self.device)
        if hasattr(self.surrogate, "forward_iw") and not bool(getattr(self.surrogate, "use_prod_bhp", False)):
            pred_state, pred_rates = self.surrogate.forward_iw(x, iw)
        else:
            u = np.zeros((1, self.n_prod + self.n_inj), dtype=np.float32)
            u[0, : self.n_prod] = self._current_bhp()
            u[0, self.n_prod :] = executed
            pred_state, pred_rates = self.surrogate(x, torch.from_numpy(u).to(self.device))
        pred_state_np = pred_state[0].detach().cpu().numpy().astype(np.float32)
        rates = pred_rates[0].detach().cpu().numpy().astype(np.float32)
        qo, _, qw = derive_qw_from_qo_water_cut(rates, self.stats)
        executed_phys = self.iw_min + executed * self.iw_span
        discount = (1.0 + self.annual_discount) ** (-(self.step_id * self.dt_days) / 365.0)
        raw_reward = (self.oil_price * float(qo.sum()) - self.water_cost * float(qw.sum()) - self.injection_cost * float(executed_phys.sum()))
        raw_reward = raw_reward * self.dt_days * discount / max(self.reward_scale, 1e-12)
        safe_reward = raw_reward - support_penalty
        max_change_phys = float(np.max(np.abs(executed - self.previous_iw)) * self.iw_span)
        self.x_all[0], self.x_all[1] = pred_state_np[0], pred_state_np[1]
        self.previous_iw = executed
        self.step_id += 1
        done = self.step_id >= self.horizon
        info = {
            "raw_action": raw.copy(), "executed_iw_norm": executed.copy(), "executed_iw_phys": executed_phys.copy(),
            "target_total_iw_phys": self.episode_target_total_phys, "actual_total_iw_phys": float(executed_phys.sum()),
            "total_iw_error_phys": float(executed_phys.sum() - self.episode_target_total_phys), "max_iw_change_phys": max_change_phys,
            "support_distance": support_distance, "support_penalty": float(support_penalty),
            "raw_reward": float(raw_reward), "safe_reward": float(safe_reward), "qo_sum": float(qo.sum()), "qw_sum": float(qw.sum()),
        }
        if done:
            # The SAC loop discards next_state on terminal transitions.  Do not
            # request BHP for a transition outside the selected sequence.
            return np.zeros(self.observation_dim, dtype=np.float32), float(safe_reward), True, info
        return self.encode_observation(), float(safe_reward), bool(done), info


def build_safe_env(args: argparse.Namespace, device: torch.device):
    surrogate, meta, model_in_channels = load_safe_surrogate(args, device)
    dataset = ReservoirMemmapDataset(Path(args.preprocessed_dir), list(range(int(meta["n_samples"]))))
    sequences = build_sequences(meta, args.split, args.horizon, args.time_min, args.time_max)
    if not sequences:
        raise RuntimeError("No available Safe-SAC rollout sequences")
    train_indices = filter_indices_by_time(meta, list(meta["split"]["train_indices"]), args.time_min, args.time_max)
    iw_min, iw_max = resolve_iw_range(args, meta)
    env = SafeSurrogateReservoirEnv(surrogate, dataset, sequences, train_indices, model_in_channels, args.horizon, device,
        args.oil_price, args.water_cost, args.injection_cost, args.reward_scale, args.dt_days, args.annual_discount,
        iw_min, iw_max, args.max_iw_delta, args.support_weight, args.support_threshold, args.support_k)
    return env, surrogate, meta, model_in_channels, sequences, iw_min, iw_max
