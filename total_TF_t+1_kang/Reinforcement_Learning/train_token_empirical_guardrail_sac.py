"""Independent empirical-guardrail SAC for IW-only reservoir optimization.

This script intentionally does not modify or call the older Safe-SAC
environment.  It holds the per-case producer BHP fixed, maps ten actor
outputs directly to IW in the dataset physical range, and optionally applies
a physical per-well control-ramp constraint before the total-IW cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_TEXT = str(PROJECT_ROOT)
if PROJECT_ROOT_TEXT in sys.path:
    sys.path.remove(PROJECT_ROOT_TEXT)
sys.path.insert(0, PROJECT_ROOT_TEXT)

from empirical_guardrails import (
    GuardrailThresholds,
    bhp_regime,
    dynamic_iw_bounds,
    empirical_guardrail_penalty,
    project_box_sum_upper,
)
from train_surrogate_sac import (
    Critic,
    ReplayBuffer,
    ReservoirMemmapDataset,
    SquashedGaussianActor,
    build_sequences,
    filter_indices_by_time,
    resolve_iw_range,
    select_first_sequence_per_case,
    select_model_input,
    set_seed,
    soft_update,
)
from train_surrogate_safe_sac import derive_qw_from_qo_water_cut, load_safe_surrogate
from train_token_tac_sac import filter_sequences_by_strict_window


def _device(text: str | None) -> torch.device:
    return torch.device(text if text else ("cuda" if torch.cuda.is_available() else "cpu"))


def metadata_split_name(split: str) -> str:
    """Map user-facing validation to the preprocessor's compact `val` key."""
    if split == "validation":
        return "val"
    if split in {"train", "test", "all"}:
        return split
    raise ValueError(f"unsupported split: {split!r}")


def _physical_bhp_from_normalized(bhp_norm: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return np.asarray(bhp_norm, dtype=np.float32) * (
        float(stats["bhp_max"]) - float(stats["bhp_min"])
    ) + float(stats["bhp_min"])


def _injector_sort_key(name: str) -> tuple[str, int, str]:
    """Keep INJ1, ..., INJ10 in physical well order rather than lexical order."""
    text = str(name).strip()
    digits = "".join(character for character in text if character.isdigit())
    return ("".join(character for character in text if not character.isdigit()), int(digits or 0), text)


def load_previous_iw_from_raw(
    raw_data_dir: Path,
    case_id: int,
    source_time: float,
    n_inj: int,
) -> np.ndarray:
    """Return physical IW(source_time) for anchoring the first optimized action.

    The raw control convention stores ``Iw_t+1`` on a row labelled ``t``.
    Consequently, a surrogate transition whose source state is at time ``t``
    must use raw row ``t - 1`` as its physically executed predecessor.
    """
    source_time_int = int(round(float(source_time)))
    if not np.isclose(float(source_time), source_time_int) or source_time_int <= 0:
        raise ValueError(f"source_time must be a positive integer, got {source_time!r}")
    path = Path(raw_data_dir) / f"case{int(case_id)}_注水井.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing raw injector-control file: {path}")
    frame = pd.read_csv(path)
    required = {"Number_well", "t", "Iw_t+1"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    row_time = source_time_int - 1
    selected = frame.loc[frame["t"].astype(float) == float(row_time), ["Number_well", "Iw_t+1"]].copy()
    selected = selected.sort_values("Number_well", key=lambda series: series.map(_injector_sort_key))
    values = selected["Iw_t+1"].to_numpy(dtype=np.float32)
    if len(values) != int(n_inj) or not np.isfinite(values).all():
        raise ValueError(
            f"{path} row t={row_time} must contain {n_inj} finite injector rates; found {len(values)}"
        )
    return values


def build_regime_reference_actions(
    dataset: ReservoirMemmapDataset,
    sample_indices: Sequence[int],
    n_prod: int,
    n_inj: int,
) -> dict[str, np.ndarray]:
    """Build normalized 10-IW reference banks using train transitions only."""
    if int(n_inj) != 10:
        raise ValueError(f"Empirical guardrails require n_inj=10, got {n_inj}")
    stats = dataset.meta["stats"]
    banks: dict[str, list[np.ndarray]] = {"low": [], "high": []}
    for index in map(int, sample_indices):
        _, u, _, _ = dataset.get_numpy(index)
        u = np.asarray(u, dtype=np.float32)
        if u.shape[0] < int(n_prod) + int(n_inj):
            raise ValueError(f"transition {index} has invalid control dimension {u.shape}")
        action = u[n_prod : n_prod + n_inj]
        if not np.isfinite(action).all() or np.any(action < -1e-6) or np.any(action > 1.0 + 1e-6):
            raise ValueError(f"transition {index} has invalid normalized IW values")
        bhp_phys = _physical_bhp_from_normalized(u[:n_prod], stats)
        banks[bhp_regime(float(np.mean(bhp_phys)))].append(action.copy())
    answer: dict[str, np.ndarray] = {}
    for regime, actions in banks.items():
        if not actions:
            raise ValueError(f"no same-regime training actions are available for {regime!r} BHP")
        answer[regime] = np.stack(actions).astype(np.float32)
    return answer


class EmpiricalGuardrailReservoirEnv:
    """Frozen-surrogate IW environment with box bounds and a total upper cap."""

    def __init__(
        self,
        surrogate,
        dataset: ReservoirMemmapDataset,
        sequences: Sequence[Sequence[int]],
        model_in_channels: int,
        horizon: int,
        device: torch.device,
        reference_banks: dict[str, np.ndarray],
        thresholds: GuardrailThresholds,
        distance_weight: float,
        total_weight: float,
        oil_price: float,
        water_cost: float,
        injection_cost: float,
        reward_scale: float,
        dt_days: float,
        annual_discount: float,
        data_iw_min: float,
        data_iw_max: float,
        action_iw_min: float,
        action_iw_max: float,
        total_iw_cap: float,
        max_iw_delta: float | None,
        raw_data_dir: Path,
    ) -> None:
        self.surrogate, self.dataset = surrogate, dataset
        self.sequences = [list(map(int, seq)) for seq in sequences]
        self.model_in_channels, self.horizon, self.device = int(model_in_channels), int(horizon), device
        self.reference_banks, self.thresholds = reference_banks, thresholds
        self.distance_weight, self.total_weight = float(distance_weight), float(total_weight)
        self.oil_price, self.water_cost, self.injection_cost = map(float, (oil_price, water_cost, injection_cost))
        self.reward_scale, self.dt_days, self.annual_discount = map(float, (reward_scale, dt_days, annual_discount))
        self.data_iw_min, self.data_iw_max = float(data_iw_min), float(data_iw_max)
        self.data_iw_span = self.data_iw_max - self.data_iw_min
        self.action_iw_min, self.action_iw_max = float(action_iw_min), float(action_iw_max)
        self.action_iw_span = self.action_iw_max - self.action_iw_min
        self.total_iw_cap = float(total_iw_cap)
        self.max_iw_delta = None if max_iw_delta is None else float(max_iw_delta)
        self.raw_data_dir = Path(raw_data_dir)
        self.meta, self.stats = dataset.meta, dataset.meta["stats"]
        self.n_prod, self.n_inj = int(self.meta["n_prod"]), int(self.meta["n_inj"])
        if self.n_inj != 10:
            raise ValueError(f"Empirical guardrail SAC requires 10 injectors, got {self.n_inj}")
        if not self.data_iw_span > 0.0:
            raise ValueError("dataset physical IW range is invalid")
        if not self.action_iw_span > 0.0:
            raise ValueError("action physical IW range is invalid")
        if self.action_iw_min < self.data_iw_min - 1e-6 or self.action_iw_max > self.data_iw_max + 1e-6:
            raise ValueError("action IW range must be inside the dataset physical IW range")
        if self.total_iw_cap < self.n_inj * self.action_iw_min - 1e-6:
            raise ValueError("total IW cap is infeasible for the requested per-well lower bound")
        if self.max_iw_delta is not None and self.max_iw_delta < 0.0:
            raise ValueError("max_iw_delta must be non-negative when provided")
        if not self.sequences:
            raise ValueError("no rollout sequences available")
        for regime in ("low", "high"):
            bank = reference_banks.get(regime)
            if bank is None or np.asarray(bank).shape[0] == 0:
                raise ValueError(f"no same-regime training reference bank for {regime!r}")
        self.field_state_dim = int(self.surrogate.net.field_encoder.token_proj.out_channels)
        self.observation_dim = self.field_state_dim + self.n_inj + self.n_prod + 1
        self.sequence: list[int] | None = None
        self.current_x: np.ndarray | None = None
        self.fixed_bhp_norm: np.ndarray | None = None
        self.fixed_bhp_phys: np.ndarray | None = None
        self.previous_iw: np.ndarray | None = None
        self.step_id = 0
        self.surrogate.eval()
        for parameter in self.surrogate.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def _field_feature(self) -> np.ndarray:
        assert self.current_x is not None
        x = select_model_input(torch.from_numpy(self.current_x[None]).to(self.device), self.model_in_channels)
        tokens, _ = self.surrogate.net.field_encoder(x)
        return tokens.mean(dim=1)[0].detach().cpu().numpy().astype(np.float32)

    def _observation(self) -> np.ndarray:
        assert self.previous_iw is not None and self.fixed_bhp_norm is not None
        phase = np.asarray([self.step_id / max(self.horizon, 1)], dtype=np.float32)
        return np.concatenate([self._field_feature(), self.previous_iw, self.fixed_bhp_norm, phase]).astype(np.float32)

    def reset(self, sequence: Sequence[int] | None = None) -> np.ndarray:
        selected = sequence if sequence is not None else self.sequences[np.random.randint(len(self.sequences))]
        self.sequence = list(map(int, selected))
        if len(self.sequence) < self.horizon:
            raise ValueError(f"sequence length {len(self.sequence)} is shorter than horizon {self.horizon}")
        x, u0, _, _ = self.dataset.get_numpy(self.sequence[0])
        u0 = np.asarray(u0, dtype=np.float32)
        if u0.shape[0] < self.n_prod + self.n_inj:
            raise ValueError("invalid control vector in rollout sequence")
        initial_bhp = u0[: self.n_prod].copy()
        for index in self.sequence[: self.horizon]:
            _, u, _, _ = self.dataset.get_numpy(index)
            if not np.allclose(np.asarray(u, dtype=np.float32)[: self.n_prod], initial_bhp, atol=1e-6, rtol=0.0):
                raise ValueError("producer BHP must be fixed within an IW-only optimization episode")
        self.current_x = np.asarray(x, dtype=np.float32).copy()
        self.fixed_bhp_norm = initial_bhp
        self.fixed_bhp_phys = _physical_bhp_from_normalized(initial_bhp, self.stats)
        case_id, time_t, _ = self.meta["sample_keys"][int(self.sequence[0])]
        previous_iw_phys = load_previous_iw_from_raw(
            self.raw_data_dir, case_id=int(case_id), source_time=float(time_t), n_inj=self.n_inj
        )
        self.previous_iw = (previous_iw_phys - self.data_iw_min) / self.data_iw_span
        if np.any(self.previous_iw < -1e-6) or np.any(self.previous_iw > 1.0 + 1e-6):
            raise ValueError(
                f"case {case_id} IW({time_t:g}) is outside the surrogate data normalization range"
            )
        self.previous_iw = np.clip(self.previous_iw, 0.0, 1.0).astype(np.float32)
        self.step_id = 0
        return self._observation()

    @torch.no_grad()
    def step(self, action_norm: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        assert self.current_x is not None and self.sequence is not None
        assert self.fixed_bhp_norm is not None and self.fixed_bhp_phys is not None
        assert self.previous_iw is not None
        policy_action = np.clip(np.asarray(action_norm, dtype=np.float32).reshape(self.n_inj), 0.0, 1.0)
        previous_iw_phys = self.data_iw_min + self.data_iw_span * self.previous_iw
        if self.max_iw_delta is None:
            dynamic_lower = np.full(self.n_inj, self.action_iw_min, dtype=np.float32)
            dynamic_upper = np.full(self.n_inj, self.action_iw_max, dtype=np.float32)
        else:
            dynamic_lower, dynamic_upper = dynamic_iw_bounds(
                previous_iw_phys,
                lower=self.action_iw_min,
                upper=self.action_iw_max,
                max_delta=self.max_iw_delta,
            )
        if float(dynamic_lower.sum()) > self.total_iw_cap + 1e-6:
            raise RuntimeError(
                "ramp-constrained lower bounds exceed total_iw_cap; "
                "the initial IW or selected bounds are infeasible"
            )
        proposed_iw_phys = dynamic_lower + (dynamic_upper - dynamic_lower) * policy_action
        executed_iw_phys = project_box_sum_upper(
            proposed_iw_phys,
            lower=dynamic_lower,
            upper=dynamic_upper,
            total_cap=self.total_iw_cap,
        )
        action = (executed_iw_phys - self.data_iw_min) / self.data_iw_span
        mean_bhp = float(np.mean(self.fixed_bhp_phys))
        guardrail = empirical_guardrail_penalty(
            action,
            self.reference_banks[bhp_regime(mean_bhp)],
            mean_bhp,
            self.distance_weight,
            self.total_weight,
            self.thresholds,
            self.data_iw_min,
            self.data_iw_max,
        )
        x = select_model_input(torch.from_numpy(self.current_x[None]).to(self.device), self.model_in_channels)
        control = np.concatenate([self.fixed_bhp_norm, action], axis=0)[None]
        pred_state, pred_rates = self.surrogate(x, torch.from_numpy(control).to(self.device))
        pred_state_np = pred_state[0].detach().cpu().numpy().astype(np.float32)
        rates_norm = pred_rates[0].detach().cpu().numpy().astype(np.float32)
        qo, water_cut, qw = derive_qw_from_qo_water_cut(rates_norm, self.stats)
        discount = (1.0 + self.annual_discount) ** (-(self.step_id * self.dt_days) / 365.0)
        base_reward = (
            self.oil_price * float(qo.sum())
            - self.water_cost * float(qw.sum())
            - self.injection_cost * float(guardrail["total_iw"])
        ) * self.dt_days * discount / max(self.reward_scale, 1e-12)
        guided_reward = float(base_reward) - float(guardrail["penalty"])
        self.current_x[0], self.current_x[1] = pred_state_np[0], pred_state_np[1]
        self.previous_iw = action.copy()
        sample_index = int(self.sequence[self.step_id])
        case_id, time_t, time_tplus1 = self.meta["sample_keys"][sample_index]
        self.step_id += 1
        done = self.step_id >= self.horizon
        info: dict[str, Any] = {
            "case_id": int(case_id), "sample_index": sample_index,
            "time_t": float(time_t), "time_tplus1": float(time_tplus1),
            "policy_action_norm": policy_action.copy(), "iw_data_norm": action.copy(), "iw_phys": executed_iw_phys.copy(),
            "previous_iw_phys": previous_iw_phys.copy(), "dynamic_iw_lower": dynamic_lower.copy(),
            "dynamic_iw_upper": dynamic_upper.copy(),
            "bhp_norm": self.fixed_bhp_norm.copy(), "bhp_phys": self.fixed_bhp_phys.copy(),
            "mean_bhp_phys": mean_bhp, "base_reward": float(base_reward),
            "guided_reward": guided_reward, "discount": float(discount),
            "qo": qo, "water_cut": water_cut, "qw": qw, **guardrail,
        }
        if done:
            return np.zeros(self.observation_dim, dtype=np.float32), guided_reward, True, info
        return self._observation(), guided_reward, False, info


def _strict_sequences(args: argparse.Namespace, meta: dict, sequences: list[list[int]]) -> list[list[int]]:
    if not args.strict_time_window:
        return sequences
    keep = filter_sequences_by_strict_window(meta, sequences, args.time_min, args.time_max)
    if not keep:
        raise RuntimeError("No rollout sequences match --strict-time-window")
    return keep


def build_env(args: argparse.Namespace, device: torch.device, split: str | None = None):
    surrogate, meta, model_in_channels = load_safe_surrogate(args, device)
    dataset = ReservoirMemmapDataset(Path(args.preprocessed_dir), list(range(int(meta["n_samples"]))))
    target_split = metadata_split_name(split or args.split)
    sequences = build_sequences(meta, target_split, args.horizon, args.time_min, args.time_max)
    sequences = _strict_sequences(args, meta, sequences)
    if not sequences:
        raise RuntimeError("No available rollout sequences. Check split/time window/horizon.")
    n_prod, n_inj = int(meta["n_prod"]), int(meta["n_inj"])
    train_indices = filter_indices_by_time(meta, list(meta["split"]["train_indices"]), args.time_min, args.time_max)
    reference_banks = build_regime_reference_actions(dataset, train_indices, n_prod, n_inj)
    data_iw_min, data_iw_max = float(meta["stats"]["iw_min"]), float(meta["stats"]["iw_max"])
    action_iw_min = data_iw_min if args.action_iw_min is None else float(args.action_iw_min)
    action_iw_max = data_iw_max if args.action_iw_max is None else float(args.action_iw_max)
    raw_data_dir_value = args.raw_data_dir or meta.get("raw_data_dir")
    if not raw_data_dir_value:
        raise ValueError("raw_data_dir must be supplied because first-step IW ramp anchoring requires IW(t)")
    raw_data_dir = Path(raw_data_dir_value)
    thresholds = GuardrailThresholds(
        low_distance=args.low_distance_threshold, high_distance=args.high_distance_threshold,
        low_total=args.low_total_threshold, high_total=args.high_total_threshold,
    )
    env = EmpiricalGuardrailReservoirEnv(
        surrogate, dataset, sequences, model_in_channels, args.horizon, device, reference_banks,
        thresholds, args.distance_weight, args.total_weight, args.oil_price, args.water_cost,
        args.injection_cost, args.reward_scale, args.dt_days, args.annual_discount,
        data_iw_min, data_iw_max, action_iw_min, action_iw_max, args.total_iw_cap, args.max_iw_delta, raw_data_dir,
    )
    return env, meta, model_in_channels, data_iw_min, data_iw_max


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_payload(path: Path, actor, critic1, critic2, log_alpha, meta, args, state_dim, action_dim, step: int) -> None:
    torch.save({
        "actor": actor.state_dict(), "critic1": critic1.state_dict(), "critic2": critic2.state_dict(),
        "log_alpha": log_alpha.detach().cpu(), "meta": meta, "args": vars(args),
        "state_dim": int(state_dim), "action_dim": int(action_dim), "step": int(step),
        "empirical_guardrail_sac": True,
    }, path)


def _copy_environment_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return value.copy()
    return value


@torch.no_grad()
def evaluate_policy(env: EmpiricalGuardrailReservoirEnv, actor: SquashedGaussianActor, device: torch.device,
                    sequences: Sequence[Sequence[int]], max_episodes: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate without mutating the training rollout state held by ``env``."""
    state_names = ("sequence", "current_x", "fixed_bhp_norm", "fixed_bhp_phys", "previous_iw", "step_id")
    saved_state = {name: _copy_environment_value(getattr(env, name)) for name in state_names}
    try:
        return _evaluate_policy_impl(env, actor, device, sequences, max_episodes)
    finally:
        for name, value in saved_state.items():
            setattr(env, name, value)


def _evaluate_policy_impl(env: EmpiricalGuardrailReservoirEnv, actor: SquashedGaussianActor, device: torch.device,
                          sequences: Sequence[Sequence[int]], max_episodes: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    chosen = list(sequences[:max_episodes] if max_episodes else sequences)
    for episode, sequence in enumerate(chosen, start=1):
        state = env.reset(sequence)
        cumulative_base = cumulative_guided = cumulative_distance = cumulative_total_penalty = 0.0
        distances, totals = [], []
        for step in range(env.horizon):
            sample_index = int(sequence[step])
            _, observed_control, _, _ = env.dataset.get_numpy(sample_index)
            observed_iw = np.asarray(observed_control, dtype=np.float32)[env.n_prod : env.n_prod + env.n_inj]
            with torch.no_grad():
                action, _ = actor(torch.as_tensor(state[None], device=device), deterministic=True)
            next_state, reward, done, info = env.step(action[0].cpu().numpy())
            cumulative_base += float(info["base_reward"])
            cumulative_guided += float(reward)
            cumulative_distance += float(info["distance_penalty"])
            cumulative_total_penalty += float(info["total_penalty"])
            distances.append(float(info["distance"])); totals.append(float(info["total_iw"]))
            row: dict[str, Any] = {
                "episode": episode, "case_id": info["case_id"], "step": step + 1,
                "time_t": info["time_t"], "time_tplus1": info["time_tplus1"],
                "bhp_regime": info["regime"], "mean_bhp_phys": info["mean_bhp_phys"],
                "base_reward": info["base_reward"], "guided_reward": reward, "discount": info["discount"],
                "action_distance": info["distance"], "distance_threshold": info["distance_threshold"],
                "distance_penalty": info["distance_penalty"], "total_iw": info["total_iw"],
                "total_threshold": info["total_threshold"], "total_penalty": info["total_penalty"],
                "qo_total": float(np.sum(info["qo"])), "qw_total": float(np.sum(info["qw"])),
            }
            for k in range(env.n_inj):
                row[f"observed_iw_{k + 1}"] = float(env.data_iw_min + env.data_iw_span * observed_iw[k])
                row[f"optimized_iw_{k + 1}"] = float(info["iw_phys"][k])
            rows.append(row)
            state = next_state
            if done:
                break
        summaries.append({
            "episode": episode, "case_id": rows[-1]["case_id"],
            "base_discounted_npv": cumulative_base, "guided_discounted_return": cumulative_guided,
            "distance_penalty_sum": cumulative_distance, "total_penalty_sum": cumulative_total_penalty,
            "mean_action_distance": float(np.mean(distances)), "p95_action_distance": float(np.percentile(distances, 95)),
            "mean_total_iw": float(np.mean(totals)), "p95_total_iw": float(np.percentile(totals, 95)),
        })
    return rows, summaries


def write_iw_comparison_plots(rows: list[dict[str, Any]], output_dir: Path, n_inj: int) -> list[Path]:
    """Write one raw-versus-optimized physical-IW figure per case and injector."""
    if not rows:
        raise ValueError("cannot plot an empty evaluation rollout")
    paths: list[Path] = []
    by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if "case_id" not in row or "time_tplus1" not in row:
            raise ValueError("each plot row must contain case_id and time_tplus1")
        by_case[int(row["case_id"])].append(row)
    for case_id, case_rows in sorted(by_case.items()):
        case_rows.sort(key=lambda row: (float(row["time_tplus1"]), int(row.get("step", 0))))
        case_dir = output_dir / f"case{case_id}"
        case_dir.mkdir(parents=True, exist_ok=True)
        xs = [float(row["time_tplus1"]) for row in case_rows]
        for k in range(1, int(n_inj) + 1):
            observed_key, optimized_key = f"observed_iw_{k}", f"optimized_iw_{k}"
            if any(observed_key not in row or optimized_key not in row for row in case_rows):
                raise ValueError(f"missing {observed_key} or {optimized_key} for case {case_id}")
            fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
            axis.plot(xs, [float(row[observed_key]) for row in case_rows], marker="o", label="Observed IW")
            axis.plot(xs, [float(row[optimized_key]) for row in case_rows], marker="s", label="Optimized IW")
            axis.set_ylim(0.0, 70.0); axis.set_xlabel("Control step t+1"); axis.set_ylabel("IW (m³/d)")
            axis.set_title(f"Case {case_id} — INJ{k}"); axis.grid(True, alpha=0.3); axis.legend()
            path = case_dir / f"IW_{k}_observed_vs_optimized.png"
            fig.savefig(path, dpi=160); plt.close(fig); paths.append(path)
    return paths


def _common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--checkpoint", required=True, help="Frozen BHP-aware surrogate checkpoint.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-in-channels", type=int, default=None)
    parser.add_argument("--token-dim", type=int, default=256); parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-downsamples", type=int, default=3); parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--device", default=None); parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="train")
    parser.add_argument("--time-min", type=float, default=None); parser.add_argument("--time-max", type=float, default=None)
    parser.add_argument("--strict-time-window", action="store_true"); parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--raw-data-dir", default=None, help="Raw case CSV directory; defaults to meta.json raw_data_dir.")
    parser.add_argument("--action-iw-min", type=float, default=None, help="Physical lower bound for every optimized IW; defaults to dataset minimum.")
    parser.add_argument("--action-iw-max", type=float, default=None, help="Physical upper bound for every optimized IW; defaults to dataset maximum.")
    parser.add_argument("--total-iw-cap", type=float, default=500.0, help="Hard physical upper bound on the sum of ten executed IWs.")
    parser.add_argument("--max-iw-delta", type=float, default=None, help="Optional hard per-injector physical IW change limit per control step.")
    parser.add_argument("--oil-price", type=float, default=440.286753); parser.add_argument("--water-cost", type=float, default=31.447625)
    parser.add_argument("--injection-cost", type=float, default=31.447625); parser.add_argument("--reward-scale", type=float, default=10000.0)
    parser.add_argument("--dt-days", type=float, default=30.0); parser.add_argument("--annual-discount", type=float, default=0.0)
    parser.add_argument("--low-distance-threshold", type=float, default=0.17303355)
    parser.add_argument("--high-distance-threshold", type=float, default=0.18999777)
    parser.add_argument("--low-total-threshold", type=float, default=497.48048)
    parser.add_argument("--high-total-threshold", type=float, default=450.76915)
    parser.add_argument("--distance-weight", type=float, default=0.0)
    parser.add_argument("--total-weight", type=float, default=0.0)


def _validation_sequences(args: argparse.Namespace, meta: dict) -> list[list[int]]:
    sequences = build_sequences(meta, metadata_split_name("validation"), args.horizon, args.time_min, args.time_max)
    sequences = _strict_sequences(args, meta, sequences)
    return select_first_sequence_per_case(meta, sequences)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed); device = _device(args.device); out_dir = Path(args.run_dir)
    if out_dir.exists():
        raise FileExistsError(f"run directory already exists: {out_dir}; choose a new --run-dir")
    out_dir.mkdir(parents=True)
    env, meta, model_in_channels, data_iw_min, data_iw_max = build_env(args, device, "train")
    if args.smoke_steps > 0:
        state = env.reset(env.sequences[0])
        for _ in range(min(args.smoke_steps, args.horizon)):
            state, reward, done, info = env.step(np.random.rand(env.n_inj).astype(np.float32))
            if not np.isfinite(reward) or not np.isfinite(float(info["penalty"])):
                raise RuntimeError("non-finite smoke reward")
            if np.any(np.asarray(info["iw_phys"]) < env.action_iw_min) or np.any(np.asarray(info["iw_phys"]) > env.action_iw_max):
                raise RuntimeError("smoke action violated physical IW bounds")
            if float(np.sum(info["iw_phys"])) > env.total_iw_cap + 1e-5:
                raise RuntimeError("smoke action violated total IW cap")
            if env.max_iw_delta is not None and np.any(np.abs(np.asarray(info["iw_phys"]) - np.asarray(info["previous_iw_phys"])) > env.max_iw_delta + 1e-5):
                raise RuntimeError("smoke action violated per-well IW ramp bound")
            if done: break
        print(json.dumps({"smoke_steps": args.smoke_steps, "status": "ok"}), flush=True); return
    state_dim, action_dim = env.observation_dim, env.n_inj
    metadata = {
        "preprocessed_dir": str(Path(args.preprocessed_dir).resolve()), "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint), "args": vars(args), "model_in_channels": model_in_channels,
        "state_dim": state_dim, "n_prod": env.n_prod, "n_inj": env.n_inj,
        "data_iw_min": data_iw_min, "data_iw_max": data_iw_max,
        "action_iw_min": env.action_iw_min, "action_iw_max": env.action_iw_max,
        "total_iw_cap": env.total_iw_cap,
        "max_iw_delta": env.max_iw_delta,
        "guardrail_mode": "operational_box_sac" if args.distance_weight == 0 and args.total_weight == 0 else "empirical_guardrail",
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    actor = SquashedGaussianActor(state_dim, action_dim, args.hidden_dim).to(device)
    critic1, critic2 = Critic(state_dim, action_dim, args.hidden_dim).to(device), Critic(state_dim, action_dim, args.hidden_dim).to(device)
    target1, target2 = Critic(state_dim, action_dim, args.hidden_dim).to(device), Critic(state_dim, action_dim, args.hidden_dim).to(device)
    target1.load_state_dict(critic1.state_dict()); target2.load_state_dict(critic2.state_dict())
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=args.critic_lr)
    log_alpha = torch.tensor(math.log(args.alpha), device=device, requires_grad=True); alpha_opt = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
    target_entropy = -float(action_dim) if args.target_entropy is None else float(args.target_entropy)
    replay = ReplayBuffer(state_dim, action_dim, args.replay_size); validation_sequences = _validation_sequences(args, meta)
    if args.validation_max_episodes:
        validation_sequences = validation_sequences[: int(args.validation_max_episodes)]
    state, episode, ep_base, ep_guided, ep_dp, ep_tp = env.reset(), 1, 0.0, 0.0, 0.0, 0.0
    history: list[dict[str, Any]] = []; validation_history: list[dict[str, Any]] = []
    best_validation_base = -float("inf"); started = time.time()
    for step in range(1, args.total_steps + 1):
        if step <= args.start_steps: action = np.random.rand(action_dim).astype(np.float32)
        else:
            with torch.no_grad(): action, _ = actor(torch.as_tensor(state[None], device=device), deterministic=False)
            action = action[0].cpu().numpy().astype(np.float32)
        next_state, reward, done, info = env.step(action); replay.add(state, action, reward, next_state, float(done))
        state = next_state; ep_base += float(info["base_reward"]); ep_guided += reward; ep_dp += float(info["distance_penalty"]); ep_tp += float(info["total_penalty"])
        critic_loss = actor_loss = float("nan")
        if replay.size >= args.batch_size and step >= args.update_after:
            for _ in range(args.update_every):
                batch = replay.sample(args.batch_size, device)
                with torch.no_grad():
                    next_action, next_logp = actor(batch["next_state"], deterministic=False)
                    q_next = torch.minimum(target1(batch["next_state"], next_action), target2(batch["next_state"], next_action))
                    backup = batch["reward"].reshape(-1, 1) + args.gamma * (1.0 - batch["done"].reshape(-1, 1)) * (q_next - log_alpha.exp().detach() * next_logp.reshape(-1, 1))
                critic_loss_t = F.mse_loss(critic1(batch["state"], batch["action"]), backup) + F.mse_loss(critic2(batch["state"], batch["action"]), backup)
                critic_opt.zero_grad(set_to_none=True); critic_loss_t.backward(); torch.nn.utils.clip_grad_norm_(list(critic1.parameters()) + list(critic2.parameters()), args.grad_clip_norm); critic_opt.step()
                for p in list(critic1.parameters()) + list(critic2.parameters()): p.requires_grad_(False)
                new_action, logp = actor(batch["state"], deterministic=False); q_pi = torch.minimum(critic1(batch["state"], new_action), critic2(batch["state"], new_action))
                actor_loss_t = (log_alpha.exp().detach() * logp.reshape(-1) - q_pi.reshape(-1)).mean()
                actor_opt.zero_grad(set_to_none=True); actor_loss_t.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip_norm); actor_opt.step()
                for p in list(critic1.parameters()) + list(critic2.parameters()): p.requires_grad_(True)
                alpha_loss = -(log_alpha * (logp.detach().reshape(-1) + target_entropy)).mean(); alpha_opt.zero_grad(set_to_none=True); alpha_loss.backward(); alpha_opt.step()
                soft_update(target1, critic1, args.tau); soft_update(target2, critic2, args.tau)
                critic_loss, actor_loss = float(critic_loss_t.item()), float(actor_loss_t.item())
        if done:
            history.append({"episode": episode, "global_step": step, "case_id": info["case_id"], "base_npv_return": ep_base, "guided_return": ep_guided, "distance_penalty_return": ep_dp, "total_penalty_return": ep_tp, "critic_loss": critic_loss, "actor_loss": actor_loss, "elapsed_seconds": time.time() - started})
            episode += 1; state, ep_base, ep_guided, ep_dp, ep_tp = env.reset(), 0.0, 0.0, 0.0, 0.0
        if step % args.log_every == 0:
            print(json.dumps({"step": step, "episodes": episode - 1, "replay": replay.size, "alpha": float(log_alpha.exp().item())}, ensure_ascii=False), flush=True)
        if step % args.save_every == 0 or step == args.total_steps:
            _save_payload(out_dir / "last_empirical_guardrail_sac_actor.pt", actor, critic1, critic2, log_alpha, meta, args, state_dim, action_dim, step)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")
            _, summaries = evaluate_policy(env, actor, device, validation_sequences)
            validation_base = float(np.mean([row["base_discounted_npv"] for row in summaries]))
            validation_history.append({"global_step": step, "mean_base_npv": validation_base, "n_cases": len(summaries)})
            pd.DataFrame(validation_history).to_csv(out_dir / "validation_history.csv", index=False, encoding="utf-8-sig")
            if validation_base > best_validation_base:
                best_validation_base = validation_base
                _save_payload(out_dir / "best_empirical_guardrail_sac_actor.pt", actor, critic1, critic2, log_alpha, meta, args, state_dim, action_dim, step)
                (out_dir / "best_validation.json").write_text(json.dumps({"step": step, "mean_base_npv": validation_base, "summaries": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    device = _device(args.device); env, meta, _, _, _ = build_env(args, device, args.split)
    sequences = select_first_sequence_per_case(meta, env.sequences)
    if args.max_episodes: sequences = sequences[:args.max_episodes]
    checkpoint = torch.load(args.actor_checkpoint, map_location=device, weights_only=False)
    actor = SquashedGaussianActor(int(checkpoint["state_dim"]), int(checkpoint["action_dim"]), int(checkpoint["args"].get("hidden_dim", args.hidden_dim))).to(device)
    actor.load_state_dict(checkpoint["actor"]); actor.eval()
    eval_dir = Path(args.run_dir) / f"eval_{args.split}_h{args.horizon}"
    if eval_dir.exists(): raise FileExistsError(f"evaluation directory already exists: {eval_dir}")
    eval_dir.mkdir(parents=True)
    rows, summaries = evaluate_policy(env, actor, device, sequences)
    pd.DataFrame(rows).to_csv(eval_dir / "guardrail_sac_eval_rollout.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(eval_dir / "guardrail_sac_eval_summary.csv", index=False, encoding="utf-8-sig")
    paths = write_iw_comparison_plots(rows, eval_dir / "iw_plots_by_case", env.n_inj)
    print(json.dumps({"evaluation_dir": str(eval_dir), "rollout_rows": len(rows), "iw_plots": len(paths)}, ensure_ascii=False), flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train"); _common_args(train_parser)
    train_parser.add_argument("--total-steps", type=int, default=50000); train_parser.add_argument("--start-steps", type=int, default=1000)
    train_parser.add_argument("--update-after", type=int, default=1000); train_parser.add_argument("--update-every", type=int, default=1)
    train_parser.add_argument("--batch-size", type=int, default=256); train_parser.add_argument("--replay-size", type=int, default=200000)
    train_parser.add_argument("--hidden-dim", type=int, default=256); train_parser.add_argument("--actor-lr", type=float, default=3e-4); train_parser.add_argument("--critic-lr", type=float, default=3e-4)
    train_parser.add_argument("--alpha-lr", type=float, default=3e-4); train_parser.add_argument("--alpha", type=float, default=0.2); train_parser.add_argument("--target-entropy", type=float, default=None)
    train_parser.add_argument("--gamma", type=float, default=1.0, help="Set to 1 because step rewards already contain economic discounting."); train_parser.add_argument("--tau", type=float, default=0.005); train_parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    train_parser.add_argument("--seed", type=int, default=42); train_parser.add_argument("--log-every", type=int, default=500); train_parser.add_argument("--save-every", type=int, default=5000); train_parser.add_argument("--smoke-steps", type=int, default=0)
    train_parser.add_argument("--validation-max-episodes", type=int, default=0, help="0 evaluates all validation cases; use a positive limit only for smoke runs.")
    eval_parser = sub.add_parser("eval"); _common_args(eval_parser)
    eval_parser.add_argument("--actor-checkpoint", required=True); eval_parser.add_argument("--hidden-dim", type=int, default=256); eval_parser.add_argument("--max-episodes", type=int, default=0)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.command == "train": train(args)
    else: evaluate(args)


if __name__ == "__main__":
    main()
