"""Train SAC injection policy with the tokenized dual-output surrogate."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from train_sparse_token_dual_output_xyz_rollout import (
    ReservoirMemmapDataset,
    build_unroll_sequences,
    filter_indices_by_time,
    load_checkpoint,
    select_model_input,
)

try:
    from models_xyz.sparse_well_control_dual_output import SparseWellControlTokenNetFromU
except ModuleNotFoundError:
    from models.sparse_well_control_dual_output import SparseWellControlTokenNetFromU


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def denorm_np(x: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    return np.asarray(x, dtype=np.float32) * (float(vmax) - float(vmin)) + float(vmin)


def mlp(sizes: Sequence[int], activation=nn.ReLU, output_activation=nn.Identity) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(int(sizes[i]), int(sizes[i + 1])), act()]
    return nn.Sequential(*layers)


class ReplayBuffer:
    """Replay buffer for SAC."""

    def __init__(self, state_dim: int, action_dim: int, capacity: int) -> None:
        self.capacity = int(capacity)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done) -> None:
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, Tensor]:
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return {
            "state": torch.as_tensor(self.state[idx], device=device),
            "action": torch.as_tensor(self.action[idx], device=device),
            "reward": torch.as_tensor(self.reward[idx], device=device),
            "next_state": torch.as_tensor(self.next_state[idx], device=device),
            "done": torch.as_tensor(self.done[idx], device=device),
        }


class SquashedGaussianActor(nn.Module):
    """Map reservoir latent state to normalized injection rates in [0, 1]."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = mlp([state_dim, hidden_dim, hidden_dim], nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor | None]:
        h = self.net(state)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-20.0, 2.0)
        std = torch.exp(log_std)

        if deterministic:
            raw_action = mu
        else:
            raw_action = torch.distributions.Normal(mu, std).rsample()

        tanh_action = torch.tanh(raw_action)
        action = 0.5 * (tanh_action + 1.0)

        if deterministic:
            return action, None

        normal = torch.distributions.Normal(mu, std)
        log_prob = normal.log_prob(raw_action)
        log_prob -= torch.log(1.0 - tanh_action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob


class Critic(nn.Module):
    """Q-value network for SAC."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.q = mlp([state_dim + action_dim, hidden_dim, hidden_dim, 1], nn.ReLU)

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return self.q(torch.cat([state, action], dim=-1))


class SurrogateReservoirEnv:
    """RL environment backed by the frozen surrogate model."""

    def __init__(
        self,
        surrogate: SparseWellControlTokenNetFromU,
        dataset: ReservoirMemmapDataset,
        sequences: list[list[int]],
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
    ) -> None:
        self.surrogate = surrogate
        self.dataset = dataset
        self.sequences = sequences
        self.model_in_channels = int(model_in_channels)
        self.horizon = int(horizon)
        self.device = device
        self.oil_price = float(oil_price)
        self.water_cost = float(water_cost)
        self.injection_cost = float(injection_cost)
        self.reward_scale = float(reward_scale)
        self.dt_days = float(dt_days)
        self.annual_discount = float(annual_discount)
        self.iw_min = float(iw_min)
        self.iw_max = float(iw_max)

        self.meta = dataset.meta
        self.stats = self.meta["stats"]
        self.n_prod = int(self.meta["n_prod"])
        self.n_inj = int(self.meta["n_inj"])

        self.x_all: np.ndarray | None = None
        self.step_id = 0

    @torch.no_grad()
    def encode_state(self) -> np.ndarray:
        assert self.x_all is not None
        x_all = torch.from_numpy(self.x_all[None]).to(self.device)
        x = select_model_input(x_all, self.model_in_channels)
        tokens, _ = self.surrogate.net.field_encoder(x)
        state = tokens.mean(dim=1)[0]
        return state.detach().cpu().numpy().astype(np.float32)

    def reset(self, seq: Sequence[int] | None = None) -> np.ndarray:
        if seq is None:
            seq = random.choice(self.sequences)
        x_np, _, _, _ = self.dataset.get_numpy(int(seq[0]))
        self.x_all = np.array(x_np, dtype=np.float32, copy=True)
        self.step_id = 0
        return self.encode_state()

    @torch.no_grad()
    def step(self, action_norm: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        assert self.x_all is not None
        action_norm = np.asarray(action_norm, dtype=np.float32).reshape(self.n_inj)
        action_norm = np.clip(action_norm, 0.0, 1.0)

        x_all = torch.from_numpy(self.x_all[None]).to(self.device)
        inj_iw_t = torch.from_numpy(action_norm[None]).to(self.device)
        x = select_model_input(x_all, self.model_in_channels)

        if hasattr(self.surrogate, "forward_iw"):
            pred_state, pred_rates = self.surrogate.forward_iw(x, inj_iw_t)
        else:
            u = np.zeros((1, self.n_prod + self.n_inj), dtype=np.float32)
            u[0, self.n_prod :] = action_norm
            pred_state, pred_rates = self.surrogate(x, torch.from_numpy(u).to(self.device))
        pred_state_np = pred_state[0].detach().cpu().numpy().astype(np.float32)
        pred_rates_norm = pred_rates[0].detach().cpu().numpy().astype(np.float32)

        qo = denorm_np(pred_rates_norm[:, 0], self.stats["qo_min"], self.stats["qo_max"])
        qw = denorm_np(pred_rates_norm[:, 1], self.stats["qw_min"], self.stats["qw_max"])
        iw = self.iw_min + action_norm * (self.iw_max - self.iw_min)

        discount = (1.0 + self.annual_discount) ** (-(self.step_id * self.dt_days) / 365.0)
        raw_reward = (
            self.oil_price * float(np.sum(qo))
            - self.water_cost * float(np.sum(qw))
            - self.injection_cost * float(np.sum(iw))
        )
        reward = raw_reward * self.dt_days * discount / max(self.reward_scale, 1e-12)

        # Use predicted Po/Sw as the next state; static channels such as Kx stay unchanged.
        self.x_all[0] = pred_state_np[0]
        self.x_all[1] = pred_state_np[1]
        self.step_id += 1
        done = self.step_id >= self.horizon

        info = {
            "raw_reward": raw_reward,
            "qo_sum": float(np.sum(qo)),
            "qw_sum": float(np.sum(qw)),
            "iw_sum": float(np.sum(iw)),
        }
        return self.encode_state(), float(reward), bool(done), info


def load_surrogate(args: argparse.Namespace, device: torch.device):
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    meta = ckpt["meta"]
    ckpt_args = ckpt.get("args", {})
    model_in_channels = int(args.model_in_channels or ckpt_args.get("model_in_channels", 3))

    model = SparseWellControlTokenNetFromU(
        meta=meta,
        field_in_channels=model_in_channels,
        posw_out_channels=meta["state_channels"],
        token_dim=int(ckpt_args.get("token_dim", args.token_dim)),
        base_channels=int(ckpt_args.get("base_channels", args.base_channels)),
        num_downsamples=int(ckpt_args.get("num_downsamples", args.num_downsamples)),
        num_heads=int(ckpt_args.get("num_heads", args.num_heads)),
        dropout=float(ckpt_args.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, meta, model_in_channels


def build_sequences(meta: dict, split: str, horizon: int, time_min: float | None, time_max: float | None) -> list[list[int]]:
    if split == "all":
        indices = list(meta["split"]["train_indices"]) + list(meta["split"]["test_indices"])
    else:
        indices = list(meta["split"][f"{split}_indices"])
    indices = filter_indices_by_time(meta, indices, time_min, time_max)
    return build_unroll_sequences(meta, indices, horizon)


def select_first_sequence_per_case(meta: dict, sequences: Sequence[Sequence[int]]) -> list[list[int]]:
    """Keep the earliest rollout sequence for each case for deterministic evaluation."""
    sample_keys = meta["sample_keys"]
    by_case: dict[int, list[int]] = {}
    for seq in sequences:
        if not seq:
            continue
        first_idx = int(seq[0])
        case_id = int(sample_keys[first_idx][0])
        current = list(map(int, seq))
        old = by_case.get(case_id)
        if old is None:
            by_case[case_id] = current
            continue
        old_key = (float(sample_keys[int(old[0])][1]), float(sample_keys[int(old[0])][2]))
        new_key = (float(sample_keys[first_idx][1]), float(sample_keys[first_idx][2]))
        if new_key < old_key:
            by_case[case_id] = current
    return [by_case[case_id] for case_id in sorted(by_case)]


def resolve_iw_range(args: argparse.Namespace, meta: dict) -> tuple[float, float]:
    """Resolve the physical IW range corresponding to normalized SAC actions."""
    stats = meta.get("stats", {})
    iw_min = args.iw_min if args.iw_min is not None else stats.get("iw_min")
    iw_max = args.iw_max if args.iw_max is not None else stats.get("iw_max")
    if iw_min is None or iw_max is None:
        raise RuntimeError("Cannot find physical IW range. Check meta['stats'] or pass --iw-min/--iw-max.")
    iw_min = float(iw_min)
    iw_max = float(iw_max)
    if not iw_max > iw_min:
        raise RuntimeError(f"IW 鑼冨洿涓嶅悎鐞嗭細iw_min={iw_min}, iw_max={iw_max}")
    return iw_min, iw_max


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p_targ, p in zip(target.parameters(), source.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    surrogate, meta, model_in_channels = load_surrogate(args, device)
    all_indices = list(range(int(meta["n_samples"])))
    dataset = ReservoirMemmapDataset(Path(args.preprocessed_dir), all_indices)
    sequences = build_sequences(meta, args.split, args.horizon, args.time_min, args.time_max)
    if not sequences:
        raise RuntimeError("No available rollout sequences. Check split/time_min/time_max/horizon.")

    iw_min, iw_max = resolve_iw_range(args, meta)
    print(f"use physical IW range: min={iw_min:.6g}, max={iw_max:.6g}", flush=True)

    env = SurrogateReservoirEnv(
        surrogate=surrogate,
        dataset=dataset,
        sequences=sequences,
        model_in_channels=model_in_channels,
        horizon=args.horizon,
        device=device,
        oil_price=args.oil_price,
        water_cost=args.water_cost,
        injection_cost=args.injection_cost,
        reward_scale=args.reward_scale,
        dt_days=args.dt_days,
        annual_discount=args.annual_discount,
        iw_min=iw_min,
        iw_max=iw_max,
    )

    state_dim = int(surrogate.net.field_encoder.token_proj.out_channels)
    action_dim = int(meta["n_inj"])
    actor = SquashedGaussianActor(state_dim, action_dim, args.hidden_dim).to(device)
    critic1 = Critic(state_dim, action_dim, args.hidden_dim).to(device)
    critic2 = Critic(state_dim, action_dim, args.hidden_dim).to(device)
    critic1_targ = Critic(state_dim, action_dim, args.hidden_dim).to(device)
    critic2_targ = Critic(state_dim, action_dim, args.hidden_dim).to(device)
    critic1_targ.load_state_dict(critic1.state_dict())
    critic2_targ.load_state_dict(critic2.state_dict())

    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=args.critic_lr)
    log_alpha = torch.tensor(math.log(args.alpha), device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
    target_entropy = -float(action_dim) if args.target_entropy is None else float(args.target_entropy)

    replay = ReplayBuffer(state_dim, action_dim, args.replay_size)
    history = []
    recent_returns = deque(maxlen=20)

    state = env.reset()
    ep_return = 0.0
    ep_raw_return = 0.0
    ep_len = 0
    episode = 1

    for step in range(1, args.total_steps + 1):
        if step <= args.start_steps:
            action = np.random.rand(action_dim).astype(np.float32)
        else:
            with torch.no_grad():
                state_t = torch.as_tensor(state[None], device=device)
                action_t, _ = actor(state_t, deterministic=False)
                action = action_t[0].cpu().numpy().astype(np.float32)

        next_state, reward, done, info = env.step(action)
        replay.add(state, action, reward, next_state, float(done))
        state = next_state
        ep_return += reward
        ep_raw_return += info["raw_reward"]
        ep_len += 1

        if done:
            recent_returns.append(ep_return)
            history.append(
                {
                    "episode": episode,
                    "step": step,
                    "return": ep_return,
                    "raw_return_sum": ep_raw_return,
                    "episode_len": ep_len,
                    "recent_return_mean": float(np.mean(recent_returns)),
                }
            )
            state = env.reset()
            ep_return = 0.0
            ep_raw_return = 0.0
            ep_len = 0
            episode += 1

        if replay.size >= args.batch_size and step >= args.update_after:
            for _ in range(args.update_every):
                batch = replay.sample(args.batch_size, device)
                with torch.no_grad():
                    next_action, next_logp = actor(batch["next_state"], deterministic=False)
                    q1_next = critic1_targ(batch["next_state"], next_action)
                    q2_next = critic2_targ(batch["next_state"], next_action)
                    alpha = log_alpha.exp()
                    q_next = torch.min(q1_next, q2_next) - alpha * next_logp
                    backup = batch["reward"] + args.gamma * (1.0 - batch["done"]) * q_next

                q1 = critic1(batch["state"], batch["action"])
                q2 = critic2(batch["state"], batch["action"])
                critic_loss = F.mse_loss(q1, backup) + F.mse_loss(q2, backup)
                critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_opt.step()

                for p in list(critic1.parameters()) + list(critic2.parameters()):
                    p.requires_grad_(False)
                new_action, logp = actor(batch["state"], deterministic=False)
                q1_pi = critic1(batch["state"], new_action)
                q2_pi = critic2(batch["state"], new_action)
                q_pi = torch.min(q1_pi, q2_pi)
                actor_loss = (log_alpha.exp().detach() * logp - q_pi).mean()
                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_opt.step()
                for p in list(critic1.parameters()) + list(critic2.parameters()):
                    p.requires_grad_(True)

                alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                alpha_opt.step()

                soft_update(critic1_targ, critic1, args.tau)
                soft_update(critic2_targ, critic2, args.tau)

        if step % args.log_every == 0:
            row = {
                "step": step,
                "episode": episode,
                "replay_size": replay.size,
                "recent_return_mean": float(np.mean(recent_returns)) if recent_returns else float("nan"),
                "alpha": float(log_alpha.exp().item()),
            }
            print(json.dumps(row, ensure_ascii=False), flush=True)

        if step % args.save_every == 0 or step == args.total_steps:
            payload = {
                "actor": actor.state_dict(),
                "critic1": critic1.state_dict(),
                "critic2": critic2.state_dict(),
                "log_alpha": log_alpha.detach().cpu(),
                "meta": meta,
                "args": vars(args),
                "model_in_channels": model_in_channels,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "step": step,
                "episode": episode,
            }
            torch.save(payload, out_dir / "last_sac_actor.pt")
            pd.DataFrame(history).to_csv(out_dir / "sac_history.csv", index=False, encoding="utf-8-sig")


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    surrogate, meta, model_in_channels = load_surrogate(args, device)
    all_indices = list(range(int(meta["n_samples"])))
    dataset = ReservoirMemmapDataset(Path(args.preprocessed_dir), all_indices)
    sequences = build_sequences(meta, args.split, args.horizon, args.time_min, args.time_max)
    sequences = select_first_sequence_per_case(meta, sequences)
    if args.max_episodes > 0:
        sequences = sequences[: int(args.max_episodes)]
    if not sequences:
        raise RuntimeError("No available test-case SAC rollout sequences. Check split/time_min/time_max/horizon.")

    ckpt = load_checkpoint(args.actor_checkpoint, map_location=device)
    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])
    actor = SquashedGaussianActor(state_dim, action_dim, int(ckpt["args"].get("hidden_dim", args.hidden_dim))).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    iw_min, iw_max = resolve_iw_range(args, meta)
    print(f"use physical IW range: min={iw_min:.6g}, max={iw_max:.6g}", flush=True)

    env = SurrogateReservoirEnv(
        surrogate=surrogate,
        dataset=dataset,
        sequences=sequences,
        model_in_channels=model_in_channels,
        horizon=args.horizon,
        device=device,
        oil_price=args.oil_price,
        water_cost=args.water_cost,
        injection_cost=args.injection_cost,
        reward_scale=args.reward_scale,
        dt_days=args.dt_days,
        annual_discount=args.annual_discount,
        iw_min=iw_min,
        iw_max=iw_max,
    )

    rows = []
    sample_keys = meta["sample_keys"]
    for ep, seq in enumerate(sequences):
        _, first_t, _ = sample_keys[int(seq[0])]
        state = env.reset(seq)
        total_reward = 0.0
        for t in range(args.horizon):
            if t >= len(seq):
                break
            sample_index = int(seq[t])
            case_id, cur_t, t_next = sample_keys[sample_index]
            state_t = torch.as_tensor(state[None], device=device)
            action_t, _ = actor(state_t, deterministic=True)
            action = action_t[0].cpu().numpy().astype(np.float32)
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            row = {
                "episode": ep + 1,
                "case_id": int(case_id),
                "sample_index": sample_index,
                "sequence_start_t": float(first_t),
                "t": float(cur_t),
                "t_next": float(t_next),
                "step": t + 1,
                "reward": reward,
                "total_reward": total_reward,
                "qo_sum": info["qo_sum"],
                "qw_sum": info["qw_sum"],
                "iw_sum": info["iw_sum"],
            }
            for i, value in enumerate(action):
                row[f"iw_norm_{i + 1}"] = float(value)
                row[f"iw_phys_{i + 1}"] = float(iw_min + value * (iw_max - iw_min))
            rows.append(row)
            state = next_state
            if done:
                break

    pd.DataFrame(rows).to_csv(out_dir / "sac_eval_rollout.csv", index=False, encoding="utf-8-sig")
    print(f"saved: {out_dir / 'sac_eval_rollout.csv'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", required=True, help="Trained surrogate model checkpoint.")
    common.add_argument("--device", default=None)
    common.add_argument("--model-in-channels", type=int, default=None)
    common.add_argument("--token-dim", type=int, default=256)
    common.add_argument("--base-channels", type=int, default=32)
    common.add_argument("--num-downsamples", type=int, default=3)
    common.add_argument("--num-heads", type=int, default=4)
    common.add_argument("--split", default="train", choices=["train", "test", "all"])
    common.add_argument("--time-min", type=float, default=None)
    common.add_argument("--time-max", type=float, default=None)
    common.add_argument("--horizon", type=int, default=20)
    common.add_argument(
        "--oil-price",
        type=float,
        default=440.286753,
        help="Oil revenue coefficient. Default is 70 USD/STB converted to USD/m3.",
    )
    common.add_argument(
        "--water-cost",
        type=float,
        default=31.447625,
        help="Produced-water handling cost. Default is 5 USD/STB converted to USD/m3.",
    )
    common.add_argument(
        "--injection-cost",
        type=float,
        default=31.447625,
        help="Water-injection cost. Default is 5 USD/STB converted to USD/m3.",
    )
    common.add_argument("--reward-scale", type=float, default=10000.0)
    common.add_argument("--dt-days", type=float, default=30.0)
    common.add_argument("--annual-discount", type=float, default=0.0)
    common.add_argument("--iw-min", type=float, default=None, help="Physical IW lower bound. If omitted, read meta['stats']['iw_min'].")
    common.add_argument("--iw-max", type=float, default=None, help="Physical IW upper bound. If omitted, read meta['stats']['iw_max'].")
    common.add_argument("--hidden-dim", type=int, default=256)

    tr = sub.add_parser("train", parents=[common])
    tr.add_argument("--run-dir", required=True)
    tr.add_argument("--total-steps", type=int, default=50000)
    tr.add_argument("--start-steps", type=int, default=1000)
    tr.add_argument("--update-after", type=int, default=1000)
    tr.add_argument("--update-every", type=int, default=1)
    tr.add_argument("--batch-size", type=int, default=256)
    tr.add_argument("--replay-size", type=int, default=200000)
    tr.add_argument("--actor-lr", type=float, default=3e-4)
    tr.add_argument("--critic-lr", type=float, default=3e-4)
    tr.add_argument("--alpha-lr", type=float, default=3e-4)
    tr.add_argument("--alpha", type=float, default=0.2)
    tr.add_argument("--target-entropy", type=float, default=None)
    tr.add_argument("--gamma", type=float, default=0.99)
    tr.add_argument("--tau", type=float, default=0.005)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--log-every", type=int, default=500)
    tr.add_argument("--save-every", type=int, default=5000)

    ev = sub.add_parser("eval", parents=[common])
    ev.add_argument("--actor-checkpoint", required=True)
    ev.add_argument("--out-dir", required=True)
    ev.add_argument("--max-episodes", type=int, default=20)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "eval":
        evaluate(args)


if __name__ == "__main__":
    main()
