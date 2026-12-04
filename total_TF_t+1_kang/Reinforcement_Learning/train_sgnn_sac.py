"""用冻结 SubsurfaceGNN 训练注水 SAC。

演员、评论家和回放的更新式与 train_surrogate_sac.py 相同，但环境换成
118 维井观测和 10 维井总注水。本文件不导入旧的 token 代理。
"""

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

from sgnn_reservoir_env import (
    DEFAULT_ADJ,
    DEFAULT_CHECKPOINT,
    DEFAULT_NPY,
    DEFAULT_STATIC,
    DEFAULT_TEST_NPY,
    HORIZON,
    N_INJ,
    OBS_DIM,
    SGNNReservoirEnv,
    verify_history_step,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p_targ, p in zip(target.parameters(), source.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)


def _device(text: str | None) -> torch.device:
    if text:
        return torch.device(text)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_env(
    args: argparse.Namespace,
    case_ids: np.ndarray | None,
    device: torch.device,
    npy_path: str | None = None,
) -> SGNNReservoirEnv:
    data = None
    if args.dynamic_csv:
        from csv_case_loader import load_csv_case
        data = load_csv_case(args.static_csv, args.dynamic_csv)
        case_ids = np.array([0], dtype=np.int64)
    elif args.case_id is not None and case_ids is None:
        case_ids = np.array([args.case_id], dtype=np.int64)
    env = SGNNReservoirEnv(
        data=data,
        checkpoint_path=args.checkpoint,
        npy_path=args.npy if npy_path is None else npy_path,
        static_csv=args.static_csv,
        adj_csv=args.adj_csv,
        case_ids=case_ids,
        device=device,
        oil_price=args.oil_price,
        water_cost=args.water_cost,
        injection_cost=args.injection_cost,
        reward_scale=args.reward_scale,
        dt_days=args.dt_days,
        annual_discount=args.annual_discount,
        iw_max=args.iw_max,
        time_start=args.time_start,
        horizon=args.horizon,
    )
    if env.observation_dim != OBS_DIM or env.action_dim != N_INJ:
        raise RuntimeError(f"环境维度应为 obs={OBS_DIM} action={N_INJ}，实际 {env.observation_dim} {env.action_dim}")
    return env


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = _device(args.device)
    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(args, None, device)
    print(f"train cases={len(env.case_ids)} source={args.dynamic_csv or args.npy}", flush=True)
    state_dim, action_dim = env.observation_dim, env.action_dim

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
                action_t, _ = actor(torch.as_tensor(state[None], device=device), deterministic=False)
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
                "args": vars(args),
                "state_dim": state_dim,
                "action_dim": action_dim,
                "step": step,
                "episode": episode,
            }
            torch.save(payload, out_dir / "last_sac_actor.pt")
            pd.DataFrame(history).to_csv(out_dir / "sac_history.csv", index=False, encoding="utf-8-sig")


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> None:
    device = _device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(args, None, device, npy_path=args.test_npy)
    case_ids = env.case_ids
    print(f"eval cases={len(case_ids)} source={args.dynamic_csv or args.test_npy}", flush=True)
    ckpt = torch.load(args.actor_checkpoint, map_location=device, weights_only=False)
    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])
    if state_dim != OBS_DIM or action_dim != N_INJ:
        raise RuntimeError(f"演员维度应为 obs={OBS_DIM} action={N_INJ}，实际 {state_dim} {action_dim}")
    hidden = int(ckpt.get("args", {}).get("hidden_dim", args.hidden_dim))
    actor = SquashedGaussianActor(state_dim, action_dim, hidden).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    rows = []
    for case_id in case_ids.tolist():
        state = env.reset(int(case_id))
        for _ in range(env.horizon):
            action, _ = actor(torch.as_tensor(state[None], device=device), deterministic=True)
            state, reward, done, info = env.step(action[0].cpu().numpy())
            iw_true, qo_true, qw_true = env.truth_field_rates(int(info["time_tplus1"]))
            step_id = int(info["k"])
            row = {
                "case_id": info["case_id"],
                "step": step_id + 1,
                "t": info["time_t"],
                "t_plus_1": info["time_tplus1"],
                "iw_true": iw_true,
                "qo_true": qo_true,
                "qw_true": qw_true,
                "npv_true": env.period_npv(qo_true, qw_true, iw_true, step_id),
                "iw_opt": info["iw_sum"],
                "qo_opt": info["qo_sum"],
                "qw_opt": info["qw_sum"],
                "npv_opt": env.period_npv(info["qo_sum"], info["qw_sum"], info["iw_sum"], step_id),
                "reward": reward,
            }
            for i, value in enumerate(info["iw_phys"]):
                row[f"iw_phys_{i + 1}"] = float(value)
            rows.append(row)
            if done:
                break
    frame = pd.DataFrame(rows)
    out_path = out_dir / "sgnn_sac_eval.csv"
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    summary = (
        frame.groupby("case_id", as_index=False)[["npv_true", "npv_opt"]]
        .sum()
        .rename(columns={"npv_true": "npv_true", "npv_opt": "npv_opt"})
    )
    summary["npv_delta"] = summary["npv_opt"] - summary["npv_true"]
    summary_path = out_dir / "npv_compare.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"saved: {out_path}", flush=True)
    print(f"saved: {summary_path}", flush=True)
    print(
        "mean NPV true={:.6g} opt={:.6g} delta={:.6g}".format(
            float(summary["npv_true"].mean()),
            float(summary["npv_opt"].mean()),
            float(summary["npv_delta"].mean()),
        ),
        flush=True,
    )


def check(args: argparse.Namespace) -> None:
    device = _device(args.device)
    env = make_env(args, np.array([0], dtype=np.int64), device)
    verify_history_step(env)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dynamic-csv", default=None,
                        help="Read one dynamic CSV directly; no NPY is generated")
    parser.add_argument("--case-id", type=int, default=None,
                        help="NPY case index; CSV mode always uses index 0")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--npy", default=DEFAULT_NPY)
    parser.add_argument("--test-npy", default=DEFAULT_TEST_NPY)
    parser.add_argument("--static-csv", default=DEFAULT_STATIC)
    parser.add_argument("--adj-csv", default=DEFAULT_ADJ)
    parser.add_argument("--device", default=None)
    parser.add_argument("--time-start", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--iw-max", type=float, default=70.0)
    parser.add_argument("--oil-price", type=float, default=440.286753)
    parser.add_argument("--water-cost", type=float, default=31.447625)
    parser.add_argument("--injection-cost", type=float, default=31.447625)
    parser.add_argument("--reward-scale", type=float, default=10000.0)
    parser.add_argument("--dt-days", type=float, default=30.0)
    parser.add_argument("--annual-discount", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=256)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train")
    _add_common(train_parser)
    train_parser.add_argument("--run-dir", required=True)
    train_parser.add_argument("--total-steps", type=int, default=50000)
    train_parser.add_argument("--start-steps", type=int, default=1000)
    train_parser.add_argument("--update-after", type=int, default=1000)
    train_parser.add_argument("--update-every", type=int, default=1)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--replay-size", type=int, default=200000)
    train_parser.add_argument("--actor-lr", type=float, default=3e-4)
    train_parser.add_argument("--critic-lr", type=float, default=3e-4)
    train_parser.add_argument("--alpha-lr", type=float, default=3e-4)
    train_parser.add_argument("--alpha", type=float, default=0.2)
    train_parser.add_argument("--target-entropy", type=float, default=None)
    train_parser.add_argument("--gamma", type=float, default=0.99)
    train_parser.add_argument("--tau", type=float, default=0.005)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--log-every", type=int, default=500)
    train_parser.add_argument("--save-every", type=int, default=5000)

    eval_parser = sub.add_parser("eval")
    _add_common(eval_parser)
    eval_parser.add_argument("--actor-checkpoint", required=True)
    eval_parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "output"),
    )

    check_parser = sub.add_parser("check")
    _add_common(check_parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "eval":
        evaluate(args)
    elif args.command == "check":
        check(args)
    else:
        raise RuntimeError(f"unknown command {args.command}")


if __name__ == "__main__":
    main()


