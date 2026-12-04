"""Train or evaluate the independent control-support-aware Safe-SAC policy."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


# Prefer the project-root BHP-aware model package over TAC/models before
# importing shared SAC helpers, which themselves import the surrogate module.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT_TEXT = str(PROJECT_ROOT)
if PROJECT_ROOT_TEXT in sys.path:
    sys.path.remove(PROJECT_ROOT_TEXT)
sys.path.insert(0, PROJECT_ROOT_TEXT)

from train_surrogate_sac import Critic, ReplayBuffer, SquashedGaussianActor, set_seed, soft_update
from train_token_tac_sac import filter_sequences_by_strict_window
from train_surrogate_safe_sac import build_safe_env


def _device(text: str | None) -> torch.device:
    return torch.device(text if text else ("cuda" if torch.cuda.is_available() else "cpu"))


def _common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--checkpoint", required=True, help="Frozen surrogate checkpoint.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-in-channels", type=int, default=None)
    parser.add_argument("--token-dim", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--num-downsamples", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="train")
    parser.add_argument("--time-min", type=float, default=None)
    parser.add_argument("--time-max", type=float, default=None)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--strict-time-window", action="store_true")
    parser.add_argument("--iw-min", type=float, default=None)
    parser.add_argument("--iw-max", type=float, default=None)
    # Match the existing TAC economic convention so Safe-SAC is comparable.
    parser.add_argument("--oil-price", type=float, default=440.286753)
    parser.add_argument("--water-cost", type=float, default=31.447625)
    parser.add_argument("--injection-cost", type=float, default=31.447625)
    parser.add_argument("--reward-scale", type=float, default=10000.0)
    parser.add_argument("--dt-days", type=float, default=30.0)
    parser.add_argument("--annual-discount", type=float, default=0.0)
    parser.add_argument("--max-iw-delta", type=float, default=10.0, help="Maximum physical IW change per control step.")
    parser.add_argument("--support-weight", type=float, default=0.0)
    parser.add_argument("--support-threshold", type=float, default=0.25)
    parser.add_argument("--support-k", type=int, default=8)


def _strict_sequences(args, env):
    if not args.strict_time_window:
        return env.sequences
    keep = filter_sequences_by_strict_window(env.meta, env.sequences, args.time_min, args.time_max)
    if not keep:
        raise RuntimeError("No Safe-SAC sequences match --strict-time-window")
    env.sequences = keep
    return keep


def compute_sac_backup(
    reward: torch.Tensor,
    done: torch.Tensor,
    q_next: torch.Tensor,
    next_logp: torch.Tensor,
    *,
    alpha: float | torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute one scalar soft-Q target per replay transition without broadcasting."""
    reward_col = reward.reshape(-1, 1)
    done_col = done.reshape(-1, 1)
    q_next_col = q_next.reshape(-1, 1)
    logp_col = next_logp.reshape(-1, 1)
    return reward_col + float(gamma) * (1.0 - done_col) * (q_next_col - alpha * logp_col)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = _device(args.device)
    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env, _, meta, model_in_channels, _, _, _ = build_safe_env(args, device)
    _strict_sequences(args, env)
    obs_dim, action_dim = env.observation_dim, int(meta["n_inj"])
    actor = SquashedGaussianActor(obs_dim, action_dim, args.hidden_dim).to(device)
    critic1, critic2 = Critic(obs_dim, action_dim, args.hidden_dim).to(device), Critic(obs_dim, action_dim, args.hidden_dim).to(device)
    target1, target2 = Critic(obs_dim, action_dim, args.hidden_dim).to(device), Critic(obs_dim, action_dim, args.hidden_dim).to(device)
    target1.load_state_dict(critic1.state_dict()); target2.load_state_dict(critic2.state_dict())
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=args.critic_lr)
    log_alpha = torch.tensor(float(np.log(args.alpha)), device=device, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=args.alpha_lr)
    target_entropy = -float(action_dim) if args.target_entropy is None else float(args.target_entropy)
    replay = ReplayBuffer(obs_dim, action_dim, args.replay_size)
    state, episode, ep_return, ep_raw, ep_len = env.reset(), 1, 0.0, 0.0, 0
    history, recent = [], deque(maxlen=20)
    for step in range(1, args.total_steps + 1):
        if step <= args.start_steps:
            raw_action = np.random.rand(action_dim).astype(np.float32)
        else:
            with torch.no_grad():
                raw_action, _ = actor(torch.as_tensor(state[None], device=device), deterministic=False)
            raw_action = raw_action[0].cpu().numpy().astype(np.float32)
        next_state, reward, done, info = env.step(raw_action)
        replay.add(state, raw_action, reward, next_state, float(done))
        state, ep_return, ep_raw, ep_len = next_state, ep_return + reward, ep_raw + info["raw_reward"], ep_len + 1
        if done:
            recent.append(ep_return)
            history.append({"step": step, "episode": episode, "safe_return": ep_return, "raw_return": ep_raw, "episode_len": ep_len, "recent_safe_return": float(np.mean(recent))})
            state, ep_return, ep_raw, ep_len, episode = env.reset(), 0.0, 0.0, 0, episode + 1
        if replay.size >= args.batch_size and step >= args.update_after:
            for _ in range(args.update_every):
                batch = replay.sample(args.batch_size, device)
                with torch.no_grad():
                    next_action, next_logp = actor(batch["next_state"], deterministic=False)
                    q_next = torch.minimum(target1(batch["next_state"], next_action), target2(batch["next_state"], next_action))
                    backup = compute_sac_backup(
                        batch["reward"],
                        batch["done"],
                        q_next,
                        next_logp,
                        alpha=log_alpha.exp(),
                        gamma=args.gamma,
                    )
                loss_q = F.mse_loss(critic1(batch["state"], batch["action"]), backup) + F.mse_loss(critic2(batch["state"], batch["action"]), backup)
                critic_opt.zero_grad(set_to_none=True); loss_q.backward(); torch.nn.utils.clip_grad_norm_(list(critic1.parameters()) + list(critic2.parameters()), args.grad_clip_norm); critic_opt.step()
                for p in list(critic1.parameters()) + list(critic2.parameters()): p.requires_grad_(False)
                new_action, logp = actor(batch["state"], deterministic=False)
                q_pi = torch.minimum(critic1(batch["state"], new_action), critic2(batch["state"], new_action))
                loss_pi = (log_alpha.exp().detach() * logp.squeeze(-1) - q_pi).mean()
                actor_opt.zero_grad(set_to_none=True); loss_pi.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), args.grad_clip_norm); actor_opt.step()
                for p in list(critic1.parameters()) + list(critic2.parameters()): p.requires_grad_(True)
                alpha_loss = -(log_alpha * (logp.detach().squeeze(-1) + target_entropy)).mean()
                alpha_opt.zero_grad(set_to_none=True); alpha_loss.backward(); alpha_opt.step()
                soft_update(target1, critic1, args.tau); soft_update(target2, critic2, args.tau)
        if step % args.log_every == 0:
            print(json.dumps({"step": step, "episodes": episode - 1, "recent_safe_return": float(np.mean(recent)) if recent else None, "alpha": float(log_alpha.exp().item())}, ensure_ascii=False), flush=True)
        if step % args.save_every == 0 or step == args.total_steps:
            payload = {"actor": actor.state_dict(), "critic1": critic1.state_dict(), "critic2": critic2.state_dict(), "log_alpha": log_alpha.detach().cpu(), "meta": meta, "args": vars(args), "model_in_channels": model_in_channels, "state_dim": obs_dim, "action_dim": action_dim, "step": step, "safe_sac": True}
            torch.save(payload, out_dir / "last_safe_sac_actor.pt")
            pd.DataFrame(history).to_csv(out_dir / "safe_sac_history.csv", index=False, encoding="utf-8-sig")


def evaluate(args: argparse.Namespace) -> None:
    device = _device(args.device)
    env, _, meta, _, _, iw_min, iw_max = build_safe_env(args, device)
    sequences = _strict_sequences(args, env)
    ckpt = torch.load(args.actor_checkpoint, map_location=device, weights_only=False)
    actor = SquashedGaussianActor(int(ckpt["state_dim"]), int(ckpt["action_dim"]), int(ckpt["args"].get("hidden_dim", args.hidden_dim))).to(device)
    actor.load_state_dict(ckpt["actor"]); actor.eval()
    rows = []
    for ep, sequence in enumerate(sequences[: args.max_episodes] if args.max_episodes else sequences, start=1):
        state, total = env.reset(sequence), 0.0
        for local_step in range(args.horizon):
            with torch.no_grad(): action, _ = actor(torch.as_tensor(state[None], device=device), deterministic=True)
            state, reward, done, info = env.step(action[0].cpu().numpy())
            total += reward
            row = {"episode": ep, "step": local_step + 1, "safe_return_cumulative": total, **{k: v for k, v in info.items() if not isinstance(v, np.ndarray)}}
            for i, value in enumerate(info["raw_action"]): row[f"raw_action_{i+1}"] = float(value)
            for i, value in enumerate(info["executed_iw_norm"]): row[f"iw_norm_{i+1}"] = float(value); row[f"iw_phys_{i+1}"] = float(info["executed_iw_phys"][i])
            rows.append(row)
            if done: break
    out = Path(args.run_dir) / "safe_sac_eval_rollout.csv"; out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved: {out}; IW range={iw_min:g}..{iw_max:g}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train"); _common_args(tr)
    tr.add_argument("--total-steps", type=int, default=50000); tr.add_argument("--start-steps", type=int, default=1000)
    tr.add_argument("--update-after", type=int, default=1000); tr.add_argument("--update-every", type=int, default=1)
    tr.add_argument("--batch-size", type=int, default=256); tr.add_argument("--replay-size", type=int, default=200000)
    tr.add_argument("--hidden-dim", type=int, default=256); tr.add_argument("--actor-lr", type=float, default=3e-4); tr.add_argument("--critic-lr", type=float, default=3e-4); tr.add_argument("--alpha-lr", type=float, default=3e-4)
    tr.add_argument("--alpha", type=float, default=0.2); tr.add_argument("--target-entropy", type=float, default=None); tr.add_argument("--gamma", type=float, default=0.99); tr.add_argument("--tau", type=float, default=0.005); tr.add_argument("--grad-clip-norm", type=float, default=1.0)
    tr.add_argument("--seed", type=int, default=42); tr.add_argument("--log-every", type=int, default=1000); tr.add_argument("--save-every", type=int, default=5000)
    ev = sub.add_parser("eval"); _common_args(ev); ev.add_argument("--actor-checkpoint", required=True); ev.add_argument("--hidden-dim", type=int, default=256); ev.add_argument("--max-episodes", type=int, default=None)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.command == "train": train(args)
    else: evaluate(args)


if __name__ == "__main__":
    main()
