"""PPO training entry point for the Terraria Skeletron fight (CPU).

Quick start (no game needed -- starts the mock mod server automatically)::

    cd python
    python -m terraria_rl.train_ppo --mock --steps 60000 --out ..\\checkpoints

Against the real game (tModLoader mod listening on 127.0.0.1:17555)::

    cd python
    python -m terraria_rl.train_ppo --steps 300000 --out ..\\checkpoints --port 17555

Progress is printed as one compact line per rollout; every finished episode is
also appended to ``<out>/episodes.csv`` and the run ends with a first-vs-last
20% comparison so learning progress is measurable.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from typing import Any, Optional

import numpy as np

try:
    import torch.nn as nn
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise SystemExit(
        "stable-baselines3 is required for training: "
        "python -m pip install stable-baselines3 tensorboard"
    ) from exc

from . import protocol
from .env import TerrariaBossEnv
from .mock_game import start_mock_server

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_PYTHON_DIR = os.path.dirname(_PKG_DIR)
_PROJECT_ROOT = os.path.dirname(_PYTHON_DIR)
_DEFAULT_OUT = os.path.join(_PROJECT_ROOT, "checkpoints")


# -- callbacks ---------------------------------------------------------------


def _fmt(value: Any, spec: str = ".2f") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return format(number, spec)


def _fmt_eta(seconds: Any) -> str:
    """Human readable ETA: 3.2s / 4m12s / 1h07m."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(value) or value < 0:
        return "n/a"
    if value < 60:
        return f"{value:.0f}s"
    if value < 3600:
        return f"{int(value // 60)}m{int(value % 60):02d}s"
    return f"{int(value // 3600)}h{int((value % 3600) // 60):02d}m"


class TrainingMonitor(BaseCallback):
    """CSV episode log + one compact progress line per rollout + checkpoints."""

    def __init__(
        self,
        csv_path: Optional[str] = None,
        save_dir: Optional[str] = None,
        save_freq: int = 0,
        print_progress: bool = True,
        total_steps: int = 0,
        progress_path: Optional[str] = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.csv_path = csv_path
        self.save_dir = save_dir
        self.save_freq = max(0, int(save_freq))
        self.print_progress = bool(print_progress)
        self.total_steps = int(total_steps)
        self.progress_path = progress_path
        self._baseline_steps = 0
        self._finished = False
        self.episode_returns: list[float] = []
        self.episode_lengths: list[int] = []
        self.episode_results: list[str] = []
        self._csv_file = None
        self._csv_writer: Optional[Any] = None
        self._last_save = 0
        self._start_time = 0.0

    # -- helpers
    def _current_hp_scale(self) -> float:
        return self._env_attr_float("hp_scale")

    def _current_dmg_scale(self) -> float:
        return self._env_attr_float("dmg_scale")

    def _env_attr_float(self, name: str) -> float:
        try:
            values = self.training_env.get_attr(name)
            if values:
                return float(values[0])
        except Exception:  # pragma: no cover - defensive, wrapper details vary
            pass
        return float("nan")

    def _write_progress(self) -> None:
        """Publish a JSON snapshot for the live dashboard (terraria_rl.dashboard)."""
        if not self.progress_path:
            return

        done = max(0, int(self.num_timesteps) - self._baseline_steps)
        total = self.total_steps if self.total_steps > 0 else done
        elapsed = max(1e-9, time.monotonic() - self._start_time)
        fps = done / elapsed if done > 0 else 0.0
        remaining = max(0, total - done)
        eta = (remaining / fps) if fps > 0 else None
        recent = self.episode_returns[-100:]
        lengths = self.episode_lengths[-100:]
        results = self.episode_results[-100:]
        wins = sum(1 for r in results if r == protocol.RESULT_WIN)
        deaths = sum(1 for r in results if r == protocol.RESULT_DEATH)
        timeouts = sum(1 for r in results if r == protocol.RESULT_TIMEOUT)

        payload = {
            "updated_at": time.time(),
            "steps": done,
            "total_steps": total,
            "percent": (100.0 * done / total) if total > 0 else 0.0,
            "fps": fps,
            "elapsed_sec": elapsed,
            "eta_sec": eta,
            "finished": self._finished,
            "episodes": len(self.episode_returns),
            "ep_rew_mean": float(np.mean(recent)) if recent else None,
            "ep_len_mean": float(np.mean(lengths)) if lengths else None,
            "win_rate_recent": (wins / len(results)) if results else None,
            "wins": wins,
            "deaths": deaths,
            "timeouts": timeouts,
            "hp_scale": self._current_hp_scale(),
            "dmg_scale": self._current_dmg_scale(),
        }

        try:
            directory = os.path.dirname(self.progress_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            tmp = self.progress_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp, self.progress_path)
        except Exception:  # pragma: no cover - never let telemetry kill training
            pass

    def _save_checkpoint(self) -> None:
        if not self.save_dir:
            return
        os.makedirs(self.save_dir, exist_ok=True)
        path = os.path.join(self.save_dir, f"ppo_skeletron_{self.num_timesteps}")
        self.model.save(path)
        self._last_save = self.num_timesteps
        print(f"[ppo] checkpoint saved: {path}.zip", flush=True)

    # -- BaseCallback API
    def _on_training_start(self) -> None:
        self._start_time = time.monotonic()
        self._baseline_steps = int(self.model.num_timesteps) if self.model is not None else 0
        self._write_progress()
        if self.csv_path:
            directory = os.path.dirname(self.csv_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(
                ["timesteps", "episode", "return", "length", "result", "hp_scale"]
            )
            self._csv_file.flush()

    def _on_step(self) -> bool:
        hp_scale = self._current_hp_scale()
        for info in self.locals.get("infos") or []:
            if not isinstance(info, dict):
                continue
            episode = info.get("episode")
            if not episode:
                continue
            ret = float(episode.get("r", 0.0))
            length = int(episode.get("l", 0))
            result = str(info.get("result") or "")
            self.episode_returns.append(ret)
            self.episode_lengths.append(length)
            self.episode_results.append(result)
            if self._csv_writer is not None and self._csv_file is not None:
                self._csv_writer.writerow(
                    [
                        self.num_timesteps,
                        int(info.get("ep", -1)),
                        f"{ret:.4f}",
                        length,
                        result,
                        f"{hp_scale:.4f}" if np.isfinite(hp_scale) else "nan",
                    ]
                )
                self._csv_file.flush()
        if self.save_freq and self.num_timesteps - self._last_save >= self.save_freq:
            self._save_checkpoint()
        return True

    def _on_rollout_end(self) -> None:
        self._write_progress()
        if not self.print_progress:
            return
        # Compute the rolling means ourselves: SB3's logger.dump() (which runs
        # after on_rollout_end) clears name_to_value, so reading the logger here
        # would only ever see empty values.  A 100-episode window matches SB3's
        # own ep_info_buffer semantics.
        recent_returns = self.episode_returns[-100:]
        recent_lengths = self.episode_lengths[-100:]
        ep_rew = float(np.mean(recent_returns)) if recent_returns else float("nan")
        ep_len = float(np.mean(recent_lengths)) if recent_lengths else float("nan")
        elapsed = max(1e-9, time.monotonic() - self._start_time)
        done = max(0, int(self.num_timesteps) - self._baseline_steps)
        fps = done / elapsed
        total = self.total_steps if self.total_steps > 0 else done
        percent = (100.0 * done / total) if total > 0 else 0.0
        remaining = max(0, total - done)
        eta = (remaining / fps) if fps > 0 else float("nan")
        print(
            f"[ppo] {done:>7d}/{total:<7d} ({percent:5.1f}%) "
            f"ep_rew_mean={_fmt(ep_rew):>8} "
            f"ep_len_mean={_fmt(ep_len, '.1f'):>7} "
            f"hp_scale={_fmt(self._current_hp_scale()):>5} "
            f"fps={fps:8.0f} "
            f"episodes={len(self.episode_returns)} "
            f"eta={_fmt_eta(eta)}",
            flush=True,
        )

    def _on_training_end(self) -> None:
        self._finished = True
        self._write_progress()
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None


class CurriculumCallback(BaseCallback):
    """Linearly ramps ``env.hp_scale`` from ``start_scale`` to ``end_scale``.

    The ramp finishes after ``ramp_fraction`` of training, then stays at
    ``end_scale``.  The env applies the value on its *next* reset; the mock mod
    honours the per-reset ``hp_scale`` exactly like the real mod must.
    """

    def __init__(
        self,
        start_scale: float,
        end_scale: float,
        total_steps: int,
        ramp_fraction: float = 0.8,
        dmg_start_scale: Optional[float] = None,
        dmg_end_scale: Optional[float] = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.start_scale = float(start_scale)
        self.end_scale = float(end_scale)
        self.total_steps = max(1, int(total_steps))
        self.ramp_fraction = min(1.0, max(1e-6, float(ramp_fraction)))
        self.dmg_start_scale = None if dmg_start_scale is None else float(dmg_start_scale)
        self.dmg_end_scale = None if dmg_end_scale is None else float(dmg_end_scale)
        self._applied: Optional[float] = None
        self._applied_dmg: Optional[float] = None
        self._start_timesteps: Optional[int] = None

    def _on_training_start(self) -> None:
        # --resume keeps SB3's absolute step counter. The ramp must be relative to
        # THIS run: otherwise progress is immediately 100% and no curriculum is
        # applied at all (this silently turned r6 into a full-difficulty replay).
        self._start_timesteps = int(self.num_timesteps)
        self._applied = None
        self._applied_dmg = None

    def _on_step(self) -> bool:
        if self._start_timesteps is None:
            self._start_timesteps = int(self.num_timesteps)
        done_steps = max(0, int(self.num_timesteps) - self._start_timesteps)
        progress = min(1.0, done_steps / (self.total_steps * self.ramp_fraction))
        scale = self.start_scale + (self.end_scale - self.start_scale) * progress
        if self._applied is None or abs(scale - self._applied) >= 0.01:
            self.training_env.env_method("set_hp_scale", scale)
            self._applied = scale

        if self.dmg_start_scale is not None and self.dmg_end_scale is not None:
            dmg = self.dmg_start_scale + (self.dmg_end_scale - self.dmg_start_scale) * progress
            if self._applied_dmg is None or abs(dmg - self._applied_dmg) >= 0.01:
                self.training_env.env_method("set_dmg_scale", dmg)
                self._applied_dmg = dmg
        return True


class AdaptiveHPCurriculumCallback(BaseCallback):
    """Keep boss HP at the policy's competence frontier.

    A time-based ramp runs away from the policy: r8 raised hp_scale to 1.0 while
    the win rate had already collapsed to 0%. This callback raises HP slowly while
    the rolling win rate stays healthy and lowers it when the policy struggles, so
    training always sits just at the edge of what the policy can beat.
    """

    def __init__(
        self,
        hp_scale: float = 0.5,
        min_scale: float = 0.3,
        max_scale: float = 1.0,
        step: float = 0.05,
        window: int = 40,
        up_threshold: float = 0.5,
        down_threshold: float = 0.15,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.hp_scale = float(hp_scale)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.step = abs(float(step))
        self.up_threshold = float(up_threshold)
        self.down_threshold = float(down_threshold)
        self._outcomes: deque = deque(maxlen=max(4, int(window)))

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_hp_scale", self.hp_scale)
        print(f"[curriculum] adaptive hp: start {self.hp_scale:.2f} "
              f"(min {self.min_scale:.2f}, max {self.max_scale:.2f}, step {self.step:.2f})", flush=True)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos") or []:
            if isinstance(info, dict) and info.get("episode"):
                self._outcomes.append(1.0 if str(info.get("result") or "") == "win" else 0.0)
        return True

    def _on_rollout_end(self) -> None:
        if not self._outcomes:
            self.training_env.env_method("set_hp_scale", self.hp_scale)
            return
        rate = sum(self._outcomes) / len(self._outcomes)
        changed = False
        if rate >= self.up_threshold and self.hp_scale < self.max_scale - 1e-9:
            self.hp_scale = min(self.max_scale, self.hp_scale + self.step)
            changed = True
        elif rate <= self.down_threshold and self.hp_scale > self.min_scale + 1e-9:
            self.hp_scale = max(self.min_scale, self.hp_scale - self.step)
            changed = True
        self.training_env.env_method("set_hp_scale", self.hp_scale)
        if changed:
            print(f"[curriculum] win_rate={rate:.2f} over {len(self._outcomes)} eps "
                  f"-> hp_scale={self.hp_scale:.2f}", flush=True)

# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train PPO on the Terraria Skeletron RL bridge (CPU).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--steps", type=int, default=60000, help="total environment steps to train")
    parser.add_argument("--mock", action="store_true", help="auto-start the mock mod server on an ephemeral port")
    parser.add_argument("--host", default=protocol.DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=protocol.DEFAULT_PORT, help="mod port (ignored with --mock)")
    parser.add_argument("--envs", type=int, default=1, help="parallel game instances (each needs its own port)")
    parser.add_argument("--ports", default="", help="comma separated ports for --envs>1, e.g. 17555,17556")
    parser.add_argument("--hp-scale", type=float, default=1.0, help="target boss HP multiplier")
    parser.add_argument("--hp-scale-start", type=float, default=0.4, help="curriculum start multiplier")
    parser.add_argument("--dmg-scale", type=float, default=1.0, help="target incoming-damage multiplier")
    parser.add_argument("--dmg-scale-start", type=float, default=0.2, help="curriculum start for incoming damage")
    parser.add_argument("--alive-bonus", type=float, default=0.001, help="reward per step survived")
    parser.add_argument("--time-penalty", type=float, default=0.0, help="extra penalty per step (keep 0)")
    parser.add_argument("--w-dealt", type=float, default=25.0, help="weight of boss damage in the reward")
    parser.add_argument("--w-taken", type=float, default=2.0, help="weight of damage taken in the reward")
    parser.add_argument("--hand-kill-bonus", type=float, default=2.0, help="bonus for destroying a Skeletron hand")
    parser.add_argument("--win-bonus", type=float, default=30.0, help="bonus for killing the boss")
    parser.add_argument(
        "--warm-start",
        default=None,
        help="checkpoint to copy into a freshly built policy (input size may change)",
    )
    parser.add_argument("--old-obs-dim", type=int, default=76, help="observation size of the --warm-start checkpoint")
    parser.add_argument("--curriculum", action="store_true", help="linearly ramp hp_scale over training")
    parser.add_argument("--curriculum-fraction", type=float, default=0.8)
    parser.add_argument("--adaptive-hp", action="store_true",
                        help="win-rate driven boss HP curriculum (keeps HP at the competence frontier)")
    parser.add_argument("--adaptive-hp-start", type=float, default=0.5)
    parser.add_argument("--adaptive-hp-min", type=float, default=0.3)
    parser.add_argument("--adaptive-hp-max", type=float, default=1.0)
    parser.add_argument("--adaptive-hp-step", type=float, default=0.05)
    parser.add_argument("--adaptive-hp-window", type=int, default=40)
    parser.add_argument("--adaptive-hp-up", type=float, default=0.5)
    parser.add_argument("--adaptive-hp-down", type=float, default=0.15)
    parser.add_argument("--out", default=_DEFAULT_OUT, help="checkpoints / tensorboard / episode CSV directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="path to a PPO .zip checkpoint to continue from")

    parser.add_argument("--n-steps", type=int, default=1024, help="rollout length per env (1024-2048 typical)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    # 2400 decisions = 120 s at 20 Hz: long enough for a real Skeletron kill.
    parser.add_argument("--max-episode-steps", type=int, default=6000)
    parser.add_argument("--time-limit-ticks", type=int, default=protocol.DEFAULT_TIME_LIMIT_TICKS)
    parser.add_argument("--save-freq", type=int, default=20000)
    parser.add_argument(
        "--decision-ticks",
        type=int,
        default=protocol.DEFAULT_DECISION_TICKS,
        help="game ticks per decision: 3 = 20 Hz (default), 2 = 30 Hz (+50%% steps/s), 1 = 60 Hz",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write TensorBoard logs under <out>/tb",
    )
    parser.add_argument("--no-progress", action="store_true", help="suppress per-rollout progress lines")
    return parser


def _summarize_progress(returns: list[float]) -> str:
    """Return a first-20%-vs-last-20% learning summary plus quintile means."""
    values = [float(r) for r in returns]
    if not values:
        return "[progress] no completed episodes were recorded"
    count = len(values)
    chunk = max(1, count // 5)
    first = float(np.mean(values[:chunk]))
    last = float(np.mean(values[-chunk:]))
    quintiles = []
    for index in range(5):
        start = min(count, index * chunk)
        end = count if index == 4 else min(count, start + chunk)
        if start >= end:
            quintiles.append(float("nan"))
        else:
            quintiles.append(float(np.mean(values[start:end])))
    quintile_text = " ".join(_fmt(q) for q in quintiles)
    return (
        f"[progress] episodes={count} first20%_mean_return={first:.3f} "
        f"last20%_mean_return={last:.3f} delta={last - first:+.3f}\n"
        f"[progress] quintile_means(1..5)= [{quintile_text}]"
    )


def _make_env(port: int, args: argparse.Namespace):
    """Factory for SubprocVecEnv; must be picklable, so it closes over plain values only."""

    def _init() -> TerrariaBossEnv:
        return TerrariaBossEnv(
            host=args.host,
            port=port,
            hp_scale=args.hp_scale,
            dmg_scale=args.dmg_scale,
            decision_ticks=args.decision_ticks,
            time_limit_ticks=args.time_limit_ticks,
            max_episode_steps=args.max_episode_steps,
            autoconnect=True,
            reconnect_timeout=10.0,
            alive_bonus=args.alive_bonus,
            time_penalty=args.time_penalty,
            w_dealt=args.w_dealt,
            w_taken=args.w_taken,
            hand_kill_bonus=args.hand_kill_bonus,
            win_bonus=args.win_bonus,
        )

    return _init


def _warm_start_from_checkpoint(model: PPO, path: str, old_dim: int) -> None:
    """Load an older PPO policy into ``model``, widening the observation input.

    The first Linear layer of both the policy and value nets had ``old_dim``
    inputs; the new env provides more. Unchanged tensors are copied, and the
    extra input columns start at zero so the initial behaviour equals the old
    policy exactly.
    """
    import torch

    old = PPO.load(path, device="cpu")
    old_state = old.policy.state_dict()
    new_state = model.policy.state_dict()
    copied = widened = 0
    for key, new_tensor in new_state.items():
        old_tensor = old_state.get(key)
        if old_tensor is None:
            continue
        if old_tensor.shape == new_tensor.shape:
            new_state[key] = old_tensor.clone()
            copied += 1
        elif (
            old_tensor.dim() == 2
            and new_tensor.dim() == 2
            and old_tensor.shape[0] == new_tensor.shape[0]
            and old_tensor.shape[1] == old_dim
        ):
            grown = torch.zeros_like(new_tensor)
            grown[:, :old_dim] = old_tensor
            new_state[key] = grown
            widened += 1
    model.policy.load_state_dict(new_state)
    print(
        f"[setup] warm start applied: copied={copied} widened={widened} "
        f"(old_obs_dim={old_dim} -> new_obs_dim={new_state['mlp_extractor.policy_net.0.weight'].shape[1]})",
        flush=True,
    )


def train(args: argparse.Namespace) -> int:
    """Run training; returns a process exit code. Kept import-safe for tests."""
    mock_threads: list = []
    env: Optional[Any] = None
    model: Optional[PPO] = None
    env_count = max(1, int(getattr(args, "envs", 1) or 1))
    port_list = [int(p) for p in str(getattr(args, "ports", "") or "").split(",") if p.strip()] or [int(args.port)]
    try:
        if args.mock:
            from .mock_game import start_mock_server as _start_mock

            port_list = []
            for i in range(env_count):
                thread, mock_port = _start_mock(
                    port=0,
                    host=args.host,
                    hp_scale=args.hp_scale,
                    seed=args.seed + i * 1000,
                    decision_ticks=args.decision_ticks,
                    time_limit_ticks=args.time_limit_ticks,
                )
                mock_threads.append(thread)
                port_list.append(mock_port)
            print(f"[setup] {len(port_list)} mock mod server(s) on {args.host}: {port_list}", flush=True)

        if env_count > len(port_list):
            raise SystemExit(
                f"--envs {env_count} needs {env_count} ports, got {len(port_list)}; "
                f"pass --ports 17555,17556,... (one running game instance per port)"
            )

        os.makedirs(args.out, exist_ok=True)
        if env_count > 1:
            from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

            env = VecMonitor(SubprocVecEnv([_make_env(p, args) for p in port_list[:env_count]]))
            print(f"[setup] parallel envs: {env_count} on ports {port_list[:env_count]}", flush=True)
        else:
            env = TerrariaBossEnv(
                host=args.host,
                port=port_list[0],
                hp_scale=args.hp_scale,
                dmg_scale=args.dmg_scale,
                decision_ticks=args.decision_ticks,
                time_limit_ticks=args.time_limit_ticks,
                max_episode_steps=args.max_episode_steps,
                autoconnect=True,
                reconnect_timeout=10.0,
                alive_bonus=args.alive_bonus,
                time_penalty=args.time_penalty,
                w_dealt=args.w_dealt,
                w_taken=args.w_taken,
                hand_kill_bonus=args.hand_kill_bonus,
                win_bonus=args.win_bonus,
            )
        tb_log = os.path.join(args.out, "tb") if args.tensorboard else None
        csv_path = os.path.join(args.out, "episodes.csv")

        model_kwargs = dict(
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            learning_rate=args.learning_rate,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [128, 128], "activation_fn": nn.Tanh},
            tensorboard_log=tb_log,
            verbose=0,
            seed=args.seed,
            device=args.device,
        )

        if args.warm_start:
            # Observation layout changed (e.g. projectile velocity added), so the
            # old checkpoint cannot be loaded directly: rebuild the policy for the
            # new input size and copy every unchanged tensor, zero-padding the
            # first-layer columns. The policy starts exactly as before and learns
            # to use the new features.
            print(f"[setup] warm start from {args.warm_start} (old obs dim {args.old_obs_dim})", flush=True)
            model = PPO("MlpPolicy", env, **model_kwargs)
            _warm_start_from_checkpoint(model, args.warm_start, args.old_obs_dim)
        elif args.resume:
            print(f"[setup] resuming from {args.resume}", flush=True)
            model = PPO.load(
                args.resume,
                env=env,
                device=args.device,
                tensorboard_log=tb_log,
                verbose=0,
            )
        else:
            model = PPO("MlpPolicy", env, **model_kwargs)

        callbacks: list[BaseCallback] = [
            TrainingMonitor(
                csv_path=csv_path,
                save_dir=args.out,
                save_freq=args.save_freq,
                print_progress=not args.no_progress,
                total_steps=args.steps,
                progress_path=os.path.join(args.out, "progress.json"),
            )
        ]
        if args.adaptive_hp:
            callbacks.append(
                AdaptiveHPCurriculumCallback(
                    hp_scale=args.adaptive_hp_start,
                    min_scale=args.adaptive_hp_min,
                    max_scale=args.adaptive_hp_max,
                    step=args.adaptive_hp_step,
                    window=args.adaptive_hp_window,
                    up_threshold=args.adaptive_hp_up,
                    down_threshold=args.adaptive_hp_down,
                )
            )
        if args.curriculum:
            curriculum = CurriculumCallback(
                start_scale=args.hp_scale_start,
                end_scale=args.hp_scale,
                total_steps=args.steps,
                ramp_fraction=args.curriculum_fraction,
                dmg_start_scale=args.dmg_scale_start,
                dmg_end_scale=args.dmg_scale,
            )
            callbacks.append(curriculum)
            print(
                f"[setup] curriculum: hp_scale {args.hp_scale_start:g} -> {args.hp_scale:g}, "
                f"dmg_scale {args.dmg_scale_start:g} -> {args.dmg_scale:g} "
                f"over first {args.curriculum_fraction * 100:.0f}% of training",
                flush=True,
            )

        print(
            f"[setup] PPO cpu n_steps={args.n_steps} batch_size={args.batch_size} "
            f"lr={args.learning_rate:g} ent_coef={args.ent_coef:g} net_arch=[128,128] "
            f"steps={args.steps} decision_ticks={args.decision_ticks} out={args.out}",
            flush=True,
        )
        start = time.monotonic()
        model.learn(
            total_timesteps=int(args.steps),
            callback=callbacks,
            reset_num_timesteps=not bool(args.resume or args.warm_start),
            tb_log_name="ppo_skeletron",
            progress_bar=False,
        )
        wall = time.monotonic() - start

        final_path = os.path.join(args.out, "ppo_skeletron_final")
        model.save(final_path)
        steps_done = int(model.num_timesteps)
        print(
            f"[result] finished: steps={steps_done} wall_time={wall:.1f}s "
            f"steps_per_sec={steps_done / max(wall, 1e-9):.1f}",
            flush=True,
        )
        print(f"[result] final_model={final_path}.zip", flush=True)

        returns: list[float] = []
        results: list[str] = []
        if os.path.exists(csv_path):
            with open(csv_path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    try:
                        returns.append(float(row["return"]))
                        results.append(row.get("result") or "")
                    except (KeyError, TypeError, ValueError):
                        continue
        if returns:
            print(_summarize_progress(returns), flush=True)
            wins = sum(1 for result in results if result == protocol.RESULT_WIN)
            if results:
                print(
                    f"[result] wins={wins}/{len(results)} win_rate={wins / len(results):.3f}",
                    flush=True,
                )
        return 0
    finally:
        if model is not None:
            try:
                vec_env = model.get_env()
                if vec_env is not None:
                    vec_env.close()
            except Exception:  # pragma: no cover - best-effort teardown
                pass
        if env is not None:
            try:
                env.close()
            except Exception:  # pragma: no cover - best-effort teardown
                pass
        for thread in mock_threads:
            try:
                thread.stop()
            except Exception:  # pragma: no cover - best-effort teardown
                pass


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
