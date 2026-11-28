"""Evaluate a trained PPO policy on the Terraria Skeletron bridge.

Examples::

    cd python
    python -m terraria_rl.evaluate --model ..\\checkpoints\\ppo_skeletron_final.zip --episodes 20 --mock
    python -m terraria_rl.evaluate --model ..\\checkpoints\\ppo_skeletron_final.zip --episodes 10 --port 17555

Prints win rate, mean return and mean episode length.  Uses the mock mod server
when ``--mock`` is passed, otherwise connects to the real game mod.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from typing import Any, Optional

import numpy as np

try:
    from stable_baselines3 import PPO
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise SystemExit(
        "stable-baselines3 is required for evaluation: python -m pip install stable-baselines3"
    ) from exc

from . import protocol
from .env import TerrariaBossEnv
from .mock_game import start_mock_server


def evaluate(
    model_path: str,
    episodes: int = 20,
    mock: bool = True,
    host: str = protocol.DEFAULT_HOST,
    port: int = protocol.DEFAULT_PORT,
    hp_scale: float = 1.0,
    seed: int = 0,
    max_episode_steps: int = 1000,
    time_limit_ticks: int = protocol.DEFAULT_TIME_LIMIT_TICKS,
    decision_ticks: int = protocol.DEFAULT_DECISION_TICKS,
    dmg_scale: float = 1.0,
    deterministic: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run ``episodes`` evaluation episodes and return summary statistics."""
    mock_thread = None
    env: Optional[TerrariaBossEnv] = None
    server_port = int(port)
    try:
        if mock:
            mock_thread, server_port = start_mock_server(
                port=0,
                host=host,
                hp_scale=hp_scale,
                seed=seed,
                time_limit_ticks=time_limit_ticks,
                decision_ticks=decision_ticks,
            )
            if verbose:
                print(f"[eval] mock mod server listening on {host}:{server_port}", flush=True)

        env = TerrariaBossEnv(
            host=host,
            port=server_port,
            hp_scale=hp_scale,
            dmg_scale=dmg_scale,
            decision_ticks=decision_ticks,
            time_limit_ticks=time_limit_ticks,
            max_episode_steps=max_episode_steps,
            autoconnect=True,
            reconnect_timeout=10.0,
        )
        model = PPO.load(model_path, device="cpu")
        if verbose:
            print(f"[eval] loaded {model_path}; episodes={episodes} deterministic={deterministic}", flush=True)

        returns: list[float] = []
        lengths: list[int] = []
        results: list[str] = []
        damages: list[float] = []
        hands_killed: list[int] = []
        for episode in range(1, int(episodes) + 1):
            obs, _info = env.reset()
            total = 0.0
            steps = 0
            result: Optional[str] = None
            done = False
            dmg_total = 0.0
            hands_dead = [False, False]
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
                result = info.get("result")
                state = getattr(env, "_last_state", None)
                if isinstance(state, dict):
                    try:
                        dmg_total += float(state.get("dmg_dealt") or 0.0)
                    except (TypeError, ValueError):
                        pass
                    boss = state.get("boss")
                    hands = boss.get("hands") if isinstance(boss, dict) else None
                    if isinstance(hands, (list, tuple)):
                        for index, hand in enumerate(hands[:2]):
                            if isinstance(hand, dict) and not bool(hand.get("alive", True)):
                                hands_dead[index] = True
                done = bool(terminated or truncated)
            returns.append(total)
            lengths.append(steps)
            results.append(str(result))
            damages.append(dmg_total)
            hands_killed.append(sum(hands_dead))
            if verbose:
                print(
                    f"[eval] episode {episode:>3}: return={total:8.2f} length={steps:>5} "
                    f"result={result} dmg_dealt={dmg_total:7.0f} hands_down={sum(hands_dead)}",
                    flush=True,
                )

        wins = sum(1 for result in results if result == protocol.RESULT_WIN)
        summary = {
            "episodes": int(episodes),
            "wins": wins,
            "win_rate": wins / max(1, int(episodes)),
            "mean_return": float(np.mean(returns)) if returns else float("nan"),
            "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
            "mean_damage_dealt": float(np.mean(damages)) if damages else float("nan"),
            "total_hands_killed": int(sum(hands_killed)),
            "episodes_with_hand_kill": int(sum(1 for count in hands_killed if count > 0)),
            "result_counts": dict(Counter(results)),
            "returns": returns,
            "lengths": lengths,
            "damages": damages,
            "hands_killed": hands_killed,
        }
        if verbose:
            print(
                f"[eval] SUMMARY episodes={summary['episodes']} "
                f"win_rate={summary['win_rate']:.3f} "
                f"mean_return={summary['mean_return']:.2f} "
                f"mean_length={summary['mean_length']:.1f} "
                f"mean_damage_dealt={summary['mean_damage_dealt']:.0f} "
                f"hand_kill_episodes={summary['episodes_with_hand_kill']} "
                f"results={summary['result_counts']}",
                flush=True,
            )
        return summary
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # pragma: no cover - best-effort teardown
                pass
        if mock_thread is not None:
            mock_thread.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO checkpoint on the Terraria Skeletron bridge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="path to a PPO .zip checkpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--mock", action="store_true", help="auto-start the mock mod server")
    parser.add_argument("--host", default=protocol.DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    parser.add_argument("--hp-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=6000)
    parser.add_argument("--decision-ticks", type=int, default=protocol.DEFAULT_DECISION_TICKS)
    parser.add_argument("--dmg-scale", type=float, default=1.0)
    parser.add_argument("--time-limit-ticks", type=int, default=protocol.DEFAULT_TIME_LIMIT_TICKS)
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use deterministic actions",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    model_path = args.model
    if not os.path.exists(model_path) and not model_path.endswith(".zip"):
        candidate = model_path + ".zip"
        if os.path.exists(candidate):
            model_path = candidate
    if not os.path.exists(model_path):
        print(f"[eval] model not found: {args.model}", file=__import__("sys").stderr)
        return 1
    evaluate(
        model_path=model_path,
        episodes=args.episodes,
        mock=args.mock,
        host=args.host,
        port=args.port,
        hp_scale=args.hp_scale,
        seed=args.seed,
        decision_ticks=args.decision_ticks,
        dmg_scale=args.dmg_scale,
        max_episode_steps=args.max_episode_steps,
        time_limit_ticks=args.time_limit_ticks,
        deterministic=args.deterministic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
