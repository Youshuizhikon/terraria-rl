"""Live game self-check.

Connects to the tModLoader bridge exactly like the trainer does, but instead of
learning it drives a *scripted* action sequence so you can verify in seconds
that the game side is wired up correctly:

* handshake carries world/player/arena,
* the observation looks sane (player grounded at 400 HP, boss head + two hands alive),
* left / right / jump actually move the character,
* the episode ends with a sensible result.

Run it after loading the training world:

    python -m terraria_rl.check_game                       # full HP boss, 300 steps
    python -m terraria_rl.check_game --hp-scale 0.2        # quick win-path test

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Optional

from . import protocol
from .env import TerrariaBossEnv, TerrariaConnectionError
from .obs import OBS_DIM

# Scripted phase lengths, in decisions (each decision = 3 game ticks = 20 Hz).
SETTLE = 10
RUN = 15
SETTLE2 = 8
LEFT = 15
JUMP = 20
SCRIPTED = SETTLE + RUN + SETTLE2 + LEFT + JUMP

STAND = (1, 0)
WALK_RIGHT = (2, 0)
WALK_LEFT = (0, 0)
JUMP_PRESS = (1, 1)


def _fmt_state(state: dict) -> str:
    p = state.get("player") or {}
    boss = state.get("boss") or {}
    head = boss.get("head") or {}
    hands = boss.get("hands") or []
    lines = [
        "  tick={tick}  done={done}  result={result}".format(
            tick=state.get("tick"), done=state.get("done"), result=state.get("result")
        ),
        "  player: pos=({:.1f},{:.1f}) vel=({:.1f},{:.1f}) hp={}/{} onGround={} jumps={}".format(
            float(p.get("x", 0)), float(p.get("y", 0)),
            float(p.get("vx", 0)), float(p.get("vy", 0)),
            p.get("hp"), p.get("maxhp"), p.get("onGround"), p.get("jumps_left"),
        ),
    ]
    parts = [("head", head)] + [("hand%d" % i, h) for i, h in enumerate(hands)]
    for name, part in parts:
        if not part:
            continue
        lines.append(
            "  {:5s}: pos=({:.1f},{:.1f}) hp={}/{} alive={}".format(
                name,
                float(part.get("x", 0)), float(part.get("y", 0)),
                part.get("hp"), part.get("maxhp"), part.get("alive"),
            )
        )
    lines.append("  dmg_dealt={} dmg_taken={} proj={}".format(
        state.get("dmg_dealt"), state.get("dmg_taken"),
        len(state.get("proj") or [])))
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the live Terraria RL bridge")
    parser.add_argument("--host", default=protocol.DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=protocol.DEFAULT_PORT)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300, help="max steps per episode")
    parser.add_argument(
        "--hp-scale", type=float, default=1.0,
        help="boss HP multiplier; use ~0.2 to also exercise the win path quickly")
    parser.add_argument(
        "--dmg-scale", type=float, default=1.0,
        help="incoming-damage multiplier (curriculum); lower it to verify the damage hook works")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    env = TerrariaBossEnv(
        host=args.host,
        port=args.port,
        hp_scale=args.hp_scale,
        dmg_scale=args.dmg_scale,
        max_episode_steps=max(args.steps, SCRIPTED + 20),
    )

    failures: list[str] = []
    notes: list[str] = []

    try:
        print("=== connecting to the mod ===")
        obs, info = env.reset()

        hello = env.hello or {}
        print("hello: mod={} version={} world={!r} player={!r} decision_ticks={}".format(
            hello.get("mod"), hello.get("version"), hello.get("world"),
            hello.get("player"), hello.get("decision_ticks")))
        arena_hello = hello.get("arena") or {}
        print("arena (handshake): center_x={} floor_y={}".format(
            arena_hello.get("center_x"), arena_hello.get("floor_y")))

        state0 = info.get("state") or {}
        print("\n=== observation at reset ===")
        print(_fmt_state(state0))
        print("obs vector: dim={} (expected {}) sample={}".format(
            len(obs), OBS_DIM, [round(float(x), 2) for x in obs[:6]]))

        if len(obs) != OBS_DIM:
            failures.append("obs dim is %d, expected %d" % (len(obs), OBS_DIM))

        p0 = state0.get("player") or {}
        boss = state0.get("boss") or {}
        hands = boss.get("hands") or []
        head0 = boss.get("head") or {}
        arena_state = state0.get("arena") or {}

        if not arena_hello:
            notes.append("handshake arena was null (normal on a fresh world - built on the first reset)")
        if not arena_state:
            failures.append("state has no arena block (the arena was never built)")
        if p0.get("maxhp", 0) < 350:
            failures.append(
                "player maxhp is %r, expected >= 400: the fixed training loadout was not applied"
                % (p0.get("maxhp"),))
        if p0.get("hp", 0) < 350:
            failures.append("player did not start the episode at full HP (%r/%r)"
                            % (p0.get("hp"), p0.get("maxhp")))
        if not p0.get("onGround"):
            failures.append("player is not on the ground right after reset (arena / spawn problem)")
        if not boss.get("active"):
            failures.append("boss.active is False after reset (Skeletron did not spawn)")
        if not head0.get("alive"):
            failures.append("boss head is not alive after reset")
        alive_hands = sum(1 for h in hands if h.get("alive"))
        if alive_hands < 2:
            failures.append("Skeletron hands are missing (%d/2 alive) - send the mod log" % alive_hands)

        floor_y = float(arena_state.get("floor_y") or 0.0)
        if floor_y > 0:
            bottom = float(p0.get("y", 0)) + 21.0  # state reports the player centre
            notes.append("player feet y=%.1f vs arena floor y=%.1f" % (bottom, floor_y))
            if bottom > floor_y + 4:
                failures.append("player is embedded below the arena floor (feet %.1f vs floor %.1f)"
                                % (bottom, floor_y))

        total_hp = int(head0.get("maxhp", 0)) + sum(int(h.get("maxhp", 0)) for h in hands)
        print("\nSkeletron part maxhp: head={} hands={} total={} (hp_scale={})".format(
            head0.get("maxhp"), [h.get("maxhp") for h in hands], total_hp, args.hp_scale))
        notes.append("authoritative total is the mod log line 'boss assembled ... totalMaxHp='")

        # ---------------------------------------------------------------- scripted phases
        print("\n=== driving scripted actions ===")
        xs: list[float] = []
        vys: list[float] = []
        early_end = False
        result = None
        total_dmg_taken = 0.0

        step = 0
        while step < args.steps:
            if step < SETTLE:
                action = STAND
            elif step < SETTLE + RUN:
                action = WALK_RIGHT
            elif step < SETTLE + RUN + SETTLE2:
                action = STAND
            elif step < SETTLE + RUN + SETTLE2 + LEFT:
                action = WALK_LEFT
            elif step < SCRIPTED:
                action = JUMP_PRESS
            else:
                action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            step += 1
            state = info.get("state") or {}
            p = state.get("player") or {}
            xs.append(float(p.get("x", 0.0)))
            vys.append(float(p.get("vy", 0.0)))
            total_dmg_taken += float(state.get("dmg_taken") or 0.0)

            if terminated or truncated:
                early_end = True
                result = state.get("result")
                print("\nepisode finished at step {}: result={} reward={:.2f}".format(
                    step, result, reward))
                print(_fmt_state(state))
                break

            if step % 100 == 0:
                print("  step {:4d}: {}".format(step, _fmt_state(state).replace("\n", " | ")))

        if step >= SCRIPTED:
            dx_right = xs[SETTLE + RUN - 1] - xs[SETTLE - 1]
            dx_left = xs[SETTLE + RUN + SETTLE2 - 1] - xs[SETTLE + RUN + SETTLE2 + LEFT - 1]
            min_vy = min(vys[SETTLE + RUN + SETTLE2 + LEFT:SCRIPTED])
            print("  walk right: dx={:.1f} px (expect > 40)".format(dx_right))
            print("  walk left : dx={:.1f} px (expect > 40)".format(dx_left))
            print("  jump      : min(vy)={:.2f} (expect < -1)".format(min_vy))
            print("  damage taken in scripted part: {:.0f} (hp_scale={:.2f}, dmg_scale={:.2f})".format(
                total_dmg_taken, args.hp_scale, args.dmg_scale))

            if dx_right <= 40:
                failures.append("right movement had no effect (control flags are not reaching the player)")
            if dx_left <= 40:
                failures.append("left movement had no effect")
            if not (min_vy < -1.0):
                failures.append("jump had no effect (velocity never went negative)")
        else:
            notes.append(
                "scripted movement test incomplete (%d/%d steps, episode ended early) - "
                "rerun with more --steps" % (step, SCRIPTED))
            if step < SETTLE + RUN:
                failures.append("episode ended before movement could be tested at all")

        if early_end and result == "death":
            notes.append("episode ended in death - normal with random actions after the scripted part")

    except TerrariaConnectionError as exc:
        print("\nCONNECTION ERROR: {}".format(exc), file=sys.stderr)
        print("Is tModLoader running with the training world loaded?", file=sys.stderr)
        print("If the game is at the main menu, enter the world first.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    finally:
        try:
            env.close()
        except Exception:
            pass

    print("\n=== verdict ===")
    for n in notes:
        print("  [note] {}".format(n))
    if failures:
        for f in failures:
            print("  [FAIL] {}".format(f))
        print("\n{} check(s) failed".format(len(failures)))
        return 1

    print("  all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
