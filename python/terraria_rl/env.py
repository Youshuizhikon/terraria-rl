"""Gymnasium environment wrapping the Terraria RL bridge TCP protocol.

The environment is a client of the tModLoader mod described by
``docs/PROTOCOL.md``.  It owns the socket, the episode counter and the reward
shaping; the mod owns the game.

Action space
------------
``MultiDiscrete([3, 2])``:
    ``action[0]`` is 0/1/2 meaning walk left / stand / walk right.
    ``action[1]`` is 0/1 meaning "no jump" / "press jump now" (the mod
    synthesises a one-tick key press, so this is a rising edge, never a hold).

Observation space
-----------------
``Box(-10, 10, (OBS_DIM,), float32)`` built by :func:`terraria_rl.obs.build_obs`
(see that module for the documented layout).

Reward (one function, :meth:`TerrariaBossEnv._compute_reward`)
--------------------------------------------------------------
``reward = w_dealt * dmg_dealt / boss_total_maxhp
          - w_taken * dmg_taken / player_maxhp
          - time_penalty
          + (win_bonus if win else 0)
          - (death_penalty if death else 0)``

where ``boss_total_maxhp`` is the sum of every boss part's ``maxhp`` at
episode reset (so the term is in "fraction of the boss killed this decision"),
and ``player_maxhp`` is the player's max HP at reset.  Win detection is either
the mod reporting ``done=true`` with ``result == "win"``, or all boss parts
being dead in the state.  Timeouts (mod-side ``result == "timeout"`` or the
local ``max_episode_steps`` cap) are *truncations*, not terminations.

Connection behaviour
--------------------
* ``reset()`` (re)connects with exponential backoff if needed.
* ``step()`` raises :class:`TerrariaConnectionError` if the mod disconnects; it
  never blocks forever (every read has a timeout).
* ``close()`` best-effort sends ``stop`` so the game goes dormant.
"""

from __future__ import annotations

import logging
import socket
import time
from typing import Any, Mapping, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import protocol
from .obs import OBS_CLIP, OBS_DIM, build_obs

LOGGER = logging.getLogger("terraria_rl.env")

FALLBACK_MAXHP = 400.0


class TerrariaConnectionError(RuntimeError):
    """The mod is unreachable, the socket dropped, or the mod stopped answering."""


def _num(value: Any, default: float = 0.0) -> float:
    """Finite float conversion that maps ``null`` and garbage to a default."""
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


class TerrariaBossEnv(gym.Env):
    """A single-episode Gymnasium environment for the Skeletron fight."""

    metadata = {"render_modes": [], "render_fps": protocol.DEFAULT_TICKRATE}

    def __init__(
        self,
        host: str = protocol.DEFAULT_HOST,
        port: int = protocol.DEFAULT_PORT,
        timeout: float = 30.0,
        hp_scale: float = 1.0,
        dmg_scale: float = 1.0,
        decision_ticks: int = protocol.DEFAULT_DECISION_TICKS,
        time_limit_ticks: int = protocol.DEFAULT_TIME_LIMIT_TICKS,
        # 6000 decisions x 3 game ticks / 60 Hz = 300 s of fighting. The real
        # Skeletron needs ~70-110 s at this loadout, so anything smaller would
        # truncate every episode before it could be won.
        max_episode_steps: int = 6000,
        w_dealt: float = 6.0,
        w_taken: float = 2.0,
        time_penalty: float = 0.0,
        alive_bonus: float = 0.001,
        win_bonus: float = 30.0,
        hand_kill_bonus: float = 2.0,
        death_penalty: float = 5.0,
        autoconnect: bool = True,
        reconnect_timeout: float = 5.0,
        connect_retry_base_delay: float = 0.1,
        connect_retry_max_delay: float = 1.0,
        max_malformed_lines: int = 8,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__()
        if port <= 0 or port > 65535:
            raise ValueError(f"port must be in 1..65535, got {port!r}")
        if decision_ticks <= 0:
            raise ValueError("decision_ticks must be positive")
        if time_limit_ticks <= 0:
            raise ValueError("time_limit_ticks must be positive")
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive or None")

        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.hp_scale = float(hp_scale)
        self.dmg_scale = float(dmg_scale)
        self.decision_ticks = int(decision_ticks)
        self.time_limit_ticks = int(time_limit_ticks)
        self.max_episode_steps = max_episode_steps
        self.w_dealt = float(w_dealt)
        self.w_taken = float(w_taken)
        self.time_penalty = float(time_penalty)
        self.alive_bonus = float(alive_bonus)
        self.win_bonus = float(win_bonus)
        self.hand_kill_bonus = float(hand_kill_bonus)
        self.death_penalty = float(death_penalty)
        self.autoconnect = bool(autoconnect)
        self.reconnect_timeout = float(reconnect_timeout)
        self.connect_retry_base_delay = float(connect_retry_base_delay)
        self.connect_retry_max_delay = float(connect_retry_max_delay)
        self.max_malformed_lines = int(max_malformed_lines)
        self.log = logger or LOGGER

        self.observation_space = spaces.Box(
            low=-OBS_CLIP, high=OBS_CLIP, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(np.array([3, 2], dtype=np.int64))

        self._sock: Optional[socket.socket] = None
        self._reader: Optional[protocol.JsonLineReader] = None
        self._connected = False
        self._hello: Optional[dict[str, Any]] = None
        self._ep_counter = 0
        self._current_ep = 0
        self._step_count = 0
        self._last_state: Optional[dict[str, Any]] = None
        self._boss_total_maxhp_at_reset = 0.0
        self._player_maxhp_at_reset = FALLBACK_MAXHP
        self._prev_hands_alive: list[bool] = []

    # -- connection management -------------------------------------------
    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def hello(self) -> Optional[dict[str, Any]]:
        return self._hello

    def _close_socket(self) -> None:
        sock, self._sock = self._sock, None
        self._reader = None
        self._connected = False
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _mark_disconnected(self) -> None:
        if self._connected:
            self.log.warning("mod connection lost")
        self._close_socket()

    def connect(self) -> None:
        """Connect (or reconnect) to the mod, retrying with exponential backoff."""
        self._close_socket()
        deadline = time.monotonic() + max(0.0, self.reconnect_timeout)
        delay = max(0.01, self.connect_retry_base_delay)
        last_error: Optional[BaseException] = None
        while True:
            remaining = deadline - time.monotonic()
            connect_timeout = max(0.2, min(self.timeout, remaining if remaining > 0.0 else 0.2))
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=connect_timeout)
                sock.settimeout(self.timeout)
                reader = protocol.JsonLineReader(sock)
                try:
                    hello_raw = reader.read_message(timeout=self.timeout)
                except (TimeoutError, protocol.ProtocolError, OSError):
                    raise
                hello = protocol.validate_hello(hello_raw)
                self._sock = sock
                self._reader = reader
                self._connected = True
                self._hello = hello
                self.log.info(
                    "connected to mod=%r version=%r world=%r player=%r",
                    hello.get("mod"),
                    hello.get("version"),
                    hello.get("world"),
                    hello.get("player"),
                )
                return
            except protocol.ProtocolError as exc:
                # A protocol/version mismatch will not fix itself by retrying.
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                raise TerrariaConnectionError(f"mod handshake failed: {exc}") from exc
            except (OSError, TimeoutError) as exc:
                last_error = exc
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                if time.monotonic() >= deadline:
                    raise TerrariaConnectionError(
                        f"could not connect to the mod at {self.host}:{self.port} "
                        f"within {self.reconnect_timeout:.1f}s: {last_error}"
                    ) from last_error
                time.sleep(delay)
                delay = min(delay * 2.0, self.connect_retry_max_delay)

    def _send(self, message: Mapping[str, Any]) -> None:
        if self._sock is None or not self._connected:
            raise TerrariaConnectionError("not connected to the mod")
        try:
            data = protocol.encode_message(dict(message))
        except protocol.ProtocolError:
            raise
        try:
            self._sock.sendall(data)
        except OSError as exc:
            self._mark_disconnected()
            raise TerrariaConnectionError(
                f"failed to send {message.get('cmd')!r} to the mod: {exc}"
            ) from exc

    def _next_message(self, timeout: float) -> dict[str, Any]:
        """Read the next non-log message, skipping diagnostics; clear errors on drop."""
        if self._reader is None or not self._connected:
            raise TerrariaConnectionError("not connected to the mod")
        deadline = time.monotonic() + max(0.0, timeout)
        malformed = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TerrariaConnectionError(
                    f"timed out after {timeout:.1f}s waiting for a message from the mod"
                )
            try:
                msg = self._reader.read_message(timeout=remaining)
            except TimeoutError as exc:
                raise TerrariaConnectionError(
                    f"timed out after {timeout:.1f}s waiting for a message from the mod "
                    f"(mod stalled at {self.host}:{self.port})"
                ) from exc
            except protocol.ConnectionClosedError as exc:
                self._mark_disconnected()
                raise TerrariaConnectionError(
                    "the mod closed the socket (mid-episode disconnect); "
                    "the episode is lost and reset() will reconnect"
                ) from exc
            except protocol.ProtocolError as exc:
                malformed += 1
                if malformed > self.max_malformed_lines:
                    raise TerrariaConnectionError(
                        f"mod sent {malformed} malformed lines in a row; last error: {exc}"
                    ) from exc
                self.log.warning("ignoring malformed line from mod: %s", exc)
                continue
            except OSError as exc:
                self._mark_disconnected()
                raise TerrariaConnectionError(f"socket error while reading from the mod: {exc}") from exc

            if msg.get("type") == "log":
                self.log.debug("[mod %s] %s", msg.get("level", "info"), msg.get("msg", ""))
                continue
            return msg

    def _wait_for(
        self,
        poll,
        description: str,
        timeout: Optional[float] = None,
    ) -> Any:
        """Read messages until ``poll(msg)`` returns a non-None value."""
        total = self.timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + max(0.0, total)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TerrariaConnectionError(f"timed out waiting for {description}")
            msg = self._next_message(remaining)
            result = poll(msg)
            if result is not None:
                return result
            self.log.debug(
                "ignoring %r message while waiting for %s", msg.get("type"), description
            )

    def _wait_ack(self, cmd: str, ep: Optional[int] = None, timeout: Optional[float] = None) -> dict:
        def poll(msg: dict) -> Optional[dict]:
            if msg.get("type") != "ack" or msg.get("cmd") != cmd:
                return None
            echoed = msg.get("ep")
            if ep is not None and echoed is not None:
                try:
                    if int(echoed) != int(ep):
                        self.log.warning(
                            "ack for %s echoed ep=%r, expected %r", cmd, echoed, ep
                        )
                        return None
                except (TypeError, ValueError):
                    return None
            return msg

        return self._wait_for(poll, f"ack for {cmd!r}", timeout)

    def _read_state(self, ep: int, timeout: Optional[float] = None) -> dict[str, Any]:
        def poll(msg: dict) -> Optional[dict]:
            if msg.get("type") != "state":
                return None
            try:
                state = protocol.validate_state(msg)
            except protocol.ProtocolError as exc:
                raise TerrariaConnectionError(f"mod sent an invalid state message: {exc}") from exc
            try:
                state_ep = int(state.get("ep"))
            except (TypeError, ValueError):
                raise TerrariaConnectionError(f"state has non-integer ep: {state.get('ep')!r}")
            if state_ep != ep:
                self.log.warning("dropping state for ep=%s while waiting for ep=%s", state_ep, ep)
                return None
            return state

        return self._wait_for(poll, f"state for episode {ep}", timeout)

    # -- gym API ----------------------------------------------------------
    def set_hp_scale(self, hp_scale: float) -> None:
        """Set the boss HP multiplier used by the *next* reset (curriculum hook)."""
        value = float(hp_scale)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"hp_scale must be a positive finite number, got {hp_scale!r}")
        self.hp_scale = value

    def set_dmg_scale(self, dmg_scale: float) -> None:
        """Set the incoming-damage multiplier used by the *next* reset (curriculum hook)."""
        value = float(dmg_scale)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"dmg_scale must be a positive finite number, got {dmg_scale!r}")
        self.dmg_scale = value

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        super().reset(seed=seed)
        if options:
            if "hp_scale" in options:
                self.set_hp_scale(options["hp_scale"])
            if "dmg_scale" in options:
                self.set_dmg_scale(options["dmg_scale"])
            if "time_limit_ticks" in options:
                self.time_limit_ticks = int(options["time_limit_ticks"])

        self._ep_counter += 1
        ep = self._ep_counter

        if self._sock is None or not self._connected:
            if not self.autoconnect:
                raise TerrariaConnectionError(
                    "not connected to the mod and autoconnect=False; call connect() first"
                )
            self.connect()

        try:
            return self._start_episode(ep)
        except TerrariaConnectionError:
            self.log.warning("reset failed on the current connection; reconnecting once")
            self._close_socket()
            if not self.autoconnect:
                raise
            self.connect()
            return self._start_episode(ep)

    def _start_episode(self, ep: int):
        command = protocol.build_reset(
            ep=ep,
            hp_scale=self.hp_scale,
            dmg_scale=self.dmg_scale,
            decision_ticks=self.decision_ticks,
            time_limit_ticks=self.time_limit_ticks,
        )
        self._send(command)
        self._wait_ack("reset", ep)
        state = self._read_state(ep)
        self._current_ep = ep
        self._step_count = 0
        self._last_state = state

        player = state.get("player")
        player = player if isinstance(player, Mapping) else {}
        boss = state.get("boss")
        boss = boss if isinstance(boss, Mapping) else {}
        total = 0.0
        parts = []
        head = boss.get("head")
        if isinstance(head, Mapping):
            parts.append(head)
        hands = boss.get("hands")
        if isinstance(hands, (list, tuple)):
            parts.extend(hand for hand in hands if isinstance(hand, Mapping))
        for part in parts:
            total += max(0.0, _num(part.get("maxhp")))
        self._boss_total_maxhp_at_reset = total if total > 0.0 else 1.0
        self._player_maxhp_at_reset = max(1.0, _num(player.get("maxhp"), FALLBACK_MAXHP))
        self._prev_hands_alive = []

        obs = build_obs(state)
        info = {
            "state": state,
            "result": state.get("result"),
            "ep": ep,
            "tick": int(_num(state.get("tick"))),
            "hp_scale": self.hp_scale,
        }
        return obs, info

    def step(self, action):
        if self._sock is None or not self._connected:
            raise TerrariaConnectionError("step() called before a successful reset()")

        move, jump = self._decode_action(action)
        self._send(protocol.build_action(move, jump))
        try:
            state = self._read_state(self._current_ep)
        except TerrariaConnectionError as exc:
            # A stall must not kill a long training run. Reconnect and report the
            # episode as truncated; the next reset() starts a fresh one.
            self.log.warning("connection problem during step (%s); reconnecting and truncating the episode", exc)
            self._mark_disconnected()
            self._close_socket()
            try:
                self.connect()
            except TerrariaConnectionError:
                raise
            last = self._last_state if isinstance(self._last_state, dict) else {}
            obs = build_obs(last) if last else np.zeros(OBS_DIM, dtype=np.float32)
            info = {
                "state": last,
                "result": protocol.RESULT_TIMEOUT if hasattr(protocol, "RESULT_TIMEOUT") else "timeout",
                "ep": self._current_ep,
                "tick": int(_num(last.get("tick"))),
                "steps": self._step_count,
                "dmg_dealt": 0.0,
                "dmg_taken": 0.0,
                "win": False,
                "hp_scale": self.hp_scale,
                "stalled": True,
            }
            return obs, 0.0, False, True, info

        self._last_state = state
        self._step_count += 1

        reward, terminated, truncated, result = self._compute_reward(state)
        obs = build_obs(state)
        info = {
            "state": state,
            "result": result,
            "ep": self._current_ep,
            "tick": int(_num(state.get("tick"))),
            "steps": self._step_count,
            "dmg_dealt": _num(state.get("dmg_dealt")),
            "dmg_taken": _num(state.get("dmg_taken")),
            "win": result == protocol.RESULT_WIN,
            "hp_scale": self.hp_scale,
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # -- internals --------------------------------------------------------
    def _decode_action(self, action: Any) -> tuple[int, int]:
        try:
            raw = np.asarray(action).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cannot interpret action {action!r}: {exc}") from exc
        if raw.size != 2:
            raise ValueError(f"action must have 2 components, got {raw.size}: {action!r}")
        try:
            move_index = int(raw[0])
            jump = int(raw[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"action components must be integers: {action!r}") from exc
        if move_index not in (0, 1, 2):
            raise ValueError(
                f"action[0] must be 0/1/2 (left/stand/right), got {move_index}"
            )
        if jump not in protocol.JUMP_VALUES:
            raise ValueError(f"action[1] must be 0/1, got {jump}")
        return move_index - 1, jump

    def _all_boss_parts_dead(self, state: Mapping[str, Any]) -> bool:
        boss = state.get("boss")
        if not isinstance(boss, Mapping):
            return False
        head = boss.get("head")
        hands = boss.get("hands")
        if not isinstance(head, Mapping) or not isinstance(hands, (list, tuple)):
            return False
        parts = [head, *hands]
        if not parts:
            return False
        if any("alive" not in part for part in parts):
            return False
        return not any(bool(part.get("alive", False)) for part in parts)

    def _compute_reward(
        self, state: Mapping[str, Any]
    ) -> tuple[float, bool, bool, Optional[str]]:
        """The single reward-shaping function; see the module docstring for the formula."""
        player = state.get("player")
        player = player if isinstance(player, Mapping) else {}
        dmg_dealt = max(0.0, _num(state.get("dmg_dealt")))
        dmg_taken = max(0.0, _num(state.get("dmg_taken")))
        boss_total = self._boss_total_maxhp_at_reset or 1.0
        player_maxhp = self._player_maxhp_at_reset or FALLBACK_MAXHP

        reward = self.w_dealt * (dmg_dealt / boss_total)
        reward -= self.w_taken * (dmg_taken / player_maxhp)
        # Surviving one more step must PAY, not cost. With a negative time penalty
        # an untrained policy in Master mode learns that dying quickly is optimal
        # (it saves the penalty and the incoming damage).
        reward += self.alive_bonus
        reward -= self.time_penalty

        # Extra credit for destroying a hand: the second phase (head shooting
        # skulls) only happens once the hands are gone, so this gives the policy
        # a reachable intermediate goal instead of only "survive".
        boss = state.get("boss")
        hands = boss.get("hands") if isinstance(boss, Mapping) else None
        if isinstance(hands, (list, tuple)):
            alive_now = [bool(h.get("alive", False)) if isinstance(h, Mapping) else False for h in hands]
            if len(alive_now) == len(self._prev_hands_alive) and alive_now:
                newly_dead = sum(1 for before, now in zip(self._prev_hands_alive, alive_now) if before and not now)
                if newly_dead:
                    reward += self.hand_kill_bonus * newly_dead
            self._prev_hands_alive = alive_now

        done = bool(state.get("done", False))
        result = state.get("result")
        result_str = str(result) if result is not None else None
        boss_dead_win = self._all_boss_parts_dead(state) and not bool(player.get("dead"))

        terminated = False
        truncated = False

        if done:
            if result_str == protocol.RESULT_DEATH:
                terminated = True
                reward -= self.death_penalty
            elif result_str == protocol.RESULT_TIMEOUT:
                truncated = True
            elif result_str == protocol.RESULT_WIN or boss_dead_win:
                terminated = True
                reward += self.win_bonus
                result_str = protocol.RESULT_WIN
            else:
                # done=true with no/unknown result: treat as a terminal step.
                terminated = True
        elif boss_dead_win:
            terminated = True
            reward += self.win_bonus
            result_str = protocol.RESULT_WIN

        if (
            not terminated
            and not truncated
            and self.max_episode_steps is not None
            and self._step_count >= self.max_episode_steps
        ):
            truncated = True
            result_str = "max_steps"

        return reward, terminated, truncated, result_str

    # -- teardown ---------------------------------------------------------
    def close(self) -> None:
        if self._sock is not None and self._connected:
            try:
                self._send(protocol.build_stop())
                self._wait_ack("stop", timeout=min(2.0, self.timeout))
            except (TerrariaConnectionError, protocol.ProtocolError):
                pass
            finally:
                self._close_socket()
        else:
            self._close_socket()
        super().close()

    def __enter__(self) -> "TerrariaBossEnv":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = ["TerrariaBossEnv", "TerrariaConnectionError"]
