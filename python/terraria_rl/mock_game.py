"""Stand-alone mock mod server -- a fake game side for the RL bridge.

This module speaks exactly the wire protocol from ``docs/PROTOCOL.md`` and
fakes a *simplified* 2D Skeletron fight, so the whole learning pipeline can be
validated with no Terraria process running.  It is standard-library only; it
imports nothing from the learning dependencies.

Physics model (deliberately simple, but non-trivial enough that a policy has to
dodge):

* the player walks left/right with acceleration, has gravity, can jump once
  from the ground plus one extra (double) jump;
* the boss head hovers above the player and periodically dashes at the
  position the player occupied when the dash started;
* both hands hover beside the head and fire slow homing-less projectiles at the
  player;
* contact and projectile hits deal damage with short invulnerability windows;
* the game-side auto-aim weapon fires at the closest alive boss part (hands
  first, then the head) at a fixed cadence -- aiming is *not* a policy action;
* the player dies at 0 HP, wins when every boss part is dead, and the episode
  times out after ``time_limit_ticks`` *decision* ticks.

The simulation is deterministic given a seed and the same sequence of actions.

Standalone usage::

    python -m terraria_rl.mock_game --port 17555

Programmatic usage (tests)::

    from terraria_rl.mock_game import start_mock_server
    thread, port = start_mock_server(port=0, seed=0)
    ...
    thread.stop()
"""

from __future__ import annotations

import argparse
import math
import random
import socket
import sys
import threading
import time
from typing import Any, Optional

from . import protocol

# -- Arena / player constants ------------------------------------------------

TICKRATE = 60
ARENA_CENTER_X = 0.0
ARENA_FLOOR_Y = 1500.0
ARENA_HALF_WIDTH = 4500.0

PLAYER_MAX_HP = 400
PLAYER_HIT_RADIUS = 16.0
PLAYER_GROUND_Y = ARENA_FLOOR_Y - 20.0  # centre of the hitbox when grounded

GRAVITY = 0.4
MAX_FALL_SPEED = 12.0
WALK_SPEED = 3.4
WALK_ACCEL = 0.35
JUMP_SPEED = 7.2
EXTRA_JUMPS = 1

# -- Boss constants ----------------------------------------------------------

HEAD_MAX_HP = 2000.0
HAND_MAX_HP = 450.0
HEAD_HOVER_Y = ARENA_FLOOR_Y - 330.0
HAND_OFFSET_X = 120.0
HAND_OFFSET_Y = -30.0
HEAD_HOVER_LERP = 0.045
HAND_HOVER_LERP = 0.12

DASH_INTERVAL = 150  # game ticks between dashes
DASH_DURATION = 42  # game ticks a dash can last
DASH_SPEED = 11.0  # px per game tick during a dash
DASH_JITTER = 20.0

CONTACT_RADIUS_HEAD = 42.0
CONTACT_RADIUS_HAND = 30.0
CONTACT_DAMAGE_HEAD = 80
CONTACT_DAMAGE_HAND = 45
PLAYER_IFRAME_CONTACT = 50

SHOOT_INTERVAL = 84  # game ticks per hand between shots
PROJ_SPEED = 7.0
PROJ_TTL = 300
PROJ_RADIUS = 16.0
PROJ_DAMAGE = 28
PLAYER_IFRAME_PROJ = 18

FIRE_INTERVAL = 16  # game ticks between auto-aim shots (game side)
SHOT_DAMAGE = 42.0

PROJ_REPORT_LIMIT = 16

_HELLO_VERSION = protocol.PROTOCOL_VERSION
_HELLO_MOD = "TerrariaRLBridge"
_MOCK_WORLD = "MockWorld"
_MOCK_PLAYER = "MockPlayer"


def _sign(value: float) -> float:
    return -1.0 if value < 0.0 else 1.0


class MockGame:
    """Simplified deterministic Skeletron fight driven one decision at a time."""

    def __init__(
        self,
        seed: int = 0,
        hp_scale: float = 1.0,
        decision_ticks: int = protocol.DEFAULT_DECISION_TICKS,
        time_limit_ticks: int = protocol.DEFAULT_TIME_LIMIT_TICKS,
        verbose: bool = False,
    ) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.default_hp_scale = float(hp_scale)
        self.default_decision_ticks = int(decision_ticks)
        self.default_time_limit_ticks = int(time_limit_ticks)
        self.verbose = bool(verbose)
        self.dormant = True
        self.ep = 0
        self.tick = 0
        self.done = True
        self.result: Optional[str] = None
        # Populated by reset().
        self.decision_ticks = int(decision_ticks)
        self.time_limit_ticks = int(time_limit_ticks)
        self.hp_scale = float(hp_scale)
        self.player: dict[str, Any] = {}
        self.head: dict[str, Any] = {}
        self.hands: list[dict[str, Any]] = []
        self.projectiles: list[dict[str, Any]] = []
        self.dmg_dealt_since_state = 0.0
        self.dmg_taken_since_state = 0.0
        self.total_dealt = 0.0
        self.total_taken = 0.0
        self.game_tick = 0
        self.fire_timer = FIRE_INTERVAL
        self.dash_cd = DASH_INTERVAL
        self.dashing = 0
        self.dash_target = (0.0, 0.0)
        self.contact_iframe = 0
        self.proj_iframe = 0

    # -- episode lifecycle ------------------------------------------------
    def reset(
        self,
        ep: int,
        hp_scale: Optional[float] = None,
        decision_ticks: Optional[int] = None,
        time_limit_ticks: Optional[int] = None,
    ) -> dict[str, Any]:
        """Start a new episode and return its first state (tick 0)."""
        self.ep = int(ep)
        self.hp_scale = float(hp_scale) if hp_scale is not None else self.default_hp_scale
        self.decision_ticks = int(decision_ticks) if decision_ticks is not None else self.default_decision_ticks
        self.time_limit_ticks = (
            int(time_limit_ticks) if time_limit_ticks is not None else self.default_time_limit_ticks
        )
        if self.decision_ticks <= 0 or self.time_limit_ticks <= 0:
            raise ValueError("decision_ticks and time_limit_ticks must be positive")
        scale = self.hp_scale

        self.player = {
            "x": ARENA_CENTER_X,
            "y": PLAYER_GROUND_Y,
            "vx": 0.0,
            "vy": 0.0,
            "hp": PLAYER_MAX_HP,
            "maxhp": PLAYER_MAX_HP,
            "onGround": True,
            "jumps_left": EXTRA_JUMPS,
            "dead": False,
        }
        self.head = {
            "x": ARENA_CENTER_X,
            "y": HEAD_HOVER_Y,
            "vx": 0.0,
            "vy": 0.0,
            "hp": HEAD_MAX_HP * scale,
            "maxhp": HEAD_MAX_HP * scale,
            "alive": True,
        }
        self.hands = [
            {
                "x": ARENA_CENTER_X - HAND_OFFSET_X,
                "y": HEAD_HOVER_Y + HAND_OFFSET_Y,
                "vx": 0.0,
                "vy": 0.0,
                "hp": HAND_MAX_HP * scale,
                "maxhp": HAND_MAX_HP * scale,
                "alive": True,
            },
            {
                "x": ARENA_CENTER_X + HAND_OFFSET_X,
                "y": HEAD_HOVER_Y + HAND_OFFSET_Y,
                "vx": 0.0,
                "vy": 0.0,
                "hp": HAND_MAX_HP * scale,
                "maxhp": HAND_MAX_HP * scale,
                "alive": True,
            },
        ]
        self.projectiles = []
        self.dmg_dealt_since_state = 0.0
        self.dmg_taken_since_state = 0.0
        self.total_dealt = 0.0
        self.total_taken = 0.0
        self.game_tick = 0
        self.fire_timer = FIRE_INTERVAL
        self.dash_cd = DASH_INTERVAL
        self.dashing = 0
        self.dash_target = (ARENA_CENTER_X, PLAYER_GROUND_Y)
        self.contact_iframe = 0
        self.proj_iframe = 0
        self.tick = 0
        self.done = False
        self.result = None
        self.dormant = False
        return self.state()

    def stop(self) -> None:
        """End the episode and go dormant (protocol ``stop`` command)."""
        self.dormant = True
        self.done = True
        self.projectiles = []
        for part in [self.head, *self.hands]:
            if part:
                part["alive"] = False
                part["hp"] = 0.0

    # -- one decision ------------------------------------------------------
    def step(self, action: list[int]) -> dict[str, Any]:
        """Advance one decision (``decision_ticks`` game ticks) and return the state."""
        if self.done or self.dormant:
            raise RuntimeError("mock episode is not running; reset first")
        move = int(action[0])
        jump = int(action[1])
        if move not in protocol.MOVE_VALUES:
            raise ValueError(f"move must be one of {protocol.MOVE_VALUES}, got {move!r}")
        if jump not in protocol.JUMP_VALUES:
            raise ValueError(f"jump must be one of {protocol.JUMP_VALUES}, got {jump!r}")

        jump_pending = jump
        for _ in range(self.decision_ticks):
            if self.done:
                break
            self._tick(move, jump_pending)
            jump_pending = 0
        self.tick += 1
        if not self.done and self.tick >= self.time_limit_ticks:
            self.done = True
            self.result = protocol.RESULT_TIMEOUT
        return self.state()

    # -- simulation internals ---------------------------------------------
    def _tick(self, move: int, jump: int) -> None:
        player = self.player
        self.game_tick += 1
        if self.contact_iframe > 0:
            self.contact_iframe -= 1
        if self.proj_iframe > 0:
            self.proj_iframe -= 1

        # --- player horizontal movement
        target_vx = move * WALK_SPEED
        if player["vx"] < target_vx:
            player["vx"] = min(target_vx, player["vx"] + WALK_ACCEL)
        else:
            player["vx"] = max(target_vx, player["vx"] - WALK_ACCEL)

        # --- jump (edge-triggered by the game side)
        if jump:
            if player["onGround"]:
                player["vy"] = -JUMP_SPEED
                player["onGround"] = False
            elif player["jumps_left"] > 0:
                player["vy"] = -JUMP_SPEED * 0.9
                player["jumps_left"] -= 1

        # --- gravity / integration
        if not player["onGround"]:
            player["vy"] = min(player["vy"] + GRAVITY, MAX_FALL_SPEED)
        player["x"] += player["vx"]
        player["y"] += player["vy"]

        # arena walls
        left_wall = ARENA_CENTER_X - ARENA_HALF_WIDTH
        right_wall = ARENA_CENTER_X + ARENA_HALF_WIDTH
        if player["x"] < left_wall:
            player["x"] = left_wall
            player["vx"] = 0.0
        elif player["x"] > right_wall:
            player["x"] = right_wall
            player["vx"] = 0.0

        # floor collision
        if player["y"] >= PLAYER_GROUND_Y:
            player["y"] = PLAYER_GROUND_Y
            player["vy"] = 0.0
            player["onGround"] = True
            player["jumps_left"] = EXTRA_JUMPS
        else:
            player["onGround"] = False

        self._tick_boss()
        self._tick_hands()
        self._tick_auto_fire()
        self._tick_projectiles()
        self._tick_contact()
        self._check_episode_end()

    def _tick_boss(self) -> None:
        head = self.head
        if not head.get("alive"):
            head["vx"] = 0.0
            head["vy"] = 0.0
            return
        if self.dashing > 0:
            dx = self.dash_target[0] - head["x"]
            dy = self.dash_target[1] - head["y"]
            dist = math.hypot(dx, dy)
            if dist <= DASH_SPEED:
                new_x, new_y = self.dash_target
                self.dashing = 0
                self.dash_cd = DASH_INTERVAL
            else:
                new_x = head["x"] + dx / dist * DASH_SPEED
                new_y = head["y"] + dy / dist * DASH_SPEED
                self.dashing -= 1
                if self.dashing <= 0:
                    self.dash_cd = DASH_INTERVAL
        else:
            target_x = self.player["x"]
            target_y = HEAD_HOVER_Y
            new_x = head["x"] + (target_x - head["x"]) * HEAD_HOVER_LERP
            new_y = head["y"] + (target_y - head["y"]) * HEAD_HOVER_LERP
            self.dash_cd -= 1
            if self.dash_cd <= 0:
                self.dashing = DASH_DURATION
                jitter = self.rng.uniform(-DASH_JITTER, DASH_JITTER)
                self.dash_target = (
                    self.player["x"] + jitter,
                    self.player["y"] + self.rng.uniform(-8.0, 8.0),
                )
        head["vx"] = new_x - head["x"]
        head["vy"] = new_y - head["y"]
        head["x"] = new_x
        head["y"] = new_y

    def _tick_hands(self) -> None:
        head = self.head
        for index, hand in enumerate(self.hands):
            if not hand.get("alive"):
                hand["vx"] = 0.0
                hand["vy"] = 0.0
                continue
            sign = -1.0 if index == 0 else 1.0
            target_x = head["x"] + sign * HAND_OFFSET_X
            target_y = head["y"] + HAND_OFFSET_Y
            new_x = hand["x"] + (target_x - hand["x"]) * HAND_HOVER_LERP
            new_y = hand["y"] + (target_y - hand["y"]) * HAND_HOVER_LERP
            hand["vx"] = new_x - hand["x"]
            hand["vy"] = new_y - hand["y"]
            hand["x"] = new_x
            hand["y"] = new_y

            # shoot at a fixed cadence (staggered per hand so it is not a wall)
            if (self.game_tick + index * (SHOOT_INTERVAL // 2)) % SHOOT_INTERVAL == 0:
                self._spawn_projectile(hand)

    def _spawn_projectile(self, hand: dict[str, Any]) -> None:
        player = self.player
        dx = player["x"] - hand["x"]
        dy = player["y"] - hand["y"]
        dist = math.hypot(dx, dy)
        if dist <= 1e-6:
            return
        angle = math.atan2(dy, dx) + self.rng.uniform(-0.08, 0.08)
        self.projectiles.append(
            {
                "x": hand["x"],
                "y": hand["y"],
                "vx": math.cos(angle) * PROJ_SPEED,
                "vy": math.sin(angle) * PROJ_SPEED,
                "kind": 1,
                "ttl": PROJ_TTL,
            }
        )

    def _tick_auto_fire(self) -> None:
        """Game-side auto-aim: hands first, then the head, fixed cadence."""
        self.fire_timer -= 1
        if self.fire_timer > 0:
            return
        self.fire_timer = FIRE_INTERVAL
        target: Optional[dict[str, Any]] = None
        for hand in self.hands:
            if hand.get("alive"):
                target = hand
                break
        if target is None and self.head.get("alive"):
            target = self.head
        if target is None:
            return
        dealt = min(SHOT_DAMAGE, max(0.0, target["hp"]))
        target["hp"] = max(0.0, target["hp"] - dealt)
        self.dmg_dealt_since_state += dealt
        self.total_dealt += dealt
        if target["hp"] <= 0.0:
            target["alive"] = False

    def _tick_projectiles(self) -> None:
        player = self.player
        alive_projectiles: list[dict[str, Any]] = []
        for proj in self.projectiles:
            proj["x"] += proj["vx"]
            proj["y"] += proj["vy"]
            proj["ttl"] -= 1
            if proj["ttl"] <= 0 or proj["y"] > ARENA_FLOOR_Y + 200.0:
                continue
            if self.proj_iframe <= 0 and math.hypot(
                proj["x"] - player["x"], proj["y"] - player["y"]
            ) < PROJ_RADIUS + PLAYER_HIT_RADIUS:
                self._damage_player(PROJ_DAMAGE, is_contact=False)
                continue
            alive_projectiles.append(proj)
        self.projectiles = alive_projectiles

    def _tick_contact(self) -> None:
        if self.contact_iframe > 0:
            return
        player = self.player
        sources: list[tuple[dict[str, Any], float, int]] = []
        if self.head.get("alive"):
            sources.append((self.head, CONTACT_RADIUS_HEAD, CONTACT_DAMAGE_HEAD))
        for hand in self.hands:
            if hand.get("alive"):
                sources.append((hand, CONTACT_RADIUS_HAND, CONTACT_DAMAGE_HAND))
        for part, radius, damage in sources:
            distance = math.hypot(part["x"] - player["x"], part["y"] - player["y"])
            if distance < radius + PLAYER_HIT_RADIUS:
                self._damage_player(damage, is_contact=True)
                return

    def _damage_player(self, amount: float, is_contact: bool) -> None:
        player = self.player
        if player.get("dead"):
            return
        applied = min(float(amount), max(0.0, float(player["hp"])))
        player["hp"] = max(0.0, player["hp"] - applied)
        self.dmg_taken_since_state += applied
        self.total_taken += applied
        if is_contact:
            self.contact_iframe = PLAYER_IFRAME_CONTACT
        else:
            self.proj_iframe = PLAYER_IFRAME_PROJ
        if player["hp"] <= 0.0:
            player["hp"] = 0.0
            player["dead"] = True
            self.done = True
            self.result = protocol.RESULT_DEATH

    def _boss_parts(self) -> list[dict[str, Any]]:
        return [self.head, *self.hands]

    def _boss_alive(self) -> bool:
        return any(part.get("alive") for part in self._boss_parts())

    def _check_episode_end(self) -> None:
        if self.done:
            return
        if not self._boss_alive():
            self.done = True
            self.result = protocol.RESULT_WIN

    # -- state serialisation ----------------------------------------------
    def state(self) -> dict[str, Any]:
        """Build the protocol ``state`` message for the current moment."""
        player = self.player
        state = {
            "type": "state",
            "ep": self.ep,
            "tick": self.tick,
            "done": bool(self.done),
            "result": self.result,
            "player": {
                "x": float(player["x"]),
                "y": float(player["y"]),
                "vx": float(player["vx"]),
                "vy": float(player["vy"]),
                "hp": int(player["hp"]),
                "maxhp": int(player["maxhp"]),
                "onGround": bool(player["onGround"]),
                "jumps_left": int(player["jumps_left"]),
                "dead": bool(player["dead"]),
            },
            "boss": {
                "active": bool(self._boss_alive()),
                "head": self._part_state(self.head),
                "hands": [self._part_state(hand) for hand in self.hands],
            },
            "dmg_dealt": float(self.dmg_dealt_since_state),
            "dmg_taken": float(self.dmg_taken_since_state),
            "proj": self._projectile_state(),
            "arena": {
                "center_x": float(ARENA_CENTER_X),
                "floor_y": float(ARENA_FLOOR_Y),
            },
        }
        self.dmg_dealt_since_state = 0.0
        self.dmg_taken_since_state = 0.0
        return state

    @staticmethod
    def _part_state(part: dict[str, Any]) -> dict[str, Any]:
        return {
            "x": float(part["x"]),
            "y": float(part["y"]),
            "vx": float(part["vx"]),
            "vy": float(part["vy"]),
            "hp": float(part["hp"]),
            "maxhp": float(part["maxhp"]),
            "alive": bool(part["alive"]),
        }

    def _projectile_state(self) -> list[dict[str, Any]]:
        player = self.player
        ordered = sorted(
            self.projectiles,
            key=lambda proj: math.hypot(proj["x"] - player["x"], proj["y"] - player["y"]),
        )
        return [
            {
                "x": round(proj["x"], 3),
                "y": round(proj["y"], 3),
                "vx": round(proj["vx"], 3),
                "vy": round(proj["vy"], 3),
                "kind": int(proj["kind"]),
            }
            for proj in ordered[:PROJ_REPORT_LIMIT]
        ]

    def episode_summary(self) -> dict[str, Any]:
        """Build the optional ``episode_end`` summary message."""
        return {
            "type": "episode_end",
            "ep": self.ep,
            "result": self.result,
            "ticks": self.tick,
            "dealt": float(self.total_dealt),
            "taken": float(self.total_taken),
            "player_hp": int(self.player.get("hp", 0)),
        }


# -- Mock mod server ---------------------------------------------------------


class MockServerThread(threading.Thread):
    """A threaded mock of the tModLoader bridge (TCP server).

    The thread accepts exactly one client at a time and serves commands until
    the client disconnects; then it goes back to accepting.  ``stop()`` shuts
    the listener down and interrupts a connected client.
    """

    def __init__(
        self,
        host: str = protocol.DEFAULT_HOST,
        port: int = 0,
        hp_scale: float = 1.0,
        seed: int = 0,
        decision_ticks: int = protocol.DEFAULT_DECISION_TICKS,
        time_limit_ticks: int = protocol.DEFAULT_TIME_LIMIT_TICKS,
        verbose: bool = False,
    ) -> None:
        super().__init__(name="MockModServer", daemon=True)
        self.host = host
        self.hp_scale = float(hp_scale)
        self.seed = int(seed)
        self.decision_ticks = int(decision_ticks)
        self.time_limit_ticks = int(time_limit_ticks)
        self.verbose = bool(verbose)
        self._stop_event = threading.Event()
        self._client: Optional[socket.socket] = None
        self._client_lock = threading.Lock()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._listener.bind((self.host, int(port)))
            self._listener.listen(1)
            self._listener.settimeout(0.1)
        except OSError:
            self._listener.close()
            raise
        bound = self._listener.getsockname()
        self.port = int(bound[1])

    # -- lifecycle --------------------------------------------------------
    def run(self) -> None:  # noqa: D401 - thread entry point
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _address = self._listener.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                if self._stop_event.is_set():
                    conn.close()
                    break
                with self._client_lock:
                    self._client = conn
                try:
                    self._serve_client(conn)
                finally:
                    with self._client_lock:
                        self._client = None
                    try:
                        conn.close()
                    except OSError:
                        pass
        finally:
            try:
                self._listener.close()
            except OSError:
                pass

    def stop(self, timeout: float = 5.0) -> None:
        """Stop accepting, drop the current client, and join the thread."""
        self._stop_event.set()
        with self._client_lock:
            client = self._client
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                client.close()
            except OSError:
                pass
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    # -- serving ----------------------------------------------------------
    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[mock_game] {message}", file=sys.stderr, flush=True)

    def _serve_client(self, conn: socket.socket) -> None:
        game = MockGame(
            seed=self.seed,
            hp_scale=self.hp_scale,
            decision_ticks=self.decision_ticks,
            time_limit_ticks=self.time_limit_ticks,
            verbose=self.verbose,
        )
        try:
            protocol.send_message(
                conn,
                {
                    "type": "hello",
                    "mod": _HELLO_MOD,
                    "version": _HELLO_VERSION,
                    "world": _MOCK_WORLD,
                    "player": _MOCK_PLAYER,
                    "decision_ticks": self.decision_ticks,
                    "tickrate": TICKRATE,
                    "arena": {
                        "center_x": float(ARENA_CENTER_X),
                        "floor_y": float(ARENA_FLOOR_Y),
                    },
                },
            )
        except OSError:
            return

        reader = protocol.JsonLineReader(conn)
        while not self._stop_event.is_set():
            try:
                msg = reader.read_message(timeout=0.1)
            except TimeoutError:
                continue
            except protocol.ConnectionClosedError:
                return
            except protocol.ProtocolError as exc:
                self._log(f"ignoring malformed line: {exc}")
                continue
            except OSError:
                return
            try:
                should_close = self._dispatch(conn, game, msg)
            except OSError:
                return
            if should_close:
                return

    def _send(self, conn: socket.socket, message: dict[str, Any]) -> None:
        protocol.send_message(conn, message)

    def _dispatch(self, conn: socket.socket, game: MockGame, msg: dict[str, Any]) -> bool:
        """Handle one command; return True when the connection should close."""
        cmd = msg.get("cmd")
        if cmd == "reset":
            try:
                ep = int(msg.get("ep", game.ep + 1))
                hp_scale = msg.get("hp_scale", self.hp_scale)
                decision_ticks = msg.get("decision_ticks", self.decision_ticks)
                time_limit_ticks = msg.get("time_limit_ticks", self.time_limit_ticks)
                state = game.reset(
                    ep=ep,
                    hp_scale=float(hp_scale) if hp_scale is not None else None,
                    decision_ticks=int(decision_ticks) if decision_ticks is not None else None,
                    time_limit_ticks=int(time_limit_ticks) if time_limit_ticks is not None else None,
                )
            except (TypeError, ValueError) as exc:
                self._log(f"bad reset payload: {exc}")
                self._send(conn, {"type": "log", "level": "warn", "msg": f"bad reset payload: {exc}"})
                return False
            self._send(conn, {"type": "ack", "cmd": "reset", "ep": ep})
            self._send(
                conn,
                {
                    "type": "log",
                    "level": "info",
                    "msg": f"mock episode {ep} started hp_scale={game.hp_scale:.3f}",
                },
            )
            self._send(conn, state)
            return False

        if cmd == "action":
            action = msg.get("a")
            if not isinstance(action, (list, tuple)) or len(action) != 2:
                self._log(f"bad action payload: {action!r}")
                self._send(conn, {"type": "log", "level": "warn", "msg": "bad action payload"})
                return False
            if game.done or game.dormant:
                self._send(conn, {"type": "log", "level": "warn", "msg": "action ignored: episode not running"})
                return False
            try:
                state = game.step([int(action[0]), int(action[1])])
            except (TypeError, ValueError, RuntimeError) as exc:
                self._log(f"bad action: {exc}")
                self._send(conn, {"type": "log", "level": "warn", "msg": f"bad action: {exc}"})
                return False
            self._send(conn, state)
            if state["done"]:
                self._send(conn, game.episode_summary())
            return False

        if cmd == "stop":
            game.stop()
            self._send(conn, {"type": "ack", "cmd": "stop"})
            return False

        if cmd == "ping":
            self._send(conn, {"type": "pong", "t": msg.get("t")})
            return False

        if cmd == "shutdown":
            self._send(conn, {"type": "ack", "cmd": "shutdown"})
            game.stop()
            return True

        self._log(f"unknown command: {cmd!r}")
        self._send(conn, {"type": "log", "level": "warn", "msg": f"unknown command {cmd!r}"})
        return False


def start_mock_server(
    port: int = 0,
    host: str = protocol.DEFAULT_HOST,
    hp_scale: float = 1.0,
    seed: int = 0,
    decision_ticks: int = protocol.DEFAULT_DECISION_TICKS,
    time_limit_ticks: int = protocol.DEFAULT_TIME_LIMIT_TICKS,
    verbose: bool = False,
) -> tuple[MockServerThread, int]:
    """Start the mock mod server in a background thread.

    Pass ``port=0`` for a free ephemeral port (the bound port is returned).
    Returns ``(thread, port)``; call ``thread.stop()`` when done.
    """
    thread = MockServerThread(
        host=host,
        port=port,
        hp_scale=hp_scale,
        seed=seed,
        decision_ticks=decision_ticks,
        time_limit_ticks=time_limit_ticks,
        verbose=verbose,
    )
    thread.start()
    return thread, thread.port


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Mock Terraria RL bridge mod server (no game needed).")
    parser.add_argument("--port", type=int, default=protocol.DEFAULT_PORT, help="TCP port to bind (0 = ephemeral)")
    parser.add_argument("--host", default=protocol.DEFAULT_HOST)
    parser.add_argument("--hp-scale", type=float, default=1.0, help="fallback boss HP multiplier if reset omits it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decision-ticks", type=int, default=protocol.DEFAULT_DECISION_TICKS)
    parser.add_argument("--time-limit-ticks", type=int, default=protocol.DEFAULT_TIME_LIMIT_TICKS)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    try:
        thread, port = start_mock_server(
            port=args.port,
            host=args.host,
            hp_scale=args.hp_scale,
            seed=args.seed,
            decision_ticks=args.decision_ticks,
            time_limit_ticks=args.time_limit_ticks,
            verbose=args.verbose,
        )
    except OSError as exc:
        print(f"[mock_game] cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    print(
        f"[mock_game] mock mod listening on {args.host}:{port} "
        f"(boss hp scale {args.hp_scale:g}, seed {args.seed}); Ctrl+C to stop",
        flush=True,
    )
    try:
        while thread.is_alive():
            thread.join(0.5)
    except KeyboardInterrupt:
        print("[mock_game] stop requested", flush=True)
    finally:
        thread.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
