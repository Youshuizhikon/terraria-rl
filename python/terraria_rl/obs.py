"""Fixed-size observation vector for the Skeletron fight.

``build_obs(state) -> np.ndarray`` converts one protocol ``state`` message
(docs/PROTOCOL.md section 4) into a fixed ``float32`` vector of ``OBS_DIM``
dimensions (currently **108** = 28 base features + 16 projectile slots x 5
features; it was 76 before projectile relative velocity was added).  Everything
is already normalised: coordinates are player-relative and divided by a scale in
pixels, velocities by a scale in px/tick, hit points are fractions, flags are 0/1.
Missing or ``null`` values become 0.0 (the protocol allows ``null`` where a value
is unavailable).  The final vector is clipped to ``[-10, 10]`` so the Gymnasium
``Box`` bounds are always respected.

Layout
------
============================  =====  ===========================================
index                         dims   meaning
============================  =====  ===========================================
player                         0-5  player kinematics
  [0]                               player.vx / 20
  [1]                               player.vy / 20
  [2]                               player.hp / player.maxhp          (0..1)
  [3]                               player.onGround                  (0/1)
  [4]                               clip(player.jumps_left, 0, 2) / 2
  [5]                               (player.y - arena.floor_y) / 600
arena                          6-6  (player.x - arena.center_x) / 600
boss_active                    7-7  boss.active                      (0/1)
head                          8-13  boss head, relative to the player
  [8]                               (head.x - player.x) / 600
  [9]                               (head.y - player.y) / 600
  [10]                              (head.vx - player.vx) / 20
  [11]                              (head.vy - player.vy) / 20
  [12]                              head.hp / head.maxhp             (0..1)
  [13]                              head.alive                       (0/1)
hand0                        14-19  same six fields as head
hand1                        20-25  same six fields as head
damage                       26-27  damage since the previous state
  [26]                              dmg_dealt / sum(boss part maxhp)
  [27]                              dmg_taken / player.maxhp         (0..1)
projectiles                  28-107 16 slots x 5 features, nearest first
  slot k (base = 28 + 5k):
    [base + 0]                       present                     (0/1)
    [base + 1]                       (proj.x - player.x) / 600
    [base + 2]                       (proj.y - player.y) / 600
    [base + 3]                       (proj.vx - player.vx) / 20
    [base + 4]                       (proj.vy - player.vy) / 20
============================  =====  ===========================================

Notes
-----
* Rel velocity is ``part.velocity - player.velocity`` -- "how fast the part
  closes on the player" is the quantity a dodging policy needs.
* ``jumps_left`` is clipped to ``[0, 2]`` before the ``/2`` scaling, so a mod
  reporting a large jump count (wings, cloud in a bottle) cannot explode the
  input.
* The projectile block is padded with zero slots and carries an explicit
  presence flag, so a projectile sitting exactly on the player is still
  distinguishable from an empty slot.
* Projectile REL velocity is included on purpose: with position only the policy
  can see where a skull is but not where it is heading, which is exactly what
  dodging needs (an earlier version had 3-value slots and plateaued).
* Arithmetic note: 16 five-value slots (80) plus the player/head/hands/active/
  floor/damage fields (28) lands at 108 dims.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

# -- Normalisation scales ----------------------------------------------------

POS_SCALE = 600.0  # pixels
VEL_SCALE = 20.0  # pixels per game tick
FALLBACK_PLAYER_MAXHP = 400.0

N_PROJ_SLOTS = 16
PROJ_FEATURES = 5

OBS_CLIP = 10.0

# Block boundaries, in output order.
_BLOCK_PLAYER = (0, 6)
_BLOCK_ARENA = (6, 7)
_BLOCK_BOSS_ACTIVE = (7, 8)
_BLOCK_HEAD = (8, 14)
_BLOCK_HAND0 = (14, 20)
_BLOCK_HAND1 = (20, 26)
_BLOCK_DAMAGE = (26, 28)
_BLOCK_PROJ = (28, 28 + N_PROJ_SLOTS * PROJ_FEATURES)

#: Block name -> (start index, end index) exclusive.
OBS_LAYOUT: dict[str, tuple[int, int]] = {
    "player": _BLOCK_PLAYER,
    "arena": _BLOCK_ARENA,
    "boss_active": _BLOCK_BOSS_ACTIVE,
    "head": _BLOCK_HEAD,
    "hand0": _BLOCK_HAND0,
    "hand1": _BLOCK_HAND1,
    "damage": _BLOCK_DAMAGE,
    "projectiles": _BLOCK_PROJ,
}

OBS_DIM = _BLOCK_PROJ[1]

#: Number of features per boss part block (rel pos 2, rel vel 2, hp 1, alive 1).
PART_FEATURES = 6


# -- Defensive value extraction ---------------------------------------------


def _num(value: Any, default: float = 0.0) -> float:
    """Convert a JSON value to a finite float, mapping ``null``/garbage to default."""
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _clip(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def _ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator <= 0.0:
        return default
    return _clip(numerator / denominator, 0.0, 1.0)


def _part_features(part: Optional[Mapping[str, Any]], player: Mapping[str, Any]) -> list[float]:
    """Encode one boss part: rel pos, rel vel, hp fraction, alive flag."""
    px = _num(player.get("x"))
    py = _num(player.get("y"))
    pvx = _num(player.get("vx"))
    pvy = _num(player.get("vy"))
    if not isinstance(part, Mapping):
        return [0.0] * PART_FEATURES
    x = _num(part.get("x"))
    y = _num(part.get("y"))
    vx = _num(part.get("vx"))
    vy = _num(part.get("vy"))
    hp_frac = _ratio(_num(part.get("hp")), _num(part.get("maxhp")))
    alive = 1.0 if bool(part.get("alive", False)) else 0.0
    return [
        (x - px) / POS_SCALE,
        (y - py) / POS_SCALE,
        (vx - pvx) / VEL_SCALE,
        (vy - pvy) / VEL_SCALE,
        hp_frac,
        alive,
    ]


def _boss_parts(boss: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    parts: list[Mapping[str, Any]] = []
    head = boss.get("head")
    if isinstance(head, Mapping):
        parts.append(head)
    hands = boss.get("hands")
    if isinstance(hands, (list, tuple)):
        for hand in hands:
            if isinstance(hand, Mapping):
                parts.append(hand)
    return parts


def _boss_total_maxhp(boss: Mapping[str, Any]) -> float:
    total = 0.0
    for part in _boss_parts(boss):
        total += max(0.0, _num(part.get("maxhp")))
    return total


# -- Public API --------------------------------------------------------------


def build_obs(state: Mapping[str, Any]) -> np.ndarray:
    """Build the fixed-size observation vector from one protocol ``state`` dict."""
    if not isinstance(state, Mapping):
        raise TypeError(f"state must be a mapping, got {type(state).__name__}")

    player_raw = state.get("player")
    player: Mapping[str, Any] = player_raw if isinstance(player_raw, Mapping) else {}
    boss_raw = state.get("boss")
    boss: Mapping[str, Any] = boss_raw if isinstance(boss_raw, Mapping) else {}
    arena_raw = state.get("arena")
    arena: Mapping[str, Any] = arena_raw if isinstance(arena_raw, Mapping) else {}

    px = _num(player.get("x"))
    py = _num(player.get("y"))
    pvx = _num(player.get("vx"))
    pvy = _num(player.get("vy"))
    player_maxhp = max(0.0, _num(player.get("maxhp")))
    player_hp_frac = _ratio(_num(player.get("hp")), player_maxhp)
    on_ground = 1.0 if bool(player.get("onGround", False)) else 0.0
    jumps_left = _clip(_num(player.get("jumps_left")), 0.0, 2.0) / 2.0

    floor_y = arena.get("floor_y")
    floor_offset = (py - _num(floor_y)) / POS_SCALE if floor_y is not None else 0.0
    center_x = arena.get("center_x")
    center_offset = (px - _num(center_x)) / POS_SCALE if center_x is not None else 0.0

    head = boss.get("head")
    hands = boss.get("hands")
    hand0 = hands[0] if isinstance(hands, (list, tuple)) and len(hands) > 0 else None
    hand1 = hands[1] if isinstance(hands, (list, tuple)) and len(hands) > 1 else None

    total_maxhp = _boss_total_maxhp(boss)
    dmg_dealt = _num(state.get("dmg_dealt"))
    dmg_taken = _num(state.get("dmg_taken"))
    dealt_frac = _ratio(dmg_dealt, total_maxhp)
    taken_frac = _ratio(dmg_taken, player_maxhp)

    obs = np.zeros(OBS_DIM, dtype=np.float32)

    # -- player block
    obs[0] = pvx / VEL_SCALE
    obs[1] = pvy / VEL_SCALE
    obs[2] = player_hp_frac
    obs[3] = on_ground
    obs[4] = jumps_left
    obs[5] = floor_offset

    # -- arena block
    obs[6] = center_offset

    # -- boss block
    obs[7] = 1.0 if bool(boss.get("active", False)) else 0.0
    obs[8:14] = _part_features(head, player)
    obs[14:20] = _part_features(hand0, player)
    obs[20:26] = _part_features(hand1, player)

    # -- damage block
    obs[26] = dealt_frac
    obs[27] = taken_frac

    # -- projectile block
    proj_raw = state.get("proj")
    if isinstance(proj_raw, (list, tuple)):
        base = _BLOCK_PROJ[0]
        for slot, proj in enumerate(proj_raw[:N_PROJ_SLOTS]):
            if not isinstance(proj, Mapping):
                continue
            offset = base + slot * PROJ_FEATURES
            obs[offset + 0] = 1.0
            obs[offset + 1] = (_num(proj.get("x")) - px) / POS_SCALE
            obs[offset + 2] = (_num(proj.get("y")) - py) / POS_SCALE
            obs[offset + 3] = (_num(proj.get("vx")) - pvx) / VEL_SCALE
            obs[offset + 4] = (_num(proj.get("vy")) - pvy) / VEL_SCALE

    np.clip(obs, -OBS_CLIP, OBS_CLIP, out=obs)
    return obs


def describe_obs_layout() -> str:
    """Human-readable layout table (used by README generation and debugging)."""
    lines = []
    for name, (start, end) in OBS_LAYOUT.items():
        lines.append(f"{name:>12}: [{start:>2}, {end:>2})  {end - start} dims")
    lines.append(f"{'TOTAL':>12}: {OBS_DIM} dims")
    return "\n".join(lines)


__all__ = [
    "OBS_DIM",
    "OBS_LAYOUT",
    "OBS_CLIP",
    "POS_SCALE",
    "VEL_SCALE",
    "N_PROJ_SLOTS",
    "FALLBACK_PLAYER_MAXHP",
    "build_obs",
    "describe_obs_layout",
]
