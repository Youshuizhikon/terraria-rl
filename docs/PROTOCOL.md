# Terraria RL Bridge — Wire Protocol v1

This document is the **single source of truth** for the contract between:

- the tModLoader mod `TerrariaRLBridge` (C#, the "game side"), and
- the Python trainer / Gymnasium environment (the "learning side").

Both sides must be implemented against this document. If something here is
ambiguous, fix this document first, then the code.

---

## 1. Transport

| Property | Value |
|---|---|
| Protocol | TCP over IPv4 loopback |
| Bind address | `127.0.0.1:17555` (mod is the **server**) |
| Client | Python connects (exactly **one** client at a time) |
| Framing | UTF-8, newline (`\n`) delimited JSON objects, one object per line |
| Max line length | 64 KiB (both sides must tolerate it) |

The mod starts listening when a world is loaded. If no Python client is
connected, the mod is completely dormant: it must not move the player, must not
tick the boss, must not change time of day or spawn rates. The player can keep
playing normally.

If the Python client disconnects mid-episode, the mod ends the episode
internally and returns to dormant state.

---

## 2. Handshake

Immediately after `accept()`, the mod sends:

```json
{"type":"hello","mod":"TerrariaRLBridge","version":"0.1.0",
 "world":"MyWorld","player":"MyChar","decision_ticks":2,"tickrate":60,
 "arena":{"center_x":1234.0,"floor_y":1500.0}}
```

- `decision_ticks`: game ticks per decision (60 ticks = 1 s). Default 3; the trainer uses 2 (= 30 Hz).
- `tickrate`: 60.
- `arena` is present only after the arena has been built; on a fresh world it is
  `null` and Python must send `reset` first.

---

## 3. Commands — Python → mod

Every line is one JSON object.

### `reset` — start a new episode

```json
{"cmd":"reset","ep":7,"hp_scale":1.0,"dmg_scale":1.0,"decision_ticks":2,"time_limit_ticks":7200}
```

| field | type | default | meaning |
|---|---|---|---|
| `ep` | int | required | episode counter, echoed back |
| `hp_scale` | float | 1.0 | multiply *all* boss parts' `lifeMax` by this (curriculum) |
| `dmg_scale` | float | 1.0 | multiply all incoming player damage by this (curriculum; Master mode needs it) |
| `decision_ticks` | int | 3 | override decision interval (the trainer uses 2 = 30 Hz) |
| `time_limit_ticks` | int | 7200 | mod-side hard stop, counted in **decision ticks**; the mod converts to game ticks as `time_limit_ticks × decision_ticks` (7200 × 2 / 60 = 240 s). Ends the episode with `result:"timeout"`. |

The mod must, on reset:

1. Ensure the arena exists (build it on first use; reuse afterwards).
2. Move the player to the arena start position, full HP, clear debuffs/buffs it
   set itself, reset velocity.
3. If the player is dead, revive it.
4. Set time of day to night and freeze it there.
5. Despawn every NPC/projectile left over from the previous episode.
6. Spawn a fresh `SkeletronHead` (hands included) scaled by `hp_scale`.
7. Reply with `ack` and then the first `state` (`tick = 0`).

```json
{"type":"ack","cmd":"reset","ep":7}
```

### `action` — one decision

```json
{"cmd":"action","a":[1,0]}
```

`a` is a fixed-length array:

| index | name | values | meaning |
|---|---|---|---|
| 0 | `move` | `-1, 0, 1` | walk left / stand / walk right |
| 1 | `jump` | `0, 1` | **1 = rising-edge press**, i.e. "press the jump key now" |

Semantics:

- The action is latched: the mod applies it until the next `action` arrives, so
  a slow client does not freeze the player.
- `jump` is edge-triggered by the mod: `1` produces exactly **one key press per
  decision** (`controlJump = true` for one game tick, then released for the rest
  of the decision interval). Sending `1` on several consecutive decisions
  therefore produces one press each — that is how the policy bunny-hops.
- Aiming and firing are **not** policy actions. The mod's execution layer
  auto-aims at the closest alive boss part (hands first, then the head) and fires
  its fixed weapon at a fixed cadence (~6 shots/s). See `README.md` for the
  rationale.
- The mod also owns one **double jump** per airtime (implemented in
  `BridgePlayer`/`RlSession.PostUpdatePlayer`): a jump press while airborne and
  not already rising from the vanilla jump becomes an extra jump. `jumps_left`
  in the observation reports whether that is still available.

### `stop` — end the episode and go dormant

```json
{"cmd":"stop"}
```

Despawn boss, restore normal time flow, stop overriding input. The mod stays
listening for the next `reset`. Reply: `{"type":"ack","cmd":"stop"}`.

### `ping`

```json
{"cmd":"ping","t":12345}
```

Reply: `{"type":"pong","t":12345}`.

### `shutdown` — unload the training session and close the socket

Reply `{"type":"ack","cmd":"shutdown"}`, then close the connection.

---

## 4. Messages — mod → Python

### `state` — one observation

Sent **once per received `action`**, plus the first state right after `reset`.
The bridge is strictly request/response: after emitting a state the mod waits for
the action belonging to it and never emits another state before that. This matters
because a PPO trainer spends a moment updating after every rollout; without
request/response the game would keep running during that pause and the client
would accumulate a growing backlog of stale observations.

The one exception: if the episode terminates (win / death / timeout) while the
client is not asking, the mod sends that single final state with `done=true` and
then stays silent until the next `reset`.

```json
{
  "type": "state",
  "ep": 7,
  "tick": 42,
  "done": false,
  "result": null,
  "player": {
    "x": 1600.0, "y": 1480.5,
    "vx": 3.1, "vy": -1.2,
    "hp": 380, "maxhp": 400,
    "onGround": true,
    "jumps_left": 1,
    "dead": false
  },
  "boss": {
    "active": true,
    "head": {"x": 1800.0, "y": 1300.0, "vx": 0.0, "vy": 0.0, "hp": 10000, "maxhp": 11220, "alive": true},
    "hands": [
      {"x": 1700.0, "y": 1250.0, "vx": 0.0, "vy": 0.0, "hp": 1500, "maxhp": 1989, "alive": true},
      {"x": 1900.0, "y": 1250.0, "vx": 0.0, "vy": 0.0, "hp": 1500, "maxhp": 1989, "alive": true}
    ]
  },
  "dmg_dealt": 12.0,
  "dmg_taken": 0.0,
  "proj": [
    {"x": 1750.0, "y": 1350.0, "vx": -6.0, "vy": 2.0, "kind": 1}
  ],
  "arena": {"center_x": 1234.0, "floor_y": 1500.0}
}
```

Field notes:

- All coordinates are **world pixels**, same space as `Terraria.Player.position`
  and `Terraria.NPC.position`. For entities the mod reports their **centre**
  (`position + size * 0.5`).
- `x, y` for the player are the centre of the player hitbox.
- `dmg_dealt`: sum over all boss parts of HP lost since the previous `state`.
- `dmg_taken`: player HP lost since the previous `state` (includes shield/defense
  reduction already applied).
- `jumps_left`: remaining extra jumps (double jump / wings). `0` when none.
- `boss.active` is `false` when no boss is alive and the episode is finished.
- `proj`: up to 16 hostile projectiles, sorted by distance to the player, that
  are within 1200 px of the player. `kind` is a coarse class: `1 = other`.
  An empty array is normal.
- `done` is `true` exactly once, on the final state of the episode, and then
  `result` is one of `"win" | "death" | "timeout"`. After that the mod sends no
  further states until the next `reset`.
- A final state is also a normal state: it still carries a full observation.

### `episode_end` — optional end-of-episode summary (may be omitted)

```json
{"type":"episode_end","ep":7,"result":"win","ticks":812,
 "dealt":15198.0,"taken":210.0,"player_hp":380}
```

Python must not depend on it; `done`/`result` in `state` is authoritative.

### `log` — diagnostics

```json
{"type":"log","level":"info","msg":"arena built at (1200,1500)"}
```

Python should forward these to its own logger at debug level.

---

## 5. Episode lifecycle

```
python connect ──► hello
python reset  ──► ack, state(tick=0, done=false)      (sent once the boss is assembled)
                  state(tick=1)   ◄── after action #0
                  state(tick=2)   ◄── after action #1
                  ...
                  state(tick=N, done=true, result="win"|"death"|"timeout")
python reset  ──► ack, state(tick=0, done=false)   (next episode)
...
python stop   ──► ack                 (mod dormant, socket stays open)
python shutdown ──► ack, close
```

- Episodes are strictly sequential; one `reset` at a time.
- `reset` in the middle of a running episode is allowed and restarts it.
- The mod never sends a `state` for episode `E` after sending a state with
  `done=true` for `E`.
- `ep` in `state` must equal the `ep` from the `reset` that started it.

---

## 6. Robustness rules

- Python must be able to start **after** the mod is already listening, and must
  reconnect automatically (retry with backoff) if the connection drops.
- The mod must never block the game's main thread on socket I/O. Socket work
  happens on a background thread; game state is exchanged through a lock-free /
  locked handoff, never by touching `Terraria.*` off-thread.
- Malformed input lines are logged and ignored; they must never crash the game.
- If the Python client stops answering for more than 30 s while an episode is
  running, the mod ends the episode (`result:"timeout"`) and goes dormant.
- Numbers are JSON numbers; `NaN`/`Infinity` must never be emitted. Use `null`
  where a value is genuinely unavailable (Python converts to 0).

---

## 7. Versioning

Bump `version` in `hello` for any breaking change. Python refuses to talk to a
mod whose major version differs.
