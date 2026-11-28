# Terraria Skeletron RL -- Python learning side

Python half of the Terraria reinforcement-learning bridge.  The game half is a
tModLoader mod written by another agent; the single source of truth for the wire
contract is [`../docs/PROTOCOL.md`](../docs/PROTOCOL.md).

The task: **Skeletron, normal mode**.  The mod auto-aims and auto-fires (aiming
is *not* a policy action), so the policy only decides **movement and jump
timing**, once every 3 game ticks (20 Hz).  State is a low-dimensional vector;
CPU-only PyTorch is plenty.

```
python/                 <- this directory
  requirements.txt
  terraria_rl/
    protocol.py         newline-delimited JSON codec (stdlib only)
    obs.py              build_obs(): 76-dim float32 observation
    env.py              TerrariaBossEnv (Gymnasium, MultiDiscrete action)
    mock_game.py        fake mod server + simplified 2D fight (stdlib only)
    train_ppo.py        PPO trainer (Stable-Baselines3, CPU)
    evaluate.py         checkpoint evaluation
  tests/
    test_protocol.py  test_env.py  test_smoke_train.py
```

---

## 1. Install

```powershell
cd python
python -m pip install -r requirements.txt
```

Verified combination (CPU only): Python 3.12, torch 2.4.1+cpu, gymnasium 1.2.x,
stable-baselines3 2.7.x, tensorboard 2.16.x, numpy 1.26.x.  `torch` must be a
CPU wheel -- the network is tiny (a 128x128 MLP over a 76-dim vector) and CPU
inference is faster than GPU here.

Run the test suite (fast, no game needed; 51 tests in ~14 s on this machine):

```powershell
cd python
python -m pytest -q
```

---

## 2. Quickstart -- mock mod (no game running)

The mock speaks the real protocol on a TCP port and simulates a simplified 2D
fight (walking, gravity, jump + double jump, a dashing head, two hands that
shoot projectiles, contact/projectile damage, player 400 HP).  Training and
evaluation need nothing but Python.

Train (the mock server is started automatically on an ephemeral port):

```powershell
cd python
python -m terraria_rl.train_ppo --mock --steps 60000 --out ..\checkpoints
```

Evaluate a checkpoint against the mock:

```powershell
cd python
python -m terraria_rl.evaluate --model ..\checkpoints\ppo_skeletron_final.zip --episodes 20 --mock
```

You can also run the mock standalone (useful while debugging the real client):

```powershell
cd python
python -m terraria_rl.mock_game --port 17555 --seed 0 --hp-scale 1.0
# in another shell:
python -c "from terraria_rl.env import TerrariaBossEnv; e=TerrariaBossEnv(port=17555); o,i=e.reset(); print(o.shape, i['ep']); e.close()"
```

## 3. Quickstart -- real game

1. Load a world in Terraria with the `TerrariaRLBridge` mod enabled.  The mod
   starts listening on `127.0.0.1:17555` once the world is loaded.
2. Connect / train:

```powershell
cd python
python -m terraria_rl.train_ppo --steps 300000 --out ..\checkpoints --port 17555
```

The mod sends a `hello` immediately after `accept()`.  If the arena has not been
built yet the `hello.arena` is `null`; the Python side always sends `reset`
right after the handshake, so no special handling is needed.

If the connection drops, the env raises a clear `TerrariaConnectionError`
(episode lost, mod goes dormant) and the next `reset()` reconnects with
exponential backoff.  Nothing blocks forever: every socket read is bounded by
the env `timeout`.

---

## 4. Observation layout (76 dims, float32, clipped to [-10, 10])

Built by `obs.build_obs(state)`.  Everything is player-relative and normalised
so one policy works regardless of world coordinates.

| index | dims | field |
|---|---|---|
| 0 | 1 | `player.vx / 20` |
| 1 | 1 | `player.vy / 20` |
| 2 | 1 | `player.hp / player.maxhp` |
| 3 | 1 | `player.onGround` (0/1) |
| 4 | 1 | `clip(player.jumps_left, 0, 2) / 2` |
| 5 | 1 | `(player.y - arena.floor_y) / 600` |
| 6 | 1 | `(player.x - arena.center_x) / 600` |
| 7 | 1 | `boss.active` (0/1) |
| 8-13 | 6 | boss head: rel pos (x2) `/600`, rel vel (x2) `/20`, hp frac, alive |
| 14-19 | 6 | hand 0: same six fields |
| 20-25 | 6 | hand 1: same six fields |
| 26 | 1 | `dmg_dealt / sum(boss part maxhp)` (fraction of boss HP killed since last state) |
| 27 | 1 | `dmg_taken / player.maxhp` |
| 28-75 | 48 | 16 projectile slots x (presence flag, rel x `/600`, rel y `/600`) |

Notes:

* "rel pos" is `part.x - player.x`; "rel vel" is `part.vx - player.vx` (closing
  speed, which is what a dodging policy needs).
* Projectiles come nearest-first from the mod; padding slots are all zeros with
  a `0` presence flag.
* Missing / `null` protocol values become `0.0`; the protocol allows `null`
  where a value is unavailable.
* Arithmetic note: the brief asked for *both* "16 padded projectile slots with a
  presence flag each" *and* a total of 40-64 dims.  Sixteen 3-value slots alone
  are 48 dims, and the mandated player/head/hands/active/floor/damage fields add
  28 more (minimum 75), so 40-64 is not simultaneously satisfiable.  This
  implementation keeps every mandated field and the 16 slots and therefore lands
  at 76 dims.  Change `N_PROJ_SLOTS` in `obs.py` if you ever want a smaller
  vector.

Action space: `MultiDiscrete([3, 2])`.
`a[0] = 0/1/2` -> walk left / stand / walk right, `a[1] = 0/1` -> don't press /
press jump (rising edge; the mod synthesises one key press per `1`).

---

## 5. Reward

One function, `TerrariaBossEnv._compute_reward`:

```
reward =  w_dealt * dmg_dealt / boss_total_maxhp_at_reset
        - w_taken * dmg_taken / player_maxhp_at_reset
        - time_penalty
        + win_bonus   (win)
        - death_penalty (death)
```

Defaults: `w_dealt = 6.0`, `w_taken = 2.0`, `time_penalty = 0.002`,
`win_bonus = 10.0`, `death_penalty = 5.0`.  A full boss kill therefore pays
`+6` in shaping, plus `+10` on a win, minus a small per-step time cost.

Win detection: mod says `done=true` and `result=="win"`, **or** all boss parts
(head + both hands) report `alive=false`.  A mod-side `result=="timeout"` or the
local `max_episode_steps` cap is a **truncation**, not a termination (SB3 PPO
bootstraps through truncations correctly).

Tuning knobs (constructor args):

| knob | default | effect |
|---|---|---|
| `w_dealt` | 6.0 | aggressiveness; raise if the policy stalls/turtles |
| `w_taken` | 2.0 | survivability pressure; raise if it trades damage too eagerly |
| `time_penalty` | 0.002 | pace of the fight; too high makes it rush into damage |
| `win_bonus` / `death_penalty` | 10.0 / 5.0 | terminal signal strength |
| `hp_scale` | 1.0 | boss HP multiplier (curriculum) |
| `max_episode_steps` | 2400 | local safety cap, decisions (2400 = 120 s at 20 Hz) |
| `time_limit_ticks` | 7200 | echoed to the mod on reset (decision ticks) |

---

## 6. Training CLI

```
python -m terraria_rl.train_ppo [--mock] [--steps N] [--curriculum]
       [--port P] [--hp-scale X] [--out DIR] [--seed S] [--resume CKPT]
```

Sensible defaults: PPO `n_steps=1024`, `batch_size=256`, `gamma=0.99`,
`gae_lambda=0.95`, `lr=3e-4`, `net_arch=[128,128]` (tanh), `ent_coef=0.008`,
CPU, TensorBoard logs in `<out>/tb`.

* `--mock` -- start `mock_game` on a free ephemeral port and point the env at it.
* `--curriculum` -- ramp `hp_scale` from `--hp-scale-start` (default 0.4) to
  `--hp-scale` over the first `--curriculum-fraction` (default 0.8) of training.
  The value is applied through `reset`'s `hp_scale`, exactly like the real mod.
* `--out` -- checkpoint dir (default `../checkpoints` relative to `python/`).
  Every `--save-freq` steps writes `ppo_skeletron_<steps>.zip`; the run ends with
  `ppo_skeletron_final.zip`.
* `--resume` -- continue from a saved `.zip` (timestep counter kept).
* Per rollout one compact line is printed:
  `[ppo] steps=.. ep_rew_mean=.. ep_len_mean=.. hp_scale=.. fps=.. episodes=..`
* Every finished episode is appended to `<out>/episodes.csv`
  (`timesteps, episode, return, length, result, hp_scale`), and the run ends
  with a first-20%-vs-last-20% mean-return comparison.

## 7. Tests

```powershell
cd python
python -m pytest -q                     # everything, fast
python -m pytest tests/test_env.py -q   # env + mock only
```

`tests/test_env.py` uses the mock on ephemeral ports (no fixed port collisions)
and covers reset/step shapes, dtypes, obs dim, action encoding, timeout
truncation, reconnection after the mod restarts, and the clear-error behaviour
when the mod disconnects.  `tests/test_smoke_train.py` runs 3000 real PPO steps
through the whole code path and asserts the model file is written.

---

## 8. Protocol notes / ambiguities hit

* `time_limit_ticks` (reset command) is named "ticks" but its documented worked
  example (`7200 * 3 / 60 = 360 s`) only makes sense if it counts **decision**
  ticks.  The Python side echoes the value unchanged and treats it as decision
  ticks in the env and mock.  If the C# side actually counts game ticks, pass
  `time_limit_ticks` 3x smaller (or raise `max_episode_steps`) -- no wire change
  is needed.
* `state.tick` counts decision ticks (first state after reset is `tick=0`), which
  matches the `7200 * 3 / 60` arithmetic above.
* `dmg_dealt` is "HP lost since the previous state"; the mock accumulates it per
  game tick and reports it once per decision, exactly as the doc says.
* The mod is the TCP server and serves exactly one client at a time; the Python
  env is that client.  `close()` sends `stop` so the game goes dormant without
  closing the game-side listener.
* `hello.arena == null` on a fresh world is fine because `reset` always follows
  the handshake.
* Major-version guard: the Python codec refuses a `hello` whose
  `version` major differs from `0` (`PROTOCOL_VERSION = "0.1.0"`).

## 9. Troubleshooting

| symptom | cause / fix |
|---|---|
| `TerrariaConnectionError: could not connect ... within 5.0s` | mod not loaded / world not loaded / wrong `--port`; check the mod is listening and Windows firewall is not blocking loopback |
| `timed out waiting for a state` | mod stopped ticking (game paused? alt-tabbed?) or game-side exception; check the tModLoader log |
| `incompatible mod protocol version` | mod and Python `hello` majors differ; bump both together |
| training is slow | check `fps=` in the progress line; measured on this machine: mock env alone ~4000 decision steps/s, full CPU PPO ~510 steps/s (60k steps in ~118 s) |
