"""Tests for TerrariaBossEnv against the mock mod server (ephemeral ports)."""

from __future__ import annotations

import socket
import time

import numpy as np
import pytest
from gymnasium import spaces

from terraria_rl.env import TerrariaBossEnv, TerrariaConnectionError
from terraria_rl.mock_game import start_mock_server
from terraria_rl.obs import OBS_DIM, OBS_LAYOUT, build_obs


# -- fixtures ----------------------------------------------------------------


@pytest.fixture
def mock_server():
    thread, port = start_mock_server(port=0, seed=11)
    try:
        yield thread, port
    finally:
        thread.stop()


def make_env(port: int, **overrides) -> TerrariaBossEnv:
    kwargs = {
        "port": port,
        "reconnect_timeout": 3.0,
        "timeout": 5.0,
        "time_limit_ticks": 200,
        "max_episode_steps": 100,
    }
    kwargs.update(overrides)
    return TerrariaBossEnv(**kwargs)


def _closed_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


# -- observation builder -----------------------------------------------------


def test_obs_layout_is_consistent() -> None:
    cursor = 0
    for start, end in OBS_LAYOUT.values():
        assert start == cursor
        assert end > start
        cursor = end
    assert cursor == OBS_DIM


def test_obs_builder_synthetic_state() -> None:
    state = {
        "type": "state",
        "ep": 1,
        "tick": 3,
        "done": False,
        "player": {
            "x": 100.0,
            "y": 1480.0,
            "vx": 3.0,
            "vy": -2.0,
            "hp": 300,
            "maxhp": 400,
            "onGround": False,
            "jumps_left": 1,
            "dead": False,
        },
        "boss": {
            "active": True,
            "head": {"x": 700.0, "y": 1180.0, "vx": 0.0, "vy": 0.0, "hp": 100, "maxhp": 200, "alive": True},
            "hands": [
                {"x": 400.0, "y": 1180.0, "vx": 1.0, "vy": 0.0, "hp": 50, "maxhp": 100, "alive": True},
                {"x": 500.0, "y": 1180.0, "vx": 0.0, "vy": 0.0, "hp": 0, "maxhp": 100, "alive": False},
            ],
        },
        "dmg_dealt": 20.0,
        "dmg_taken": 40.0,
        "proj": [{"x": 160.0, "y": 1300.0, "vx": -1.0, "vy": 2.0, "kind": 1}],
        "arena": {"center_x": 0.0, "floor_y": 1500.0},
    }
    obs = build_obs(state)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -10.0) and np.all(obs <= 10.0)

    player_start = OBS_LAYOUT["player"][0]
    assert obs[player_start + 0] == pytest.approx(3.0 / 20.0)
    assert obs[player_start + 2] == pytest.approx(300.0 / 400.0)
    assert obs[player_start + 3] == pytest.approx(0.0)  # not on ground
    assert obs[player_start + 4] == pytest.approx(0.5)  # 1 extra jump / 2
    assert obs[player_start + 5] == pytest.approx((1480.0 - 1500.0) / 600.0)

    head_start = OBS_LAYOUT["head"][0]
    assert obs[head_start + 0] == pytest.approx((700.0 - 100.0) / 600.0)
    assert obs[head_start + 2] == pytest.approx((0.0 - 3.0) / 20.0)  # relative velocity
    assert obs[head_start + 4] == pytest.approx(0.5)
    assert obs[head_start + 5] == pytest.approx(1.0)

    hand1_start = OBS_LAYOUT["hand1"][0]
    assert obs[hand1_start + 5] == pytest.approx(0.0)  # dead hand

    proj_start = OBS_LAYOUT["projectiles"][0]
    assert obs[proj_start + 0] == pytest.approx(1.0)  # presence flag
    assert obs[proj_start + 1] == pytest.approx((160.0 - 100.0) / 600.0)
    assert obs[proj_start + 2] == pytest.approx((1300.0 - 1480.0) / 600.0)
    assert obs[proj_start + 3] == pytest.approx((-1.0 - 3.0) / 20.0)  # relative velocity
    assert obs[proj_start + 4] == pytest.approx((2.0 - -2.0) / 20.0)
    assert np.all(obs[proj_start + 5 :] == 0.0)  # remaining slots empty


def test_obs_builder_tolerates_missing_and_null_fields() -> None:
    obs = build_obs({"type": "state", "ep": 0, "tick": 0, "done": True, "result": "death",
                     "player": None, "boss": None, "dmg_dealt": None, "dmg_taken": None})
    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))


# -- env lifecycle -----------------------------------------------------------


def test_reset_shapes_and_info(mock_server) -> None:
    thread, port = mock_server
    env = make_env(port)
    try:
        obs, info = env.reset()
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        assert env.action_space.nvec.tolist() == [3, 2]
        assert env.observation_space.contains(obs)
        assert obs.shape == (OBS_DIM,)
        assert obs.dtype == np.float32
        assert info["ep"] == 1
        assert info["tick"] == 0
        assert isinstance(info["state"], dict)
        assert info["state"]["player"]["maxhp"] == 400
        assert env.connected is True
        assert env.hello is not None and env.hello["mod"] == "TerrariaRLBridge"
    finally:
        env.close()


def test_step_shapes_and_info(mock_server) -> None:
    thread, port = mock_server
    env = make_env(port)
    rng = np.random.default_rng(0)
    try:
        obs, _ = env.reset()
        for _ in range(5):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (OBS_DIM,)
            assert obs.dtype == np.float32
            assert env.observation_space.contains(obs)
            assert isinstance(reward, float) and np.isfinite(reward)
            assert isinstance(terminated, bool) and isinstance(truncated, bool)
            assert set(("state", "result", "ep", "tick")).issubset(info.keys())
            if terminated or truncated:
                break
    finally:
        env.close()


def test_timeout_truncation(mock_server) -> None:
    thread, port = mock_server
    env = make_env(port, max_episode_steps=5, time_limit_ticks=100000)
    try:
        env.reset()
        truncated = False
        steps = 0
        for _ in range(7):
            _obs, _reward, terminated, truncated, info = env.step(env.action_space.sample())
            steps += 1
            if terminated or truncated:
                break
        assert truncated is True
        assert terminated is False
        assert steps == 5
        assert info["result"] == "max_steps"
    finally:
        env.close()


def test_reset_starts_a_new_episode(mock_server) -> None:
    thread, port = mock_server
    env = make_env(port)
    try:
        _obs, info1 = env.reset()
        env.step(env.action_space.sample())
        _obs, info2 = env.reset()
        assert info1["ep"] == 1
        assert info2["ep"] == 2
        assert info2["tick"] == 0
        assert info2["state"]["dmg_dealt"] >= 0.0
    finally:
        env.close()


# -- connection handling -----------------------------------------------------


def test_autoconnect_disabled_raises_clear_error() -> None:
    env = TerrariaBossEnv(port=_closed_port(), autoconnect=False, reconnect_timeout=0.2)
    try:
        with pytest.raises(TerrariaConnectionError, match="autoconnect"):
            env.reset()
    finally:
        env.close()


def test_unreachable_mod_raises_within_reconnect_window() -> None:
    env = TerrariaBossEnv(port=_closed_port(), reconnect_timeout=0.5, timeout=1.0)
    try:
        started = time.monotonic()
        with pytest.raises(TerrariaConnectionError):
            env.reset()
        assert time.monotonic() - started < 10.0
    finally:
        env.close()


def test_step_without_reset_raises() -> None:
    env = TerrariaBossEnv(port=_closed_port(), autoconnect=False)
    try:
        with pytest.raises(TerrariaConnectionError):
            env.step(np.array([1, 0]))
    finally:
        env.close()


def test_disconnect_mid_episode_raises_clear_error(mock_server) -> None:
    thread, port = mock_server
    env = make_env(port, reconnect_timeout=1.0)
    try:
        env.reset()
        env.step(env.action_space.sample())
        thread.stop()
        with pytest.raises(TerrariaConnectionError):
            env.step(env.action_space.sample())
        assert env.connected is False
    finally:
        env.close()


def test_reconnect_after_mod_restart() -> None:
    first_thread, port = start_mock_server(port=0, seed=3)
    env = make_env(port, reconnect_timeout=6.0)
    second_thread = None
    try:
        _obs, info = env.reset()
        assert info["ep"] == 1
        first_thread.stop()

        second_thread, second_port = start_mock_server(port=port, seed=4)
        assert second_port == port
        _obs, info = env.reset()  # stale connection must be replaced
        assert info["ep"] == 2
        assert env.connected is True
        # The new connection must be fully usable.
        _obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward)
    finally:
        if second_thread is not None:
            second_thread.stop()
        env.close()
        first_thread.stop()


def test_action_encoding_mapping() -> None:
    env = TerrariaBossEnv(port=_closed_port(), autoconnect=False)
    try:
        assert env._decode_action(np.array([0, 0])) == (-1, 0)
        assert env._decode_action(np.array([1, 0])) == (0, 0)
        assert env._decode_action(np.array([2, 1])) == (1, 1)
        with pytest.raises(ValueError):
            env._decode_action(np.array([3, 0]))
        with pytest.raises(ValueError):
            env._decode_action(np.array([1, 2]))
        with pytest.raises(ValueError):
            env._decode_action(np.array([1]))
    finally:
        env.close()
