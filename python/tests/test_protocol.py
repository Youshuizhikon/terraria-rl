"""Tests for the newline-delimited JSON wire codec (docs/PROTOCOL.md)."""

from __future__ import annotations

import json
import socket

import pytest

from terraria_rl import protocol
from terraria_rl.protocol import (
    ConnectionClosedError,
    JsonLineReader,
    LineTooLongError,
    ProtocolError,
    build_action,
    build_ping,
    build_reset,
    build_shutdown,
    build_stop,
    decode_message,
    encode_command,
    encode_message,
    validate_hello,
    validate_state,
)


# -- encoding ----------------------------------------------------------------


def test_encode_command_roundtrip_and_newline() -> None:
    data = encode_command("reset", ep=3, hp_scale=1.0)
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 1
    decoded = decode_message(data)
    assert decoded == {"cmd": "reset", "ep": 3, "hp_scale": 1.0}


def test_encode_message_is_ascii_safe() -> None:
    data = encode_message({"type": "log", "msg": "hello"})
    assert data.decode("utf-8").strip() == '{"type":"log","msg":"hello"}'


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_encode_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ProtocolError, match="non-finite"):
        encode_command("reset", ep=1, hp_scale=bad)


def test_encode_rejects_non_finite_nested() -> None:
    with pytest.raises(ProtocolError):
        encode_message({"type": "state", "values": [1.0, {"x": float("inf")}]})


def test_encode_rejects_non_object() -> None:
    with pytest.raises(ProtocolError):
        encode_message([1, 2, 3])


def test_encode_rejects_oversized_line() -> None:
    with pytest.raises(ProtocolError, match="byte limit"):
        encode_message({"type": "log", "msg": "x" * (protocol.MAX_LINE_BYTES + 10)})


def test_encode_command_validates_cmd_string() -> None:
    with pytest.raises(ProtocolError):
        encode_command("")
    with pytest.raises(ProtocolError):
        encode_command(123)  # type: ignore[arg-type]


# -- decoding ----------------------------------------------------------------


def test_decode_tolerates_unknown_fields() -> None:
    msg = decode_message(
        '{"type":"state","ep":1,"tick":2,"done":false,"player":{},"boss":{},'
        '"future_field":123,"nested":{"a":[1,2,3]}}'
    )
    assert msg["future_field"] == 123
    assert msg["nested"] == {"a": [1, 2, 3]}


@pytest.mark.parametrize(
    "text",
    [
        '{"a": NaN}',
        '{"a": Infinity}',
        '{"a": -Infinity}',
    ],
)
def test_decode_rejects_non_finite(text: str) -> None:
    with pytest.raises(ProtocolError):
        decode_message(text)


@pytest.mark.parametrize("text", ["", "   ", "not json", "{oops}", "[1,2,3]", '"string"'])
def test_decode_rejects_malformed_or_non_object(text: str) -> None:
    with pytest.raises(ProtocolError):
        decode_message(text)


def test_decode_accepts_bytes_and_crlf() -> None:
    assert decode_message(b'{"cmd":"stop"}\r\n') == {"cmd": "stop"}


# -- JsonLineReader ----------------------------------------------------------


def test_reader_handles_partial_and_multiple_lines() -> None:
    reader = JsonLineReader()
    reader.feed(b'{"type":"log"')
    assert reader.buffered_bytes > 0
    assert reader.pop_line() is None
    reader.feed(b',"msg":"a"}\n{"cmd":"ping","t":5}\n')
    first = reader.read_message()
    second = reader.read_message()
    assert first == {"type": "log", "msg": "a"}
    assert second == {"cmd": "ping", "t": 5}


def test_reader_skips_blank_lines() -> None:
    reader = JsonLineReader()
    reader.feed(b"\n\r\n\n")
    reader.feed(b'{"cmd":"stop"}\n')
    assert reader.read_message() == {"cmd": "stop"}


def test_reader_crlf_is_stripped() -> None:
    reader = JsonLineReader()
    reader.feed(b'{"cmd":"stop"}\r\n')
    assert reader.read_message() == {"cmd": "stop"}


def test_reader_line_too_long() -> None:
    reader = JsonLineReader(max_line_bytes=16)
    reader.feed(b"x" * 17)
    with pytest.raises(LineTooLongError):
        reader.pop_line()


def test_reader_from_socket() -> None:
    left, right = socket.socketpair()
    try:
        reader = JsonLineReader(left)
        right.sendall(b'{"type":"hello"}\n')
        assert reader.read_message(timeout=1.0) == {"type": "hello"}
    finally:
        left.close()
        right.close()


def test_reader_eof_raises_connection_closed() -> None:
    left, right = socket.socketpair()
    try:
        reader = JsonLineReader(left)
        right.close()
        with pytest.raises(ConnectionClosedError):
            reader.read_message(timeout=1.0)
    finally:
        left.close()


def test_reader_timeout_raises_timeout_error() -> None:
    left, right = socket.socketpair()
    try:
        reader = JsonLineReader(left)
        with pytest.raises(TimeoutError):
            reader.read_message(timeout=0.05)
    finally:
        left.close()
        right.close()


def test_reader_without_socket_and_no_line_times_out() -> None:
    reader = JsonLineReader()
    with pytest.raises(TimeoutError):
        reader.read_message(timeout=0.01)


# -- validation --------------------------------------------------------------


def test_version_compat_rejects_other_major() -> None:
    protocol.check_version_compat("0.9.9")
    with pytest.raises(ProtocolError, match="incompatible"):
        protocol.check_version_compat("1.0.0")


def test_validate_hello() -> None:
    hello = {
        "type": "hello",
        "mod": "TerrariaRLBridge",
        "version": "0.1.0",
        "decision_ticks": 3,
        "tickrate": 60,
        "arena": None,
    }
    assert validate_hello(hello) is hello
    with pytest.raises(ProtocolError):
        validate_hello({**hello, "type": "state"})
    with pytest.raises(ProtocolError, match="missing"):
        validate_hello({"type": "hello", "version": "0.1.0"})
    with pytest.raises(ProtocolError, match="incompatible"):
        validate_hello({**hello, "version": "2.0.0"})


def test_validate_state() -> None:
    state = {
        "type": "state",
        "ep": 0,
        "tick": 0,
        "done": False,
        "result": None,
        "player": {},
        "boss": {},
        "unknown": "ignored",
    }
    assert validate_state(state) is state
    with pytest.raises(ProtocolError, match="missing"):
        validate_state({"type": "state", "ep": 0})


# -- builders ----------------------------------------------------------------


def test_build_reset_fields() -> None:
    command = build_reset(ep=7, hp_scale=0.5, decision_ticks=3, time_limit_ticks=7200)
    assert command["cmd"] == "reset"
    assert command["ep"] == 7
    assert command["hp_scale"] == 0.5
    assert json.loads(encode_message(command))["ep"] == 7


@pytest.mark.parametrize("hp_scale", [0.0, -1.0, float("nan")])
def test_build_reset_rejects_bad_scale(hp_scale: float) -> None:
    with pytest.raises(ProtocolError):
        build_reset(ep=1, hp_scale=hp_scale)


def test_build_action() -> None:
    assert build_action(-1, 0) == {"cmd": "action", "a": [-1, 0]}
    assert build_action(1, 1) == {"cmd": "action", "a": [1, 1]}
    with pytest.raises(ProtocolError):
        build_action(2, 0)
    with pytest.raises(ProtocolError):
        build_action(0, 2)


def test_build_stop_ping_shutdown() -> None:
    assert build_stop() == {"cmd": "stop"}
    assert build_ping(42) == {"cmd": "ping", "t": 42}
    assert build_shutdown() == {"cmd": "shutdown"}
