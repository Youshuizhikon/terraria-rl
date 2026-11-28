"""Wire protocol codec for the Terraria RL bridge (docs/PROTOCOL.md, v1).

Transport: TCP over IPv4 loopback.  The tModLoader mod is the server; the
Python learning side is the client.  Framing is UTF-8 newline-delimited JSON,
one object per line, maximum 64 KiB per line.

This module contains:

* ``encode_message`` / ``encode_command`` -- strict send-side encoding.  Any
  non-finite number (NaN, +Infinity, -Infinity) raises ``ProtocolError``
  *before* a single byte is written, because the protocol forbids them.
* ``decode_message`` -- tolerant receive-side decoding.  Unknown fields are
  kept (callers ignore what they do not know); NaN/Infinity are rejected.
* ``JsonLineReader`` -- an incremental line buffer that can either be fed
  manually (``feed``) or pull from an attached socket (``read_message``).
* Small validators and message builders.

Everything here is standard library only, so the mock mod server can import it
without the learning dependencies installed.
"""

from __future__ import annotations

import json
import math
import socket
import time
from typing import Any, Optional, Union

# -- Protocol constants (must match docs/PROTOCOL.md) -------------------------

PROTOCOL_VERSION = "0.1.0"
PROTOCOL_MAJOR = 0

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 17555
MAX_LINE_BYTES = 64 * 1024

DEFAULT_DECISION_TICKS = 3
DEFAULT_TICKRATE = 60
DEFAULT_TIME_LIMIT_TICKS = 7200

MOVE_VALUES = (-1, 0, 1)
JUMP_VALUES = (0, 1)

#: Result strings the mod may put on ``state.result``.
RESULT_WIN = "win"
RESULT_DEATH = "death"
RESULT_TIMEOUT = "timeout"
VALID_RESULTS = (RESULT_WIN, RESULT_DEATH, RESULT_TIMEOUT)


# -- Errors ------------------------------------------------------------------


class ProtocolError(Exception):
    """The peer sent something that violates docs/PROTOCOL.md, or we are about
    to send something that would violate it."""


class ConnectionClosedError(ProtocolError):
    """The peer closed the TCP connection while we were waiting for a line."""


class LineTooLongError(ProtocolError):
    """A physical line exceeded the 64 KiB framing limit."""


# -- Small helpers -----------------------------------------------------------


def protocol_major(version: str) -> int:
    """Return the major component of a ``hello.version`` string.

    ``"0.1.0"`` -> ``0``.  Raises ``ProtocolError`` for anything unparsable, so
    a broken version string fails loudly instead of being silently tolerated.
    """
    try:
        text = str(version).strip()
        major_text = text.split(".", 1)[0]
        return int(major_text)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"unparsable protocol version {version!r}") from exc


def check_version_compat(version: str, expected_major: int = PROTOCOL_MAJOR) -> None:
    """Refuse to talk to a mod whose major protocol version differs."""
    major = protocol_major(version)
    if major != expected_major:
        raise ProtocolError(
            f"incompatible mod protocol version {version!r}: "
            f"expected major {expected_major}, got {major}"
        )


def _finite_float(value: float) -> float:
    if not math.isfinite(value):
        raise ProtocolError(f"refusing to send non-finite number {value!r}")
    return value


def _validate_jsonable(value: Any, path: str = "$") -> None:
    """Recursively reject values that cannot be sent as strict JSON."""
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        _finite_float(value)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProtocolError(f"non-string JSON key at {path}: {key!r}")
            _validate_jsonable(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_jsonable(item, f"{path}[{index}]")
        return
    raise ProtocolError(
        f"value at {path} has non-JSON type {type(value).__name__}; "
        "convert numpy scalars/arrays to plain int/float/list first"
    )


# -- Encoding ----------------------------------------------------------------


def encode_message(obj: Any) -> bytes:
    """Encode one JSON object as a single newline-terminated UTF-8 line.

    Raises ``ProtocolError`` if ``obj`` is not a JSON object, contains a
    non-finite number, or would exceed ``MAX_LINE_BYTES``.
    """
    if not isinstance(obj, dict):
        raise ProtocolError(f"a protocol message must be a JSON object, got {type(obj).__name__}")
    _validate_jsonable(obj)
    try:
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:  # defensive; _validate_jsonable should catch first
        raise ProtocolError(f"cannot encode message: {exc}") from exc
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_LINE_BYTES:
        raise ProtocolError(
            f"encoded line is {len(encoded)} bytes, over the {MAX_LINE_BYTES} byte limit"
        )
    return encoded + b"\n"


def encode_command(cmd: str, **fields: Any) -> bytes:
    """Encode a command object ``{"cmd": cmd, **fields}`` as one wire line."""
    if not isinstance(cmd, str) or not cmd:
        raise ProtocolError("cmd must be a non-empty string")
    return encode_message({"cmd": cmd, **fields})


def send_message(sock: socket.socket, obj: Any) -> int:
    """Encode and send one message; returns the number of bytes written."""
    data = encode_message(obj)
    sock.sendall(data)
    return len(data)


# -- Decoding ----------------------------------------------------------------


def _reject_constant(token: str) -> Any:
    raise ProtocolError(f"non-finite number {token!r} is not allowed in a message")


def decode_message(data: Union[str, bytes, bytearray]) -> dict:
    """Decode one wire line (newline optional) into a ``dict``.

    Unknown fields are preserved and never rejected.  Raises ``ProtocolError``
    for empty input, invalid JSON, non-object payloads, or NaN/Infinity.
    """
    if isinstance(data, (bytes, bytearray)):
        try:
            text = bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError(f"message is not valid UTF-8: {exc}") from exc
    elif isinstance(data, str):
        text = data
    else:
        raise ProtocolError(f"cannot decode message from {type(data).__name__}")

    stripped = text.strip()
    if not stripped:
        raise ProtocolError("empty message line")
    try:
        obj = json.loads(stripped, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"invalid JSON in message: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError(f"message must be a JSON object, got {type(obj).__name__}")
    return obj


def require_fields(msg: dict, fields: tuple[str, ...], context: str = "message") -> None:
    """Raise ``ProtocolError`` listing every missing required field."""
    missing = [name for name in fields if name not in msg or msg[name] is None]
    if missing:
        raise ProtocolError(f"{context} is missing required field(s): {', '.join(missing)}")


def validate_hello(msg: dict) -> dict:
    """Validate a ``hello`` message and check protocol major-version compat."""
    if msg.get("type") != "hello":
        raise ProtocolError(f"expected a hello message, got type {msg.get('type')!r}")
    require_fields(msg, ("type", "mod", "version", "decision_ticks", "tickrate"), "hello")
    check_version_compat(str(msg["version"]))
    return msg


def validate_state(msg: dict) -> dict:
    """Validate the envelope of a ``state`` message (unknown fields tolerated)."""
    if msg.get("type") != "state":
        raise ProtocolError(f"expected a state message, got type {msg.get('type')!r}")
    require_fields(msg, ("type", "ep", "tick", "done", "player", "boss"), "state")
    return msg


# -- Message builders --------------------------------------------------------

#: Ambiguity note: docs/PROTOCOL.md calls the field ``time_limit_ticks`` but
#: its worked example (``7200 * 3 / 60 = 360 s``) only makes sense if the value
#: counts *decision* ticks, not game ticks.  We echo whatever the caller gives
#: us unchanged and treat the field as "decision ticks" everywhere in this
#: package (env.py, mock_game.py); that is the most literal reading of the
#: documented arithmetic.


def build_reset(
    ep: int,
    hp_scale: float = 1.0,
    dmg_scale: float = 1.0,
    decision_ticks: int = DEFAULT_DECISION_TICKS,
    time_limit_ticks: int = DEFAULT_TIME_LIMIT_TICKS,
) -> dict:
    """Build the ``reset`` command object (docs/PROTOCOL.md section 3)."""
    if not isinstance(ep, int) or ep < 0:
        raise ProtocolError(f"ep must be a non-negative int, got {ep!r}")
    if not math.isfinite(float(hp_scale)) or float(hp_scale) <= 0.0:
        raise ProtocolError(f"hp_scale must be a positive finite number, got {hp_scale!r}")
    if not math.isfinite(float(dmg_scale)) or float(dmg_scale) <= 0.0:
        raise ProtocolError(f"dmg_scale must be a positive finite number, got {dmg_scale!r}")
    if not isinstance(decision_ticks, int) or decision_ticks <= 0:
        raise ProtocolError(f"decision_ticks must be a positive int, got {decision_ticks!r}")
    if not isinstance(time_limit_ticks, int) or time_limit_ticks <= 0:
        raise ProtocolError(f"time_limit_ticks must be a positive int, got {time_limit_ticks!r}")
    return {
        "cmd": "reset",
        "ep": int(ep),
        "hp_scale": float(hp_scale),
        "dmg_scale": float(dmg_scale),
        "decision_ticks": int(decision_ticks),
        "time_limit_ticks": int(time_limit_ticks),
    }


def build_action(move: int, jump: int) -> dict:
    """Build the ``action`` command object.  ``move`` in {-1,0,1}, ``jump`` in {0,1}."""
    move_i = int(move)
    jump_i = int(jump)
    if move_i not in MOVE_VALUES:
        raise ProtocolError(f"action move must be one of {MOVE_VALUES}, got {move!r}")
    if jump_i not in JUMP_VALUES:
        raise ProtocolError(f"action jump must be one of {JUMP_VALUES}, got {jump!r}")
    return {"cmd": "action", "a": [move_i, jump_i]}


def build_stop() -> dict:
    return {"cmd": "stop"}


def build_ping(t: Any = 0) -> dict:
    return {"cmd": "ping", "t": t}


def build_shutdown() -> dict:
    return {"cmd": "shutdown"}


# -- Incremental line reader -------------------------------------------------


class JsonLineReader:
    """Incremental newline-delimited JSON reader.

    Two usage modes:

    1. Socket mode -- construct with a connected ``socket.socket`` and call
       :meth:`read_message`.  It blocks (respecting ``timeout``) until a full
       line arrives.
    2. Manual mode -- call :meth:`feed` with bytes and :meth:`pop_line` /
       :meth:`read_message` to drain complete lines.  Useful for tests and for
       any transport that is not a plain socket.
    """

    def __init__(
        self,
        sock: Optional[socket.socket] = None,
        max_line_bytes: int = MAX_LINE_BYTES,
    ) -> None:
        self._sock = sock
        self._max_line_bytes = int(max_line_bytes)
        self._buffer = bytearray()

    # -- manual mode -----------------------------------------------------
    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, data: bytes) -> None:
        """Append raw bytes to the internal buffer."""
        if data:
            self._buffer.extend(data)

    def pop_line(self) -> Optional[bytes]:
        """Pop one complete line (without the trailing newline) or ``None``."""
        newline_at = self._buffer.find(b"\n")
        if newline_at < 0:
            if len(self._buffer) > self._max_line_bytes:
                raise LineTooLongError(
                    f"line exceeds {self._max_line_bytes} bytes without a newline"
                )
            return None
        line = bytes(self._buffer[:newline_at])
        del self._buffer[: newline_at + 1]
        if line.endswith(b"\r"):
            line = line[:-1]
        return line

    # -- socket mode -----------------------------------------------------
    def read_message(self, timeout: Optional[float] = None) -> dict:
        """Read and decode the next JSON line.

        Raises ``ConnectionClosedError`` on EOF and ``TimeoutError`` when
        ``timeout`` elapses before a full line is available.
        """
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        while True:
            line = self.pop_line()
            if line is not None:
                if not line.strip():
                    continue  # tolerate blank keep-alive lines
                return decode_message(line)
            if self._sock is None:
                raise TimeoutError("no complete line buffered and no socket attached")
            chunk = self._recv(deadline)
            if not chunk:
                raise ConnectionClosedError("peer closed the connection")
            self.feed(chunk)

    def _recv(self, deadline: Optional[float]) -> bytes:
        assert self._sock is not None
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("timed out waiting for a protocol line")
            self._sock.settimeout(remaining)
        else:
            self._sock.settimeout(None)
        try:
            return self._sock.recv(MAX_LINE_BYTES)
        except socket.timeout as exc:
            raise TimeoutError("timed out waiting for a protocol line") from exc
