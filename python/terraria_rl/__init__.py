"""Terraria RL bridge -- Python (learning) side.

The package is split so that the mock mod server and the wire codec stay
importable without the heavy learning dependencies:

* ``terraria_rl.protocol`` -- newline-delimited JSON codec (stdlib only)
* ``terraria_rl.obs``      -- fixed-size observation builder (numpy only)
* ``terraria_rl.mock_game``-- stdlib-only fake mod server (stdlib only)
* ``terraria_rl.env``      -- Gymnasium environment (gymnasium + numpy)
* ``terraria_rl.train_ppo``-- Stable-Baselines3 PPO trainer
* ``terraria_rl.evaluate`` -- policy evaluation CLI

Importing the top-level package itself only defines ``__version__``.
"""

__version__ = "0.1.0"

#: Wire protocol version this package implements (docs/PROTOCOL.md).
PROTOCOL_VERSION = "0.1.0"

__all__ = ["__version__", "PROTOCOL_VERSION"]
