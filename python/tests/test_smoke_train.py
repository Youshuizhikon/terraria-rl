"""Very short end-to-end PPO training run on the mock mod server."""

from __future__ import annotations

import csv
import os

from terraria_rl import train_ppo


def test_smoke_train_completes_and_saves_model(tmp_path) -> None:
    out_dir = tmp_path / "checkpoints"
    exit_code = train_ppo.main(
        [
            "--mock",
            "--steps",
            "3000",
            "--n-steps",
            "512",
            "--batch-size",
            "128",
            "--save-freq",
            "2000",
            "--out",
            str(out_dir),
            "--seed",
            "1",
            "--no-progress",
        ]
    )
    assert exit_code == 0

    final_model = out_dir / "ppo_skeletron_final.zip"
    assert final_model.exists(), f"missing final model in {list(out_dir.iterdir())}"

    episode_csv = out_dir / "episodes.csv"
    assert episode_csv.exists()
    with episode_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "smoke training recorded no episodes"
    for row in rows:
        assert float(row["return"]) == float(row["return"])  # not NaN
        assert int(row["length"]) > 0
        assert row["result"] in {"win", "death", "timeout", "max_steps", ""}

    # At least one checkpoint written by the save-frequency path.
    checkpoints = [name for name in os.listdir(out_dir) if name.startswith("ppo_skeletron_") and name.endswith(".zip")]
    assert len(checkpoints) >= 1
