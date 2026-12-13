"""Smoke test: the package imports and a config loads."""

from __future__ import annotations

from pathlib import Path

from skeleton_actions.config import Config


def test_load_config():
    path = Path(__file__).parents[1] / "configs" / "tennis_paper.yaml"
    config = Config.load(path)
    assert config.problem == "tennis_paper"
    assert len(config.classes) == 2
    assert config.classes[0].name == "tennis"
    assert config.data.sequence_length == 70
