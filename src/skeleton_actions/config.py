"""Typed YAML configuration for the skeleton action benchmark."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ClassSpec:
    """One class in a binary problem."""

    name: str
    directory: str


@dataclass
class DataConfig:
    """Where the skeleton data lives and how to preprocess it."""

    root: str = ".."
    sequence_length: int = 70
    min_frames: int = 10
    max_samples_per_class: int | None = None


@dataclass
class SplitConfig:
    """Subject-wise split settings."""

    strategy: str = "subject"
    test_fraction: float = 0.2
    val_fraction: float = 0.1
    seed: int = 0


@dataclass
class FeatureConfig:
    """Graph and baseline feature settings."""

    graph: str = "bone"
    temporal_windows: list[int] = field(default_factory=lambda: [5, 10])
    include_velocity: bool = True
    include_acceleration: bool = True
    wavelet: bool = False
    wavelet_scales: int = 10
    wavelet_bands: int = 3


@dataclass
class ModelConfig:
    """Model and training settings."""

    kind: str = "logreg"
    hidden: int = 64
    dropout: float = 0.3
    epochs: int = 30
    batch_size: int = 64
    lr: float = 0.001
    patience: int = 5


@dataclass
class EvalConfig:
    """Evaluation settings."""

    metric: str = "macro_f1"
    n_bootstrap: int = 1000
    cnn_seeds: int = 3


@dataclass
class OutputConfig:
    """Where artefacts are written."""

    dir: str = "results"


@dataclass
class Config:
    """Top-level experiment configuration."""

    problem: str = "tennis_paper"
    classes: list[ClassSpec] = field(default_factory=list)
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Config":
        data = data or {}
        classes = [ClassSpec(**entry) for entry in data.get("classes", [])]
        return cls(
            problem=data.get("problem", "tennis_paper"),
            classes=classes,
            data=_build(DataConfig, data.get("data", {})),
            split=_build(SplitConfig, data.get("split", {})),
            features=_build(FeatureConfig, data.get("features", {})),
            model=_build(ModelConfig, data.get("model", {})),
            evaluation=_build(EvalConfig, data.get("evaluation", {})),
            output=_build(OutputConfig, data.get("output", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)


def _build(cls: type, data: dict[str, Any]) -> Any:
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        hint = hints.get(f.name)
        if isinstance(hint, type) and dataclasses.is_dataclass(hint):
            kwargs[f.name] = _build(hint, value or {})
        else:
            kwargs[f.name] = value
    return cls(**kwargs)
