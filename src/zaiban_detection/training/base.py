from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar


@dataclass
class BaseTrainConfig:
    """Common fields for training scripts."""

    dataset_dir: str
    output_dir: str


ConfigT = TypeVar("ConfigT", bound=BaseTrainConfig)


class BaseTrainer(ABC, Generic[ConfigT]):
    """Base class for concrete training implementations in scripts."""

    def __init__(self, cfg: ConfigT):
        self.cfg = cfg

    def validate(self) -> None:
        if not self.cfg.dataset_dir:
            raise ValueError("dataset_dir 不能为空")
        if not self.cfg.output_dir:
            raise ValueError("output_dir 不能为空")
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"dataset_dir 不存在: {self.dataset_dir}")

    @property
    def dataset_dir(self) -> Path:
        return Path(self.cfg.dataset_dir).expanduser()

    @property
    def output_dir(self) -> Path:
        return Path(self.cfg.output_dir).expanduser()

    @abstractmethod
    def run(self) -> None:
        """Run the concrete training task."""
