from __future__ import annotations

from abc import ABC, abstractmethod


class Exporter(ABC):
    @abstractmethod
    def export(self, model_or_path, model_name: str, example_inputs: tuple, output_dir: str) -> None:
        pass
