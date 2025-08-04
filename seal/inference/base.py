from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str                        # "float32", "float16", "int64", ...
    shape: Tuple[Optional[int], ...]  # None for dynamic dims (e.g., batch/time)

@dataclass(frozen=True)
class ModelSignature:
    inputs: List[TensorSpec]
    outputs: List[TensorSpec]

class InferenceEngine(ABC):
    """
    Base class for all inference engines.
    Accepts/returns dicts of numpy arrays on *host* memory.
    """
    def __init__(self, model_path: str, signature: ModelSignature):
        self.model_path = model_path
        self.signature = signature

    @abstractmethod
    def run(self, inputs: Mapping[str, np.ndarray | torch.Tensor]) -> Dict[str, np.ndarray | torch.Tensor]:
        """Single forward pass. Names must match signature."""
        pass

    def close(self):  # optional: release contexts/streams
        pass
