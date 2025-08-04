from abc import ABC, abstractmethod
from typing import Any, Tuple

import torch
import torch.nn as nn


class BaseExtractor(nn.Module, ABC):
    """
    Abstract base class for all watermark extraction models.
    Any subclass must implement the `extract()` method.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def extract(self, input: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Any]:
        """
        Extracts a watermark from a possibly watermarked input.

        Args:
            input (Tensor): Input image or video with watermark.
                Shape: [N, C, H, W] for a batch of images (or video frames).
            **kwargs (dict): Optional keyword arguments that can include:
                - mask (Tensor, optional): Optional mask tensor, shape [C, H, W] or [T, C, H, W].
                - additional_info (Any, optional): Any other relevant data or configurations for extraction.

        Returns:
            Tuple[Tensor, Any]:
                - First element: Extracted watermark (e.g., binary mask, bit vector, or latent representation).
                - Second element: Optional additional output, e.g., the applied mask or other info.
        """
        pass
