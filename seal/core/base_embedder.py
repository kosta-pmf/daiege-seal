from abc import ABC, abstractmethod
from typing import Any, Tuple

import torch
import torch.nn as nn


class BaseEmbedder(nn.Module, ABC):
    """
    Abstract base class for watermark embedding models.
    Any subclass must implement the `embed()` method.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def embed(self, input: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Any]:
        """
        Embeds a watermark into an input image or video.

        Args:
            input (Tensor): The input image or video (single image or batch).
                Shape: [N, C, H, W] for a batch of images (or video frames).
            **kwargs (dict): Optional keyword arguments that can include:
                - watermark (Tensor, optional): Watermark tensor, shape [C, H, W] or [T, C, H, W].
                - mask (Tensor, optional): Optional mask tensor to apply, shape [C, H, W] or [T, C, H, W].

        Returns:
            Tuple[Tensor, Any]:
                - First element: Watermarked image or video (same shape as input).
                - Second element: Additional output, e.g., the applied mask or other relevant data.
        """
        pass
