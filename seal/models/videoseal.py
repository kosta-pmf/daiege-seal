from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from turbomark.core.base_model import BaseWatermarkModel


class VideoSealModel(BaseWatermarkModel):
    """
    Wrapper around the VideoSeal TorchScript model for image and video watermarking.
    Supports input shapes: [N, C, H, W] (images), [T, C, H, W], or [N, T, C, H, W] (videos).
    """

    def __init__(
        self,
        model_path: str = "turbomark/models/ckpts/y_256b_img.jit",
        device: Optional[torch.device] = None
    ) -> None:
        """Load the model and move it to the target device."""
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(model_path).to(self.device).train(False) # nosec B614

    def to(self, device: torch.device) -> 'VideoSealModel':
        """Move model to the specified device."""
        self.device = device
        self.model = self.model.to(device)
        return self

    def embed(
        self,
        input: Tensor,
        watermark: Optional[Tensor] = None,
        is_video: bool = True,
        **kwargs
    ) -> Tuple[Tensor, Any]:
        """
        Embed a watermark into an image or video.
        Args:
            input: [B, C, H, W] for images; [T, C, H, W] or [B, T, C, H, W] for videos.
            watermark: Optional tensor.
                - For images: [B, k] where B = batch size.
                - For video: [1, k].
            is_video: Whether the input is a video.
        Returns:
            (watermarked input, used watermark message)
        """
        if not isinstance(input, Tensor):
            raise ValueError("Input must be a torch.Tensor")
        input = input.to(self.device)

        if watermark is not None:
            watermark = watermark.to(self.device)
            if is_video:
                if watermark.ndim != 2 or watermark.shape[0] != 1:
                    raise ValueError(
                        f"For video, watermark must have shape [1, k], got {watermark.shape}"
                    )
            else:
                if watermark.ndim != 2 or watermark.shape[0] != input.shape[0]:
                    raise ValueError(
                        f"For image, watermark must have shape [B, k] matching input batch. "
                        f"Got {watermark.shape} vs input {input.shape[0]}"
                    )

        output = self.model.embed(input, watermark, is_video=is_video, **kwargs)
        return output, watermark

    def extract(
        self,
        input: Tensor,
        is_video: bool = True,
        **kwargs
    ) -> Tensor:
        """
        Extract a watermark from an image or video.
        Returns:
            Extracted watermark(s) as a float tensor of shape [B, k].
        """
        if not isinstance(input, Tensor):
            raise ValueError("Input must be a torch.Tensor")
        input = input.to(self.device)

        if is_video:
            preds = self.model.detect(input, **kwargs)

            if preds.ndim != 2:
                raise ValueError(f"Unexpected shape for video preds: {preds.shape}")

            bits = preds[:, 1:] if preds.shape[1] > 256 else preds  # [T, k]
            decoded = bits.mean(dim=0, keepdim=True)  # [1, k]
            extracted = (decoded > 0).float()

        else:
            preds = self.model.detect(input, is_video=False, **kwargs)

            if preds.ndim == 4:  # [B, 1+k, H, W] or [B, k, H, W]
                bits = preds[:, 1:]  # [B, k, H, W]
                decoded = bits.mean(dim=[2, 3])  # [B, k]
            elif preds.ndim == 2:  # [B, 1+k] or [B, k]
                bits = preds[:, 1:] if preds.shape[1] > 256 else preds  # [B, k]
                decoded = bits
            else:
                raise ValueError(f"Unexpected shape for image preds: {preds.shape}")

            extracted = (decoded > 0).float()  # [B, k]

        return extracted
