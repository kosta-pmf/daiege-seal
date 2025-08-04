"""Dummy watermark model for testing purposes."""

import torch
import torch.nn as nn


class DummyEmbedder(nn.Module):
    """Simple dummy model that mimics a watermarking embedder."""

    def __init__(self):
        super().__init__()
        # Simple conv layers for image processing
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.conv3 = nn.Conv2d(16, 1, 3, padding=1)

        # Much smaller message processing - just project to single channel spatial
        self.msg_conv = nn.Conv2d(1, 1, 1)  # 1x1 conv for message

        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, imgs: torch.Tensor, msgs: torch.Tensor) -> torch.Tensor:
        """
        Apply watermark to images using messages.

        Args:
            imgs: (B, 1, 256, 256) - grayscale images
            msgs: (B, 256) - watermark messages

        Returns:
            torch.Tensor: (B, 1, 256, 256) - watermarked images
        """
        batch_size = imgs.size(0)

        # Process image
        x = self.relu(self.conv1(imgs))
        x = self.relu(self.conv2(x))

        # Simple message processing - just take mean and add as bias
        msg_bias = msgs.mean(dim=1, keepdim=True).view(batch_size, 1, 1, 1)
        msg_bias = msg_bias.expand(-1, -1, 256, 256)

        # Apply message as a spatial bias through conv
        msg_feat = self.msg_conv(msg_bias)

        # Combine image and message features
        x = x + msg_feat

        # Final conv to get watermarked image
        out = self.tanh(self.conv3(x))

        return out
