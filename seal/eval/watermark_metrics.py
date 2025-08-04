import torch


class WatermarkMetrics:
    """
    Wrapper for watermark-related evaluation metrics.
    """

    def __init__(self):
        self.name = "watermark_metrics"

    def ber(self, extracted: torch.Tensor, target: torch.Tensor) -> float:
        """
        Compute Bit Error Rate (BER) between predicted and ground-truth watermarks.

        Args:
            extracted (torch.Tensor): Extracted watermark, shape (B, L)
            target (torch.Tensor): Ground-truth watermark, shape (B, L)

        Returns:
            float: Bit error rate in [0, 1]
        """
        if extracted.shape != target.shape:
            raise ValueError(f"Shape mismatch: {extracted.shape} vs {target.shape}")

        predicted = extracted.round()
        truth = target.round()
        errors = (predicted != truth).sum().item()
        total = truth.numel()
        return errors / total
