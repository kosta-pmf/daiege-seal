from typing import Optional, Tuple

import cv2
import kornia.filters as KF
import numpy as np
import torch
from torch import nn
from torchvision.transforms import functional as TF


class GaussianBlur(nn.Module):
    """
    Apply Gaussian blur to an image using a random or fixed kernel size.
    """

    def __init__(self, min_kernel_size: Optional[int] = None, max_kernel_size: Optional[int] = None):
        super().__init__()
        if min_kernel_size is None or max_kernel_size is None:
            raise ValueError("min_kernel_size and max_kernel_size must be specified")
        self.min_kernel_size = min_kernel_size
        self.max_kernel_size = max_kernel_size

    def get_random_kernel_size(self, generator: Optional[torch.Generator] = None) -> int:
        k = torch.randint(self.min_kernel_size, self.max_kernel_size + 1, (1,), generator=generator).item()
        return k + 1 if k % 2 == 0 else k

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kernel_size: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        k = kernel_size if kernel_size is not None else self.get_random_kernel_size(generator)

        image = TF.gaussian_blur(image, kernel_size=[k, k])
        return image, mask

    def __repr__(self) -> str:
        return f"GaussianBlur(min_kernel_size={self.min_kernel_size}, max_kernel_size={self.max_kernel_size})"


class Brightness(nn.Module):
    """
    Randomly adjust brightness of the image (mask remains unchanged).
    """

    def __init__(self, min_factor: float, max_factor: float):
        super().__init__()
        if min_factor is None or max_factor is None:
            raise ValueError("min_factor and max_factor must be provided")

        self.min_factor = min_factor
        self.max_factor = max_factor

    def get_random_factor(self, generator: Optional[torch.Generator] = None) -> float:
        return torch.rand(1, generator=generator).item() * (self.max_factor - self.min_factor) + self.min_factor

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        factor: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        factor = factor if factor is not None else self.get_random_factor(generator=generator)

        image = TF.adjust_brightness(image, factor)
        return image, mask

    def __repr__(self) -> str:
        return f"Brightness(min_factor={self.min_factor}, max_factor={self.max_factor})"


class Contrast(nn.Module):
    """
    Adjust contrast of an image by a random or specified factor.
    """

    def __init__(self, min_factor: Optional[float] = None, max_factor: Optional[float] = None):
        super().__init__()
        if min_factor is None or max_factor is None:
            raise ValueError("min_factor and max_factor must be provided.")

        self.min_factor = min_factor
        self.max_factor = max_factor

    def get_random_factor(self, generator: Optional[torch.Generator] = None) -> float:
        return torch.rand(1, generator=generator).item() * (self.max_factor - self.min_factor) + self.min_factor

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        factor: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        factor = factor if factor is not None else self.get_random_factor(generator=generator)

        image = TF.adjust_contrast(image, factor)
        return image, mask

    def __repr__(self) -> str:
        return f"Contrast(min_factor={self.min_factor}, max_factor={self.max_factor})"


class Saturation(nn.Module):
    """
    Adjust saturation of the input image by a random or specified factor.
    """

    def __init__(self, min_factor: Optional[float] = None, max_factor: Optional[float] = None):
        super().__init__()
        if min_factor is None or max_factor is None:
            raise ValueError("min_factor and max_factor must be provided")

        self.min_factor = min_factor
        self.max_factor = max_factor

    def get_random_factor(self, generator: Optional[torch.Generator] = None) -> float:
        return torch.rand(1, generator=generator).item() * (self.max_factor - self.min_factor) + self.min_factor

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        factor: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        factor = factor if factor is not None else self.get_random_factor(generator=generator)
        image = TF.adjust_saturation(image, factor)

        return image, mask

    def __repr__(self) -> str:
        return f"Saturation(min_factor={self.min_factor}, max_factor={self.max_factor})"


class Hue(nn.Module):
    """
    Adjust hue of the input image by a random or specified factor.
    """

    def __init__(self, min_factor: Optional[float] = None, max_factor: Optional[float] = None):
        super().__init__()
        if min_factor is None or max_factor is None:
            raise ValueError("min_factor and max_factor must be provided")

        if not (-0.5 <= min_factor <= 0.5 and -0.5 <= max_factor <= 0.5):
            raise ValueError("Hue adjustment factor must be in [-0.5, 0.5]")

        self.min_factor = min_factor
        self.max_factor = max_factor

    def get_random_factor(self, generator: Optional[torch.Generator] = None) -> float:
        return torch.rand(1, generator=generator).item() * (self.max_factor - self.min_factor) + self.min_factor

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        factor: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        factor = factor if factor is not None else self.get_random_factor(generator=generator)

        image = TF.adjust_hue(image, factor)

        return image, mask

    def __repr__(self) -> str:
        return f"Hue(min_factor={self.min_factor}, max_factor={self.max_factor})"


class GaussianNoise(nn.Module):
    """
    Add Gaussian noise to an image with a given or randomly sampled standard deviation.
    """

    def __init__(self, min_std: Optional[float] = None, max_std: Optional[float] = None):
        super().__init__()
        if min_std is None or max_std is None:
            raise ValueError("min_std and max_std must be specified")

        self.min_std = min_std
        self.max_std = max_std

    def get_random_std(self, generator: Optional[torch.Generator] = None) -> float:
        return torch.rand(1, generator=generator).item() * (self.max_std - self.min_std) + self.min_std

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        std: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        std = std if std is not None else self.get_random_std(generator=generator)

        noise = torch.randn_like(image) * std
        image = image + noise

        return image, mask

    def __repr__(self) -> str:
        return f"GaussianNoise(min_std={self.min_std}, max_std={self.max_std})"


class Grayscale(nn.Module):
    """
    Convert an RGB image to grayscale using ITU-R BT.601 standard luma transform.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Apply luma transform: Y = 0.299 R + 0.587 G + 0.114 B
        grayscale = (
            0.299 * image[0:1] + 0.587 * image[1:2] + 0.114 * image[2:3]
        )
        grayscale = grayscale.expand_as(image)

        return grayscale, mask

    def __repr__(self) -> str:
        return "Grayscale()"


class MedianFilter(nn.Module):
    """
    Apply a (randomized) median filter to an image (optionally mask remains unchanged).
    """

    def __init__(
        self,
        min_kernel_size: int,
        max_kernel_size: int,
        passthrough: bool = True,
    ):
        super().__init__()
        if min_kernel_size is None or max_kernel_size is None:
            raise ValueError("Kernel size range must be specified")

        self.min_kernel_size = min_kernel_size
        self.max_kernel_size = max_kernel_size
        self.passthrough = passthrough

    def get_random_kernel_size(self, generator: Optional[torch.Generator] = None) -> int:
        k = torch.randint(self.min_kernel_size, self.max_kernel_size + 1, size=(1,), generator=generator).item()
        return k + 1 if k % 2 == 0 else k # Ensure kernel is odd

    def apply_median_filter(self, image: torch.Tensor, kernel_size: int) -> torch.Tensor:
        image_batched = image.unsqueeze(0)
        filtered = KF.median_blur(image_batched, (kernel_size, kernel_size))
        return filtered.squeeze(0)

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kernel_size: Optional[int] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        kernel_size = kernel_size or self.get_random_kernel_size(generator=generator)
        filtered = self.apply_median_filter(image, kernel_size)

        if self.passthrough:
            image = (filtered - image).detach() + image
        else:
            image = filtered

        return image, mask

    def __repr__(self) -> str:
        return f"MedianFilter(min_kernel_size={self.min_kernel_size}, max_kernel_size={self.max_kernel_size}, passthrough={self.passthrough})"


class JPEG(nn.Module):
    """
    Apply JPEG compression artifact simulation using OpenCV.
    """

    def __init__(
        self,
        min_quality: Optional[int] = None,
        max_quality: Optional[int] = None,
        passthrough: bool = True,
    ):
        super().__init__()
        if min_quality is None or max_quality is None:
            raise ValueError("Quality range must be specified")

        self.min_quality = min_quality
        self.max_quality = max_quality
        self.passthrough = passthrough

    def get_random_quality(self, generator: Optional[torch.Generator] = None) -> int:
        return torch.randint(self.min_quality, self.max_quality + 1, (1,), generator=generator).item()

    def jpeg_compress(self, image: torch.Tensor, quality: int) -> torch.Tensor:
        """
        Compress a single image using JPEG with OpenCV and return it as tensor.
        """
        if not (0 <= image.min() <= 1 and image.max() <= 1):
            raise ValueError(f"Image pixel values must be in [0, 1], got [{image.min()}, {image.max()}]")

        img_np = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        success, encoded_img = cv2.imencode('.jpg', img_np, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            raise RuntimeError("Failed to encode image with OpenCV")

        decoded_img = cv2.imdecode(encoded_img, cv2.IMREAD_COLOR)
        decoded_img = cv2.cvtColor(decoded_img, cv2.COLOR_BGR2RGB)

        return torch.from_numpy(decoded_img).permute(2, 0, 1).float() / 255.0

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        quality: Optional[int] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert image.dim() == 3, f"Expected input shape (C, H, W), got {image.shape}" # nosec B101

        image = torch.clamp(image, 0, 1)
        quality_value = quality if quality is not None else self.get_random_quality(generator)
        compressed = self.jpeg_compress(image, quality_value).to(image.device)

        if self.passthrough:
            image = (compressed - image).detach() + image
        else:
            image = compressed

        return image, mask

    def __repr__(self) -> str:
        return f"JPEG(min_quality={self.min_quality}, max_quality={self.max_quality}, passthrough={self.passthrough})"
