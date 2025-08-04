from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.transforms.functional as F


class Identity(nn.Module):
    """
    Identity transform that returns the input image and optional mask unchanged.
    Useful as a placeholder or when no augmentation is needed.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return image, mask

    def __repr__(self) -> str:
        return "Identity()"


class Rotate(nn.Module):
    """
    Apply a random rotation to an image (and optional mask).
    """

    def __init__(
        self,
        min_angle: Optional[int] = None,
        max_angle: Optional[int] = None,
        do_90: bool = False
        ):
        super().__init__()
        if min_angle is None or max_angle is None:
            raise ValueError("min_angle and max_angle must be set to sample angle.")

        self.min_angle = min_angle
        self.max_angle = max_angle
        self.base_angles = torch.tensor([-90, 0, 90]) if do_90 else torch.tensor([0])

    def get_random_angle(self, generator: Optional[torch.Generator] = None) -> int:
        base = self.base_angles[torch.randint(len(self.base_angles), (1,), generator=generator)].item()
        offset = torch.randint(self.min_angle, self.max_angle + 1, (1,), generator=generator).item()
        return base + offset

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        angle = self.get_random_angle(generator=generator)
        image = F.rotate(image, angle, expand=False)
        if mask is not None:
            mask = F.rotate(mask, angle, expand=False)

        return image, mask

    def __repr__(self) -> str:
        return f"Rotate(min_angle={self.min_angle}, max_angle={self.max_angle})"


class Resize(nn.Module):
    """
    Resize image and optional mask to a randomly selected size.
    """

    def __init__(self, min_size: Optional[float] = None, max_size: Optional[float] = None):
        super().__init__()
        if min_size is None or max_size is None:
            raise ValueError("min_size and max_size must be provided")

        self.min_size = min_size
        self.max_size = max_size

    def get_random_size(self, h: int, w: int, generator: Optional[torch.Generator] = None) -> Tuple[int, int]:
        out_h = torch.randint(int(self.min_size * h), int(self.max_size * h) + 1, (1,), generator=generator).item()
        out_w = torch.randint(int(self.min_size * w), int(self.max_size * w) + 1, (1,), generator=generator).item()
        return out_h, out_w

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        size: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h, w = image.shape[-2:]
        if size is not None:
            output_size = (int(size * h), int(size * w))
        else:
            output_size = self.get_random_size(h, w, generator=generator)

        image_resized = F.resize(image, output_size, antialias=True)
        mask_resized = F.resize(mask, output_size, antialias=True) if mask is not None else None
        return image_resized, mask_resized

    def __repr__(self) -> str:
        return f"Resize(min_size={self.min_size}, max_size={self.max_size})"


class Crop(nn.Module):
    """Random crop transform that crops an image (and optional mask) to a random size and location."""

    def __init__(self, min_size: Optional[float] = None, max_size: Optional[float] = None):
        super().__init__()
        if min_size is None or max_size is None:
            raise ValueError("min_size and max_size must be provided")

        self.min_size = min_size
        self.max_size = max_size

    def get_random_size(self, h: int, w: int, generator: Optional[torch.Generator] = None) -> Tuple[int, int]:
        crop_h = torch.randint(int(self.min_size * h), int(self.max_size * h) + 1, (1,), generator=generator).item()
        crop_w = torch.randint(int(self.min_size * w), int(self.max_size * w) + 1, (1,), generator=generator).item()
        return crop_h, crop_w

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        size: Optional[Union[float, Tuple[int, int]]] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        c, h, w = image.shape

        if size is None:
            crop_h, crop_w = self.get_random_size(h, w, generator=generator)
        elif isinstance(size, float):
            crop_h, crop_w = int(size * h), int(size * w)
        else:
            crop_h, crop_w = size

        if crop_h > h or crop_w > w:
            raise ValueError(f"Crop size ({crop_h}, {crop_w}) exceeds image size ({h}, {w})")

        top = torch.randint(0, h - crop_h + 1, (1,), generator=generator).item()
        left = torch.randint(0, w - crop_w + 1, (1,), generator=generator).item()

        image = F.crop(image, top, left, crop_h, crop_w)
        mask = F.crop(mask, top, left, crop_h, crop_w) if mask is not None else None

        return image, mask

    def __repr__(self) -> str:
        return f"Crop(min_size={self.min_size}, max_size={self.max_size})"



class Perspective(nn.Module):
    """
    Apply a random perspective transformation to an image (and optional mask).
    """

    def __init__(
        self,
        min_distortion_scale: float,
        max_distortion_scale: float,
    ):
        super().__init__()
        if min_distortion_scale is None or max_distortion_scale is None:
            raise ValueError("min_distortion_scale and max_distortion_scale must be provided")

        self.min_distortion_scale = min_distortion_scale
        self.max_distortion_scale = max_distortion_scale

    def get_random_distortion_scale(self, generator: Optional[torch.Generator] = None) -> float:
        rand_val = torch.rand(1, generator=generator).item()
        return self.min_distortion_scale + rand_val * (self.max_distortion_scale - self.min_distortion_scale)

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        distortion_scale: Optional[float] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        distortion_scale = distortion_scale or self.get_random_distortion_scale(generator=generator)
        width, height = image.shape[-1], image.shape[-2]
        startpoints, endpoints = self.get_perspective_params(width, height, distortion_scale, generator)

        image = F.perspective(image, startpoints, endpoints)
        mask = F.perspective(mask, startpoints, endpoints) if mask is not None else mask
        return image, mask

    @staticmethod
    def get_perspective_params(
        width: int,
        height: int,
        distortion_scale: float,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[List[List[int]], List[List[int]]]:
        half_height = height // 2
        half_width = width // 2

        def rand_point(x_min, x_max, y_min, y_max):
            return [
                torch.randint(x_min, x_max + 1, (1,), generator=generator).item(),
                torch.randint(y_min, y_max + 1, (1,), generator=generator).item()
            ]

        topleft = rand_point(0, int(distortion_scale * half_width),
                             0, int(distortion_scale * half_height))
        topright = rand_point(width - int(distortion_scale * half_width) - 1, width - 1,
                              0, int(distortion_scale * half_height))
        botright = rand_point(width - int(distortion_scale * half_width) - 1, width - 1,
                              height - int(distortion_scale * half_height) - 1, height - 1)
        botleft = rand_point(0, int(distortion_scale * half_width),
                             height - int(distortion_scale * half_height) - 1, height - 1)

        startpoints = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        endpoints = [topleft, topright, botright, botleft]

        return startpoints, endpoints

    def __repr__(self) -> str:
        return f"Perspective(min_distortion_scale={self.min_distortion_scale}, max_distortion_scale={self.max_distortion_scale})"


class HorizontalFlip(nn.Module):
    """
    Horizontally flip an image (and optional mask).
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        image = F.hflip(image)
        mask = F.hflip(mask) if mask is not None else mask
        return image, mask

    def __repr__(self) -> str:
        return "HorizontalFlip()"
