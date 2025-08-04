# TODO: Implement support for training mode regarding mask embedding in augmenter
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

from turbomark.logger import logger

from .geometric import (Crop, HorizontalFlip, Identity, Perspective, Resize,
                        Rotate)
from .valuemetric import (JPEG, Brightness, Contrast, GaussianBlur,
                          GaussianNoise, Grayscale, Hue, MedianFilter,
                          Saturation)
from .video import H264

name2aug = {
    'rotate': Rotate,
    'resize': Resize,
    'crop': Crop,
    'perspective': Perspective,
    'hflip': HorizontalFlip,
    'identity': Identity,
    'jpeg': JPEG,
    'gaussian_blur': GaussianBlur,
    'gaussian_noise': GaussianNoise,
    'grayscale': Grayscale,
    'median_filter': MedianFilter,
    'brightness': Brightness,
    'contrast': Contrast,
    'saturation': Saturation,
    'hue': Hue,
    'h264': H264,
}

video_augs = ['H264']

def get_dummy_augmenter() -> "Augmenter":
    """Return an identity-only augmenter."""
    return Augmenter(
        augs={'identity': 1},
        augs_params={},
        masks={'kind': None},
    )


class Augmenter(nn.Module):
    def __init__(
        self,
        masks: Dict,
        augs: Dict,
        augs_params: Dict,
        num_augs: int = 1,
        **kwargs
    ) -> None:
        super().__init__()
        self.augs, self.aug_probs = self._parse_augmentations(augs, augs_params)
        self.augs_video, self.aug_probs_video = self._parse_augmentations(augs, augs_params, is_video=True)
        self.num_augs = num_augs
        self.generator = kwargs.get("generator", None)

    def _parse_augmentations(
        self,
        augs: Dict[str, float],
        augs_params: Dict[str, Dict],
        is_video: bool = False
    ) -> tuple[list[nn.Module], torch.Tensor]:
        """
        Parse and initialize augmentations from config.

        Args:
            augs (Dict[str, float]): Mapping from augmentation name to probability.
            augs_params (Dict[str, Dict]): Mapping from augmentation name to parameters.
            is_video (bool): Whether to include video augmentations.

        Returns:
            Tuple containing:
                - List of augmentation modules.
                - Normalized probabilities as a tensor.
        """
        augmentations, probs = [], []
        for name, prob in augs.items():
            if name in video_augs and not is_video:
                continue
            if name not in name2aug:
                raise ValueError(f"Unknown augmentation: '{name}'. Allowed: {list(name2aug.keys())}")

            params = augs_params.get(name, {})
            augmentations.append(name2aug[name](**params))
            probs.append(float(prob))

        if not augmentations:
            if not is_video:
                augmentations = [Identity()]
                probs = [1.0]
            else:
                return [], torch.tensor([])

        total = sum(probs)
        if total == 0:
            if not is_video:
                augmentations = [Identity()]
                probs = [1.0]
            else:
                return [], torch.tensor([])

        probs = [p / sum(probs) for p in probs]
        return augmentations, torch.tensor(probs)

    def resize_to_match(self, tensor: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        """
        Resize a tensor to (target_h, target_w) using center crop or zero-padding.
        Assumes input tensor is (C, H, W).
        """
        _, h, w = tensor.shape

        # Pad if smaller
        pad_h = max(target_h - h, 0)
        pad_w = max(target_w - w, 0)
        if pad_h > 0 or pad_w > 0:
            padding = [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]  # left, right, top, bottom
            tensor = F.pad(tensor, padding, mode="constant", value=0)

        # Crop if larger
        _, h, w = tensor.shape
        crop_top = (h - target_h) // 2
        crop_left = (w - target_w) // 2
        tensor = tensor[:, crop_top:crop_top + target_h, crop_left:crop_left + target_w]

        return tensor

    def _apply_augmentation(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor],
        is_video: bool,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], str]:
        """
        Apply augmentations to a single image or to all frames of a video.

        If `is_video` is True and the input is a 4D tensor (T, C, H, W), this method:
        - first applies video-wide augmentations (e.g., H264 compression) to the entire tensor,
        - then (if any are defined) applies per-frame augmentations individually to each frame.

        If no per-frame augmentations are configured, they will be skipped entirely.

        For single images (3D tensor), only per-image augmentations are applied.

        All augmented outputs (images and optional masks) are resized to match the original input resolution.

        Args:
            image (torch.Tensor): Input tensor of shape (C, H, W) for a single image,
                                or (T, C, H, W) for a video.
            mask (Optional[torch.Tensor]): Optional mask tensor, same spatial dimensions as image.
            is_video (bool): Whether to interpret the input as a video (enables video-wide + per-frame augmentations).

        Returns:
            Tuple:
                image (torch.Tensor): Augmented image or video tensor, same shape as input.
                mask (Optional[torch.Tensor]): Augmented mask tensor if provided, else None.
                aug_summary (str): Summary string of applied augmentations.
        """

        # Input validation
        if image.dim() == 3:
            assert image.shape[0] in [1, 3], f"Expected CHW image with 1 or 3 channels, got shape {image.shape}" # nosec B101
        elif image.dim() == 4:
            assert image.shape[1] in [1, 3], f"Expected TCHW video with 1 or 3 channels, got shape {image.shape}" # nosec B101
        else:
            raise ValueError(f"Unsupported image dimension: {image.dim()}. Expected 3D or 4D tensor.")

        assert image.dtype == torch.float32, f"Expected image dtype torch.float32, got {image.dtype}" # nosec B101
        assert image.min() >= 0 and image.max() <= 1, \
            f"Expected image values in [0, 1], but got range [{image.min().item():.4f}, {image.max().item():.4f}]" # nosec B101

        if mask is not None:
            assert mask.shape[-2:] == image.shape[-2:], \
                f"Mask and image must have same height and width, got {mask.shape[-2:]} vs {image.shape[-2:]}" # nosec B101

        if image.dim() == 4:
            original_size = image.shape[-2:]  # (H, W)
        elif image.dim() == 3:
            original_size = image.shape[1:]   # (H, W)
        else:
            raise ValueError("Invalid image dimensions")

        # Video-wide augmentations
        video_wide_applied = []
        if is_video and image.dim() == 4:
            for aug, prob in zip(self.augs_video, self.aug_probs_video):
                if aug.__class__.__name__ in video_augs:
                    if torch.rand(1).item() < prob:
                        image, mask = aug(image, mask, generator = generator)
                        video_wide_applied.append(aug.__class__.__name__)

            if video_wide_applied:
                logger.debug(f"[Video-wide] Applied augmentations: {', '.join(video_wide_applied)}")

        out_imgs, out_masks = [], []

        # Per-frame augmentations
        has_per_frame = any(
            aug.__class__.__name__ not in video_augs
            for aug in self.augs_video
        )

        if image.dim() == 4 and has_per_frame:
            frame_logs = []
            for i in range(image.shape[0]):
                img_i = image[i]
                mask_i = mask[i] if mask is not None else None

                if img_i.dim() == 4 and img_i.shape[0] == 1:
                    img_i = img_i.squeeze(0)
                if mask_i is not None and mask_i.dim() == 4 and mask_i.shape[0] == 1:
                    mask_i = mask_i.squeeze(0)

                applied_names = []

                for _ in range(self.num_augs):
                    idx = torch.multinomial(self.aug_probs_video, 1).item()
                    aug = self.augs_video[idx]
                    if aug.__class__.__name__ in video_augs:
                        continue

                    img_i, mask_i = aug(img_i, mask_i, generator = generator)
                    applied_names.append(aug.__class__.__name__)

                    if img_i.dim() == 4 and img_i.shape[0] == 1:
                        img_i = img_i.squeeze(0)
                    if mask_i is not None and mask_i.dim() == 4 and mask_i.shape[0] == 1:
                        mask_i = mask_i.squeeze(0)

                img_i = self.resize_to_match(img_i, *original_size)
                if mask_i is not None:
                    mask_i = self.resize_to_match(mask_i, *original_size)

                out_imgs.append(img_i.unsqueeze(0))
                if mask_i is not None:
                    out_masks.append(mask_i.unsqueeze(0))

                joined = "+".join(applied_names) if applied_names else "None"
                frame_logs.append(f"Frame {i:03d}: {joined}")

            image = torch.cat(out_imgs, dim=0)
            mask = torch.cat(out_masks, dim=0) if out_masks else None
            logger.debug("[Per-frame] Applied augmentations:\n" + "\n".join(frame_logs))
            aug_summary = "Per-frame augmentations"

        elif image.dim() == 3:
            # Single image
            applied_names = []
            for _ in range(self.num_augs):
                idx = torch.multinomial(self.aug_probs, 1).item()
                aug = self.augs[idx]
                image, mask = aug(image, mask, generator = generator)
                applied_names.append(aug.__class__.__name__)

            image = self.resize_to_match(image, *original_size)
            if mask is not None:
                mask = self.resize_to_match(mask, *original_size)

            joined = "+".join(applied_names) if applied_names else "None"
            logger.debug(f"[Image] Applied augmentations: {joined}")
            aug_summary = joined

        else:
            # No per-frame augmentations to apply
            aug_summary = "No per-frame augmentations applied"

        return image, mask, aug_summary

    def forward(
        self,
        imgs_w: torch.Tensor,
        imgs: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
        is_video: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """
        Apply augmentations to the input (video or image) and return the result.

        Args:
            imgs_w (torch.Tensor): Input tensor to augment.
            imgs (torch.Tensor): Original (unmodified) input tensor.
            masks (torch.Tensor): Corresponding mask tensor.
            is_video (bool): Whether input represents a video.

        Returns:
            Tuple containing:
                - Augmented images (torch.Tensor)
                - Augmentation mask targets (torch.Tensor)
                - Name of applied augmentation(s) (str)
        """
        gen = generator if generator is not None else self.generator

        if self.training:
            raise NotImplementedError("Support for training mode in Augmenter is not implemented yet.")

        else:
            mask_targets = torch.ones_like(imgs_w)[:, 0:1, :, :]
            imgs_aug = imgs_w

            imgs_aug, mask_targets, aug_summary = self._apply_augmentation(imgs_aug, mask_targets, is_video, generator = gen)

        return imgs_aug, mask_targets, aug_summary

    def __repr__(self):
        aug_strs = [repr(aug) for aug in self.augs]
        return f"Augmenter(num_augs={self.num_augs}, augs={aug_strs})"
