"""
Augmenter Testing Script

Change paths to images/video in configs/augmentation/test_augmenter.yaml

run with:
LOGGER_LEVEL=DEBUG poetry run python scripts/augmentation/test_augmentation.py
"""

import logging
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from turbomark.augmentation.augmenter import Augmenter
from turbomark.data.loaders import VideoLoader
from turbomark.logger import logger
from turbomark.utils import load_config, tensor_to_video

logger.setLevel(logging.DEBUG)


def create_augmenter(config_path: Path = Path("configs/augmentation/test_augmenter.yaml")):
    """Create augmenter from YAML config file."""
    config = load_config(config_path)
    aug_config = config['augmentation']
    seed_value = config.get("seed", {}).get("augmentation", None)
    generator = torch.Generator().manual_seed(seed_value) if seed_value is not None else None

    augmenter = Augmenter(
        augs=aug_config['augs'],
        augs_params=aug_config['augs_params'],
        masks=aug_config['masks'],
        num_augs=aug_config['num_augs']
    )
    augmenter.train(False)
    return augmenter, generator


def get_video_loader(config: dict):
    """Get video loader using config with existing video loader structure."""
    if 'video_loader' in config:
        vl_config = config['video_loader']
        return VideoLoader(
            output_resolution=(
                vl_config['output_resolution']['width'],
                vl_config['output_resolution']['height']
            ),
            num_workers=vl_config['num_workers'],
            backend=vl_config['backend']
        )
    else:
        # Fallback to defaults
        return VideoLoader(
            output_resolution=(256, 256),
            num_workers=4,
            backend="decord"
        )

def test_images(folder_path, output_dir):
    """Test image augmentation."""
    logger.debug("=" * 50)
    logger.debug("TESTING IMAGE AUGMENTATION")
    logger.debug("=" * 50)

    folder_path = Path(folder_path)
    logger.debug(f"Testing images from: {folder_path}")

    if not folder_path.exists():
        logger.error(f"Folder {folder_path} does not exist!")
        return False

    # Get image files
    image_files = [
        f for f in folder_path.iterdir()
        if f.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
    ]

    if not image_files:
        logger.warning("No image files found")
        return False

    logger.debug(f"Found {len(image_files)} images")

    # Create output directory
    img_output = Path(output_dir) / "images"
    img_output.mkdir(parents=True, exist_ok=True)

    # Create augmenter
    augmenter, generator = create_augmenter()

    # Transform
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    success_count = 0
    start_time = time.time()

    for i, img_path in enumerate(image_files, 1):
        logger.debug(f"Processing image {i}/{len(image_files)}: {img_path.name}")

        try:
            # Load image
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0)
            mask = torch.ones(1, 1, 256, 256)

            # Apply augmentation
            imgs_aug, mask_targets, aug_names = augmenter(
                imgs_w=img_tensor,
                imgs=img_tensor,
                masks=mask,
                is_video=False,
                generator = generator
            )

            # Save results
            save_image(img_tensor.clamp(0, 1).squeeze(0),
                      img_output / f"original_{i:03d}.png")
            save_image(imgs_aug.clamp(0, 1).squeeze(0),
                      img_output / f"augmented_{i:03d}.png")

            success_count += 1
            logger.debug("✓ Success")

        except Exception as e:
            logger.error(f"✗ Failed: {e}")

    total_time = time.time() - start_time
    logger.debug(f"Image testing completed in {total_time:.2f}s")
    logger.debug(f"Success: {success_count}/{len(image_files)} images")

    return success_count == len(image_files)


def test_video(video_path, output_dir):
    """Test video augmentation."""
    logger.debug("=" * 50)
    logger.debug("TESTING VIDEO AUGMENTATION")
    logger.debug("=" * 50)

    video_path = Path(video_path)
    logger.debug(f"Testing video: {video_path}")

    if not video_path.exists():
        logger.error(f"Video {video_path} does not exist!")
        return False

    # Create output directory
    video_output = Path(output_dir) / "videos"
    video_output.mkdir(parents=True, exist_ok=True)

    try:
        start_time = time.time()

        # Create augmenter
        augmenter, generator = create_augmenter()

        # Load video
        logger.debug("Loading video...")
        config = load_config(Path("configs/augmentation/test_augmenter.yaml"))
        video_loader = get_video_loader(config)

        video_tensor = video_loader.load_video(str(video_path))

        if video_tensor is None or video_tensor.size(0) == 0:
            logger.error("Failed to load video or video is empty")
            return False

        # Handle dimensions
        if video_tensor.shape[-1] == 3 and video_tensor.shape[1] != 3:
            video_tensor = video_tensor.permute(0, 3, 1, 2)

        if video_tensor.shape[1] != 3:
            raise ValueError(f"Expected 3 channels, got {video_tensor.shape[1]}")

        logger.debug(f"Loaded {video_tensor.shape[0]} frames")
        logger.debug(f"Video shape: {video_tensor.shape}")

        # Create mask
        mask = torch.ones(video_tensor.shape[0], 1,
                         video_tensor.shape[2], video_tensor.shape[3])

        # Apply augmentation
        logger.debug("Applying augmentations...")
        imgs_aug, mask_targets, aug_names = augmenter(
            imgs_w=video_tensor,
            imgs=video_tensor,
            masks=mask,
            is_video=True,
            generator = generator,
        )

        # Clamp values
        video_tensor = video_tensor.clamp(0, 1)
        imgs_aug = imgs_aug.clamp(0, 1)

        # Save videos
        logger.debug("Saving videos...")
        original_path = video_output / "original_video.mp4"
        augmented_path = video_output / "augmented_video.mp4"

        tensor_to_video(video_tensor, str(original_path), fps=24)
        tensor_to_video(imgs_aug, str(augmented_path), fps=24)

        total_time = time.time() - start_time
        logger.debug(f"✓ Video processed successfully in {total_time:.2f}s")

        return True

    except Exception as e:
        logger.error(f"✗ Video test failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        return False

def main():
    """Main testing function."""
    logger.debug("Starting Augmenter Testing")

    # Load config
    config_path = Path("configs/augmentation/test_augmenter.yaml")
    config = load_config(config_path)

    # Use paths from config
    paths_config = config['testing']['paths']
    IMAGE_FOLDER = paths_config['image_folder']
    VIDEO_PATH = paths_config['video_path']
    OUTPUT_DIR = paths_config['output_dir']

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if IMAGE_FOLDER:
        image_success = test_images(IMAGE_FOLDER, OUTPUT_DIR)
    else:
        logger.debug("Skipping image tests (no image folder provided).")
        image_success = True

    if VIDEO_PATH:
        video_success = test_video(VIDEO_PATH, OUTPUT_DIR)
    else:
        logger.debug("Skipping video tests (no video path provided).")
        video_success = True

    # Summary
    logger.debug("=" * 50)
    logger.debug("TESTING SUMMARY")
    logger.debug("=" * 50)
    logger.debug(f"Images: {'✓ PASSED' if image_success else '✗ FAILED'}")
    logger.debug(f"Video: {'✓ PASSED' if video_success else '✗ FAILED'}")
    logger.debug(f"Results saved to: {OUTPUT_DIR}")

    overall_success = image_success and video_success
    logger.debug(f"Overall: {'✓ SUCCESS' if overall_success else '✗ FAILED'}")

    return 0 if overall_success else 1


if __name__ == "__main__":
    sys.exit(main())
