"""
VideoSeal Model Testing Script
Test VideoSeal model on single image, image folder and single video.

NOTE: The model checkpoint `y_256b_img.jit` is not stored in this repository
because it exceeds GitHub's file size limit.
Before running this script, download the model manually using the following command
(from the root of the repository):
    mkdir -p turbomark/models/ckpts
    curl -o turbomark/models/ckpts/y_256b_img.jit https://dl.fbaipublicfiles.com/videoseal/y_256b_img.jit

NOTE: Modify paths in main function to point to your test files.

run with:
LOGGER_LEVEL=DEBUG poetry run python scripts/models/test_videoseal.py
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

from turbomark.data.loaders import VideoLoader
from turbomark.logger import logger
from turbomark.models.videoseal import VideoSealModel
from turbomark.utils import calculate_accuracy, tensor_to_video, to_tensor
from turbomark.watermark import WatermarkProcessor

logger.setLevel(logging.DEBUG)


def test_single_image(image_path, model, output_dir):
    """Test VideoSeal on a single image."""
    logger.info("=" * 50)
    logger.info("TESTING SINGLE IMAGE")
    logger.info("=" * 50)

    image_path = Path(image_path)
    logger.debug(f"Testing image: {image_path}")

    if not image_path.exists():
        logger.error(f"Image {image_path} does not exist!")
        return False

    img_output = Path(output_dir) / "single_image"
    img_output.mkdir(parents=True, exist_ok=True)

    try:
        start_time = time.time()

        img = Image.open(image_path).convert("RGB")
        img_tensor = to_tensor(img).unsqueeze(0)  # Shape: [1, 3, H, W]

        # Create watermark
        wm = WatermarkProcessor()
        watermark = wm.create_random_watermark(1, 256)

        # Embed watermark
        embed_start = time.time()
        watermarked_img, msg = model.embed(img_tensor, watermark, is_video=False)
        embed_time = time.time() - embed_start

        # Extract watermark
        extract_start = time.time()
        extracted_msg = model.extract(watermarked_img, is_video=False)
        extract_time = time.time() - extract_start

        # Calculate accuracy
        accuracy = calculate_accuracy(watermark, extracted_msg)

        # Save results
        save_image(img_tensor.clamp(0, 1).squeeze(0), img_output / "original.png")
        save_image(watermarked_img.clamp(0, 1).squeeze(0), img_output / "watermarked.png")

        total_time = time.time() - start_time

        logger.info("✓ Single image processed successfully")
        logger.info(f"Embed time: {embed_time:.3f}s")
        logger.info(f"Extract time: {extract_time:.3f}s")
        logger.info(f"Total time: {total_time:.3f}s")
        logger.info(f"Accuracy: {accuracy:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Single image test failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        return False

def test_image_folder(folder_path, model, output_dir):
    """Test VideoSeal on a folder of images as a batch."""
    logger.info("=" * 50)
    logger.info("TESTING IMAGE FOLDER (BATCH)")
    logger.info("=" * 50)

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

    img_output = Path(output_dir) / "image_folder"
    img_output.mkdir(parents=True, exist_ok=True)

    try:
        start_time = time.time()

        logger.debug("Loading all images into batch...")
        batch_images = []
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        for img_path in image_files:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img)
            batch_images.append(img_tensor)

        # Stack into batch tensor [B, C, H, W]
        batch_tensor = torch.stack(batch_images)
        batch_size = batch_tensor.shape[0]

        logger.debug(f"Batch shape: {batch_tensor.shape}")

        # Create batch watermarks
        wm = WatermarkProcessor()
        watermarks = wm.create_random_watermark(batch_size, 256)

        # Embed watermarks
        embed_start = time.time()
        watermarked_batch, msg = model.embed(batch_tensor, watermarks, is_video=False)
        embed_time = time.time() - embed_start

        # Extract watermarks
        extract_start = time.time()
        extracted_msgs = model.extract(watermarked_batch, is_video=False)
        extract_time = time.time() - extract_start

        # Calculate accuracy
        accuracy = calculate_accuracy(watermarks, extracted_msgs)

        # Save results
        logger.debug("Saving batch results...")
        for i in range(batch_size):
            save_image(batch_tensor[i].clamp(0, 1),
                      img_output / f"original_{i+1:03d}.png")
            save_image(watermarked_batch[i].clamp(0, 1),
                      img_output / f"watermarked_{i+1:03d}.png")

        total_time = time.time() - start_time

        logger.info("✓ Image batch processed successfully")
        logger.info(f"Batch size: {batch_size} images")
        logger.info(f"Embed time: {embed_time:.3f}s ({embed_time/batch_size:.3f}s per image)")
        logger.info(f"Extract time: {extract_time:.3f}s ({extract_time/batch_size:.3f}s per image)")
        logger.info(f"Total time: {total_time:.3f}s ({total_time/batch_size:.3f}s per image)")
        logger.info(f"Batch accuracy: {accuracy:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Image batch test failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        return False

def test_single_video(video_path, model, output_dir):
    """Test VideoSeal on a single video."""
    logger.info("=" * 50)
    logger.info("TESTING SINGLE VIDEO")
    logger.info("=" * 50)

    video_path = Path(video_path)
    logger.debug(f"Testing video: {video_path}")

    if not video_path.exists():
        logger.error(f"Video {video_path} does not exist!")
        return False

    video_output = Path(output_dir) / "single_video"
    video_output.mkdir(parents=True, exist_ok=True)

    try:
        start_time = time.time()

        logger.debug("Loading video...")
        video_loader = VideoLoader(
            output_resolution=(256, 256),
            backend="decord",
            fallback=True
        )
        video = video_loader.load_video(str(video_path))

        if video is None:
            logger.error("Failed to load video")
            return False

        # Ensure video is in [T, C, H, W] format
        if video.shape[-1] in [3, 4]:
            video = video.permute(0, 3, 1, 2)

        logger.debug(f"Loaded video shape: {video.shape}")

        # Create watermark
        wm = WatermarkProcessor()
        watermark = wm.create_random_watermark(1, 256)

        # Embed watermark
        embed_start = time.time()
        watermarked_video, msg = model.embed(video, watermark, is_video=True)
        embed_time = time.time() - embed_start

        # Extract watermark
        extract_start = time.time()
        extracted_msg = model.extract(watermarked_video, is_video=True)
        extract_time = time.time() - extract_start

        # Calculate accuracy
        accuracy = calculate_accuracy(watermark, extracted_msg)

        # Save videos
        logger.debug("Saving videos...")
        video_clamped = video.clamp(0, 1)
        watermarked_clamped = watermarked_video.clamp(0, 1)

        tensor_to_video(video_clamped, str(video_output / "original.mp4"), fps=24)
        tensor_to_video(watermarked_clamped, str(video_output / "watermarked.mp4"), fps=24)

        total_time = time.time() - start_time

        logger.info("✓ Single video processed successfully")
        logger.info(f"Embed time: {embed_time:.3f}s")
        logger.info(f"Extract time: {extract_time:.3f}s")
        logger.info(f"Total time: {total_time:.3f}s")
        logger.info(f"Accuracy: {accuracy:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Single video test failed: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        return False



def main():
    """Main testing function."""
    logger.info("Starting VideoSeal Model Testing")

    # Set paths
    SINGLE_IMAGE_PATH = "/path"
    IMAGE_FOLDER_PATH = "/path"
    SINGLE_VIDEO_PATH = "/path"
    MODEL_PATH = "turbomark/models/ckpts/y_256b_img.jit"
    OUTPUT_DIR = "videoseal_test_results"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    try:
        logger.debug("Initializing VideoSeal model...")
        model = VideoSealModel(model_path=MODEL_PATH)

        single_image_success = test_single_image(SINGLE_IMAGE_PATH, model, OUTPUT_DIR)
        image_folder_success = test_image_folder(IMAGE_FOLDER_PATH, model, OUTPUT_DIR)
        single_video_success = test_single_video(SINGLE_VIDEO_PATH, model, OUTPUT_DIR)

        logger.info("=" * 50)
        logger.info("TESTING SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Single Image: {'✓ PASSED' if single_image_success else '✗ FAILED'}")
        logger.info(f"Image Folder: {'✓ PASSED' if image_folder_success else '✗ FAILED'}")
        logger.info(f"Single Video: {'✓ PASSED' if single_video_success else '✗ FAILED'}")
        logger.info(f"Results saved to: {OUTPUT_DIR}")

        overall_success = all([single_image_success, image_folder_success,
                              single_video_success])
        logger.info(f"Overall: {'✓ SUCCESS' if overall_success else '✗ FAILED'}")

        return 0 if overall_success else 1

    except Exception as e:
        logger.error(f"Failed to initialize model or run tests: {e}")
        logger.debug(f"Traceback: {traceback.format_exc()}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
