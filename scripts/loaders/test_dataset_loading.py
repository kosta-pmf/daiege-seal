"""
Test script for video data loader with CLI arguments.
Supports both full video and clip loading modes.
"""

import argparse
from pathlib import Path
from pprint import pformat

import torch
import torchvision

from turbomark.data.datasets import create_data_loader
from turbomark.logger import logger
from turbomark.utils import load_config


def parse_args_with_overrides(config: dict) -> argparse.Namespace:
    """
    Parse CLI arguments overriding YAML config defaults.

    Args:
        config (dict): Base configuration loaded from YAML.

    Returns:
        argparse.Namespace: Parsed CLI arguments with defaults from config.
    """
    parser = argparse.ArgumentParser(description="Video data loader test")

    # Core args
    parser.add_argument("--video-dir", default=config.get("video_dir", "dataset"))
    parser.add_argument("--batch-size", type=int, default=config.get("batch_size", 1))
    parser.add_argument("--num-workers", type=int, default=config.get("num_workers", 0))
    parser.add_argument(
        "--backend",
        choices=["torchcodec", "decord", "opencv", "torchvision"],
        default=config.get("backend", "decord"),
    )

    # Mode args
    parser.add_argument(
        "--mode", choices=["full", "clips"], default=config.get("mode", "full")
    )
    parser.add_argument(
        "--clips-per-video", type=int, default=config.get("clips_per_video", 2)
    )
    parser.add_argument(
        "--frames-per-clip", type=int, default=config.get("frames_per_clip", 16)
    )

    # Use store_true for flags, but handle default carefully later
    parser.add_argument(
        "--allow-clip-overlap",
        action="store_true",
        default=None,
        help="Allow clips to overlap when in 'clips' mode.",
    )
    parser.add_argument(
        "--no-allow-clip-overlap",
        action="store_false",
        dest="allow_clip_overlap",
        help="Disallow clip overlap (overrides --allow-clip-overlap).",
    )

    return parser.parse_args()


def main() -> None:
    """
    Main entry point for testing the video data loader.

    Loads configuration from YAML file and parses CLI arguments to override.
    Creates data loader and loads batches of videos, saving first 10 batches to disk.

    Logs important steps and errors during execution.
    """
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument(
        "--config", type=str, default="configs/loaders/dataset_loader_CLIPS.yaml"
    )
    base_args, _ = base_parser.parse_known_args()
    config_path = Path(base_args.config)

    base_config = load_config(config_path)

    args = parse_args_with_overrides(base_config)

    # Merge config with CLI overrides; CLI wins
    config = {**base_config, **vars(args)}

    # Handle allow_clip_overlap defaults explicitly
    if args.allow_clip_overlap is None:
        # If CLI flag not specified, fallback to config or False
        config["allow_clip_overlap"] = base_config.get("allow_clip_overlap", False)
    else:
        config["allow_clip_overlap"] = args.allow_clip_overlap

    dim_config = config.get("output_resolution", {"width": 256, "height": 256})
    output_resolution = (dim_config["height"], dim_config["width"])  # (H, W)

    logger.info("Final merged config:\n%s", pformat(config))
    logger.info(f"Creating '{config['mode']}' video loader...")

    # Determine load_full_videos from mode if not explicitly set
    load_full_videos: bool = config.get("load_full_videos", config["mode"] == "full")

    dataloader = create_data_loader(
        video_dir=config["video_dir"],
        batch_size=config["batch_size"],
        backend=config["backend"],
        load_full_videos=load_full_videos,
        num_workers=config["num_workers"],
        output_resolution=output_resolution,
        shuffle=config.get("shuffle", True),
        skip_short_videos=config.get("skip_short_videos", False),
        skip_long_videos=config.get("skip_long_videos", False),
        use_buffer=config.get("use_buffer", True),
        max_buffer_size=config.get("max_buffer_size", 100),
        clips_per_video=config.get("clips_per_video", 2),
        frames_per_clip=config.get("frames_per_clip", 16),
        allow_clip_overlap=config["allow_clip_overlap"],
    )

    output_dir = Path("data/test_videos")
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Load and save up to 10 batches
    for i, batch in enumerate(dataloader):
        if batch is None:
            logger.warning(f"Received empty batch at index {i}, skipping.")
            continue

        logger.info(f"Batch {i}: shape: {batch.shape}")

        for j in range(batch.shape[0]):
            video_tensor = batch[j]  # Expected shape: (T, H, W, C)

            # Convert to uint8 if float tensor
            if video_tensor.dtype == torch.float32:
                video_tensor = (video_tensor * 255).clamp(0, 255).to(torch.uint8)

            output_path = output_dir / f"batch_{i}_video_{j}.mp4"
            try:
                torchvision.io.write_video(str(output_path), video_tensor, fps=24)
                logger.info(f"Saved: {output_path}")
            except Exception as e:
                logger.warning(f"Failed to save {output_path}: {e}")

        if i >= 9:
            break

    logger.info("Done")


if __name__ == "__main__":
    main()
