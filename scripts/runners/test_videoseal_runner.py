"""
Test script for evaluating the VideoSeal watermarking model on a dataset of raw .mp4 videos.

This script:
- Loads configuration from a YAML file (path: `configs/runner/videoseal_runner.yaml`)
- Initializes the VideoSealRunner with data loader, model, metrics, and augmentations
- Runs watermark embedding, augmentation, extraction, and evaluation
- Logs results and metrics to console and specified `results_dir`

Configuration requirements:
- The config must specify `video_dir` pointing to a folder containing input `.mp4` videos.
- The `results_dir` entry determines where metrics and histograms will be stored.

⚠️ NOTE:
The model checkpoint `y_256b_img.jit` is not stored in this repository
because it exceeds GitHub's file size limit. Before running this script,
download the model manually using the following command (from the repo root):

    mkdir -p turbomark/models/ckpts
    curl -o turbomark/models/ckpts/y_256b_img.jit https://dl.fbaipublicfiles.com/videoseal/y_256b_img.jit
"""

import sys
from pathlib import Path

from turbomark.logger import logger
from turbomark.runner.model_runners.videoseal_runner import VideoSealRunner
from turbomark.utils import load_config


def main():
    logger.info("\n" + "=" * 60)
    logger.info("🧪 Starting VideoSealRunner evaluation")
    logger.info("=" * 60)

    try:
        config_path = Path("configs/runner/videoseal_runner.yaml")
        logger.debug("Loading config from: %s", config_path)
        config = load_config(config_path)

        logger.debug("Initializing VideoSealRunner...")
        runner = VideoSealRunner(config)

        logger.info("Running watermark evaluation pipeline...")
        runner.run()
        logger.info("✅ VideoSealRunner finished successfully")

        return 0

    except Exception as e:
        logger.error("🚨 Runner failed with error: %s", str(e))
        import traceback
        logger.debug("Traceback:\n%s", traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())
