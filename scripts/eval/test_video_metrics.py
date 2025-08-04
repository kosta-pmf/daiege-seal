"""
Test script for VideoMetrics class using two real video files.
Tests PSNR, SSIM, LPIPS, and VMAF metrics on two video files loaded via VideoLoader.

run with:
LOG_LEVEL=DEBUG poetry run python scripts/eval/test_video_metrics.py --video1 /path
--video2 /path
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple

import torch

from turbomark.data.loaders import VideoLoader
from turbomark.eval.video_metrics import VideoMetrics
from turbomark.logger import logger

logger.setLevel(logging.DEBUG)

def test_psnr(metrics: VideoMetrics, original: torch.Tensor, distorted: torch.Tensor) -> None:
    """Test PSNR metric."""
    logger.info("Testing PSNR metric...")

    # Test single frame
    psnr_single = metrics.psnr(original[0], distorted[0])
    logger.info(f"PSNR (single frame): {psnr_single:.4f}")

    # Test per-frame
    psnr_per_frame = metrics.psnr(original, distorted, per_frame=True)
    logger.info(f"PSNR (per frame): mean={psnr_per_frame.mean():.4f}, std={psnr_per_frame.std():.4f}")

    # Test average
    psnr_avg = metrics.psnr(original, distorted, per_frame=False)
    logger.info(f"PSNR (average): {psnr_avg:.4f}")


def test_ssim(metrics: VideoMetrics, original: torch.Tensor, distorted: torch.Tensor) -> None:
    """Test SSIM metric."""
    logger.info("Testing SSIM metric...")

    # Test single frame
    ssim_single = metrics.ssim(original[0:1], distorted[0:1]).item()  # Convert tensor to float
    logger.info(f"SSIM (single frame): {ssim_single:.4f}")

    # Test batch
    ssim_batch = metrics.ssim(original, distorted)
    if ssim_batch.numel() > 1:
        logger.info(f"SSIM (batch): mean={ssim_batch.mean().item():.4f}, std={ssim_batch.std().item():.4f}")
    else:
        logger.info(f"SSIM (batch average): {ssim_batch.item():.4f}")


def test_lpips(metrics: VideoMetrics, original: torch.Tensor, distorted: torch.Tensor) -> None:
    """Test LPIPS metric."""
    logger.info("Testing LPIPS metric...")

    # Test single frame
    lpips_single = metrics.lpips(original[0], distorted[0]).item()  # Convert tensor to float
    logger.info(f"LPIPS (single frame): {lpips_single:.4f}")

    # Test batch
    lpips_batch = metrics.lpips(original, distorted)
    if lpips_batch.numel() > 1:
        logger.info(f"LPIPS (batch): mean={lpips_batch.mean().item():.4f}, std={lpips_batch.std().item():.4f}")
    else:
        logger.info(f"LPIPS (batch average): {lpips_batch.item():.4f}")


def test_vmaf(metrics: VideoMetrics, original: torch.Tensor, distorted: torch.Tensor,
              fps: int = 24) -> None:
    """Test VMAF metric."""
    logger.info("Testing VMAF metric...")

    try:
        # Test basic VMAF
        vmaf_score = metrics.vmaf(original, distorted, fps=fps)
        if vmaf_score is not None:
            logger.info(f"VMAF score: {vmaf_score:.4f}")
        else:
            logger.warning("VMAF computation failed")
            return

        # Test with auxiliary info
        vmaf_score_aux, aux_info = metrics.vmaf(original, distorted, fps=fps, return_aux=True)
        if vmaf_score_aux is not None:
            logger.info(f"VMAF with aux: {vmaf_score_aux:.4f}")
            logger.info(f"Auxiliary info: {aux_info}")
        else:
            logger.warning("VMAF with aux computation failed")

    except Exception as e:
        logger.error(f"VMAF test failed: {str(e)}")


def load_video(video_path: str, video_loader: VideoLoader, backend: str,
               max_frames: Optional[int] = None, device: str = "cpu") -> torch.Tensor:
    """
    Load a video file and return as tensor.

    Args:
        video_path: Path to video file
        video_loader: VideoLoader instance
        backend: Video loading backend
        max_frames: Maximum number of frames to load
        device: Device to move tensor to

    Returns:
        Video tensor in format (T, C, H, W)
    """
    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    logger.info(f"Loading video: {video_path.name}")

    # Load video
    video = video_loader.load_video(video_path)
    if video is None:
        raise ValueError(f"Failed to load video: {video_path}")

    # Limit frames if requested
    if max_frames and video.shape[0] > max_frames:
        video = video[:max_frames]

    # Convert to expected format based on backend
    if backend == "decord":
        # Decord returns (T, H, W, C), convert to (T, C, H, W)
        if video.dim() == 4 and video.shape[-1] == 3:
            video = video.permute(0, 3, 1, 2)

    # Move to device
    video = video.to(device)

    logger.debug(f"Loaded video shape: {video.shape}")
    logger.debug(f"Video range: [{video.min():.3f}, {video.max():.3f}]")
    logger.debug(f"Video dtype: {video.dtype}")

    return video


def ensure_same_length(video1: torch.Tensor, video2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ensure both videos have the same number of frames by taking the minimum.

    Args:
        video1: First video tensor
        video2: Second video tensor

    Returns:
        Tuple of videos with same length
    """
    min_frames = min(video1.shape[0], video2.shape[0])

    if video1.shape[0] != min_frames:
        logger.info(f"Truncating video1 from {video1.shape[0]} to {min_frames} frames")
        video1 = video1[:min_frames]

    if video2.shape[0] != min_frames:
        logger.info(f"Truncating video2 from {video2.shape[0]} to {min_frames} frames")
        video2 = video2[:min_frames]

    return video1, video2


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Test VideoMetrics class with two video files")

    # Video file args
    parser.add_argument("--video1", type=str, required=True,
                       help="Path to first video file (original)")
    parser.add_argument("--video2", type=str, required=True,
                       help="Path to second video file (distorted)")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="Maximum frames to load per video")

    # VideoLoader args
    parser.add_argument("--backend", choices=["torchcodec", "decord", "opencv", "torchvision"],
                       default="decord", help="Video loading backend")
    parser.add_argument("--output-resolution", type=int, nargs=2, default=[256, 256],
                       metavar=("WIDTH", "HEIGHT"), help="Output resolution")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of workers for video loading")

    # Metrics args
    parser.add_argument("--device", type=str, default=None, help="Device to use (cuda/cpu)")
    parser.add_argument("--fps", type=int, default=24, help="FPS for VMAF computation")
    parser.add_argument("--ffmpeg-bin", type=str, default=None, help="Path to ffmpeg binary")

    # Test selection
    parser.add_argument("--skip-psnr", action="store_true", help="Skip PSNR test")
    parser.add_argument("--skip-ssim", action="store_true", help="Skip SSIM test")
    parser.add_argument("--skip-lpips", action="store_true", help="Skip LPIPS test")
    parser.add_argument("--skip-vmaf", action="store_true", help="Skip VMAF test")

    return parser.parse_args()


def main() -> None:
    """Main entry point for testing VideoMetrics with two video files."""
    args = parse_args()

    # Setup device
    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.debug(f"Using device: {device}")

    # Initialize VideoLoader
    output_resolution = tuple(args.output_resolution)
    video_loader = VideoLoader(
        output_resolution=output_resolution,
        num_workers=args.num_workers,
        backend=args.backend,
        fallback=True
    )

    # Initialize VideoMetrics
    metrics = VideoMetrics(ffmpeg_bin=args.ffmpeg_bin, device=device)

    logger.info(f"\n{'='*60}")
    logger.info("Testing VideoMetrics with two video files")
    logger.info(f"{'='*60}")

    try:
        # Load first video (original)
        logger.info("Loading first video (original)...")
        original = load_video(args.video1, video_loader, args.backend,
                             args.max_frames, device)

        # Load second video (distorted)
        logger.info("Loading second video (distorted)...")
        distorted = load_video(args.video2, video_loader, args.backend,
                              args.max_frames, device)

        # Ensure same length
        logger.info("Ensuring videos have same length...")
        original, distorted = ensure_same_length(original, distorted)

        # Check spatial dimensions
        if original.shape[1:] != distorted.shape[1:]:
            logger.warning(f"Video dimensions differ: {original.shape[1:]} vs {distorted.shape[1:]}")
            logger.warning("This may affect metric calculations")

        logger.debug(f"Final video shapes - Original: {original.shape}, Distorted: {distorted.shape}")

        # Run tests
        if not args.skip_psnr:
            test_psnr(metrics, original, distorted)
            print()

        if not args.skip_ssim:
            test_ssim(metrics, original, distorted)
            print()

        if not args.skip_lpips:
            test_lpips(metrics, original, distorted)
            print()

        if not args.skip_vmaf:
            test_vmaf(metrics, original, distorted, fps=args.fps)
            print()

    except Exception as e:
        logger.error(f"Error during testing: {str(e)}")
        return

    logger.info("Testing complete!")


if __name__ == "__main__":
    main()
