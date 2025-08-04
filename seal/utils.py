import subprocess  # nosec
from collections import defaultdict
from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torchvision import transforms

from turbomark.logger import logger


def load_config(config_path: Path) -> dict:
    """
    Loads a YAML configuration file and returns it as a dictionary.

    Args:
        config_path (Path): Path to the YAML configuration file.

    Returns:
        dict: Parsed configuration dictionary. Returns empty dict if file is empty.

    Raises:
        RuntimeError: If the file is not found or contains invalid YAML.
    """
    try:
        with config_path.open("r") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        raise RuntimeError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise RuntimeError(f"Invalid YAML: {e}")


def tensor_to_video(tensor: torch.Tensor, filename: Union[str, Path], ffmpeg_bin: str = "ffmpeg",
                    fps: int = 24, codec: str = "libx264", crf: int = 23) -> bool:
    """
    Convert a 4D tensor (T, 3, H, W) with values in [0,1] to an mp4 video using ffmpeg.
    Returns True if successful, False otherwise.
    """
    if tensor.dim() != 4:
        raise ValueError("Expected 4D tensor of shape (T, 3, H, W)")

    T, C, H, W = tensor.shape
    if C != 3:
        raise ValueError("Expected 3-channel (RGB) video")

    # Clamp, convert to uint8 and move to CPU
    video_data = (tensor * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    video_data = video_data.transpose(0, 2, 3, 1)

    filename = Path(filename)

    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "pipe:",
        "-vcodec", codec,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        str(filename)
    ]

    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # nosec
    try:
        logger.debug(f"Writing {len(video_data.tobytes())} bytes to ffmpeg stdin for {filename}")
        _, stderr = process.communicate(input=video_data.tobytes(), timeout=30)

        if process.returncode != 0:
            logger.error(f"FFmpeg error: {stderr}")
            return False

        if not filename.exists():
            logger.error(f"Output video file {filename} was not created")
            return False

        if filename.stat().st_size == 0:
            logger.error(f"Output video file {filename} is empty")
            return False

        logger.debug(f"Successfully converted tensor to video: {filename}")
        return True

    except subprocess.TimeoutExpired:
        process.kill()
        logger.error(f"FFmpeg timed out during video encoding for {filename}")
        return False

    except Exception as e:
        process.kill()
        logger.error(f"Error during video encoding for {filename}: {str(e)}")
        return False

    finally:
        if process.poll() is None:
            process.kill()


def normalize_if_out_of_range(tensor: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """
    Normalize tensor to [0, 1] if values are outside that range.

    Args:
        tensor (torch.Tensor): Input tensor expected to be in [0, 1].
        name (str): Name to use in the log for clarity.

    Returns:
        torch.Tensor: Normalized tensor (if needed).
    """
    if tensor.max() > 1.0 or tensor.min() < 0.0:
        logger.warning(f"Tensor '{name}' not in [0, 1], normalizing by dividing by 255.")
        return tensor / 255.0
    return tensor

def to_tensor(img):
    """Convert PIL image to tensor."""
    return transforms.ToTensor()(img)

def calculate_accuracy(original_msg, extracted_msg):
    """Calculate accuracy between original and extracted messages."""
    if original_msg.shape != extracted_msg.shape:
        return 0.0
    matches = torch.all(original_msg == extracted_msg, dim=1)
    return matches.float().mean().item()

def compute_metric_statistics(values, bins=10):
    """
    Compute basic statistics and histogram for list of values.

    Args:
        values (List[float]): List of metric values.
        bins (int): Number of histogram bins.

    Returns:
        dict: Dictionary with mean, std, min, max, and histogram.
    """
    array = np.array([v.detach().cpu().item() if torch.is_tensor(v) else float(v) for v in values], dtype=np.float32)
    stats = {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }
    hist, bin_edges = np.histogram(array, bins=bins, range=(0.0, 1.0 if array.max() <= 1.0 else array.max()))
    stats["histogram"] = {
        "counts": hist.tolist(),
        "bins": bin_edges.tolist()
    }
    return stats

def aggregate_metrics_by_name(metric_results):
    """
    Restructure per-video metrics into metric-wise groupings.

    Args:
        metric_results (Dict[int, Dict[str, float]]): Dict like {video_idx: {metric_name: value}}

    Returns:
        Dict[str, List[float]]: Dict like {metric_name: [values across all videos]}
    """
    grouped = defaultdict(list)
    for metrics in metric_results.values():
        for metric_name, value in metrics.items():
            grouped[metric_name].append(value)
    return grouped

def save_histogram(hist_data: dict, title: str, save_path: Path):
    """
    Save histogram figure from counts and bins with annotated statistics.

    Args:
        hist_data (dict): Dictionary with 'counts' and 'bins' keys.
        title (str): Title for the plot.
        save_path (Path): Where to save the .png file.
    """
    counts = np.array(hist_data["counts"])
    bins = np.array(hist_data["bins"])

    # Compute bin centers
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # Reconstruct value distribution
    values = np.repeat(bin_centers, counts.astype(int))

    # Compute statistics
    mean = np.mean(values)
    std = np.std(values)
    min_val = np.min(values)
    max_val = np.max(values)

    # Plot
    plt.figure(figsize=(6, 4))
    plt.bar(bins[:-1], counts, width=(bins[1] - bins[0]), align='edge', edgecolor='black')
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Frequency")
    plt.grid(True)

    # Annotate statistics
    stats_text = (
        f"Mean: {mean:.4f}\n"
        f"Std:  {std:.4f}\n"
        f"Min:  {min_val:.4f}\n"
        f"Max:  {max_val:.4f}"
    )
    plt.gca().text(
        0.02, 0.98,
        stats_text,
        transform=plt.gca().transAxes,
        fontsize=9,
        verticalalignment='top',
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    # Save
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
