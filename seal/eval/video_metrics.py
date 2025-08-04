import math
import re
import subprocess  # nosec
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import lpips
import torch
from pytorch_msssim import ssim as compute_ssim

from turbomark.logger import logger
from turbomark.utils import normalize_if_out_of_range, tensor_to_video


class VideoMetrics:
    """
    Wrapper class for computing perceptual and distortion-based metrics
    between two video/image tensors (e.g. original vs. watermarked).

    Note:
        All input tensors must be normalized to [0, 1].
    """

    def __init__(self, ffmpeg_bin: str | None = None, device: str | None = None):
        """
        Initialize the metric evaluator.

        Args:
            ffmpeg_bin (str, optional): Path to FFmpeg binary. Defaults to "ffmpeg".
            device (str, optional): Torch device string. Defaults to "cuda" if available.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lpips_model = lpips.LPIPS(net="alex").to(self.device)

        self.ffmpeg_bin = ffmpeg_bin or "ffmpeg"

        logger.debug(f"Initialized VideoMetrics with device={self.device}, ffmpeg_bin={self.ffmpeg_bin}")

    def psnr(self, x: torch.Tensor, y: torch.Tensor, per_frame: bool = False) -> torch.Tensor:
        """
        Compute PSNR (Peak Signal-to-Noise Ratio) between two tensors.

        Args:
            x (Tensor): Original image/video tensor, shape [..., C, H, W]
            y (Tensor): Distorted image/video tensor, same shape as x
            per_frame (bool): If True, returns PSNR per frame/image. Otherwise, returns mean PSNR.

        Returns:
            Tensor: PSNR value(s)
        """
        if x.shape != y.shape:
            raise ValueError(f"PSNR input shapes must match, got {x.shape} vs {y.shape}")

        x = normalize_if_out_of_range(x, name="x")
        y = normalize_if_out_of_range(y, name="y")

        logger.debug(f"Computing PSNR, input shape: {x.shape}, per_frame={per_frame}")

        delta = 255.0 * (x - y)
        delta = delta.reshape(-1, x.shape[-3], x.shape[-2], x.shape[-1])  # [N, C, H, W]

        mse = torch.mean(delta ** 2, dim=(1, 2, 3))  # MSE per image/frame

        peak = 20 * math.log10(255.0)
        psnr_values = peak - 10 * torch.log10(mse)

        if per_frame:
            logger.debug(f"Computed PSNR for batch of {psnr_values.shape[0]} frames/images.")
            return psnr_values  # shape [N]

        avg_psnr = psnr_values.mean()
        logger.info(f"Computed average PSNR: {avg_psnr.item():.4f}")
        return avg_psnr  # scalar

    def ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute SSIM (Structural Similarity Index) between two tensors.

        This implementation expects input tensors to be normalized to [0, 1].
        If inputs are detected to be outside this range, they are automatically scaled.

        Args:
            x (Tensor): Original image/video tensor, shape [..., C, H, W]
            y (Tensor): Distorted image/video tensor, same shape as x

        Returns:
            Tensor: SSIM values. If input is a batch, returns per-sample SSIM scores (1D tensor).
        """
        if x.shape != y.shape:
            raise ValueError(f"SSIM input shapes must match, got {x.shape} vs {y.shape}")

        x = normalize_if_out_of_range(x, name="x")
        y = normalize_if_out_of_range(y, name="y")

        ssim_scores = compute_ssim(x, y, data_range=1.0, size_average=False)

        if ssim_scores.numel() > 1:
            avg = ssim_scores.mean().item()
            logger.info(f"Computed mean SSIM: {avg:.4f}")
            return avg

        else:
            logger.info(f"Computed SSIM: {ssim_scores.item():.4f}")

        return ssim_scores

    def lpips(self, x: torch.Tensor, y: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """
        Compute LPIPS (Learned Perceptual Image Patch Similarity) between two tensors.

        Args:
            x (Tensor): Original image/video tensor, shape [N, C, H, W] or [C, H, W]
            y (Tensor): Distorted image/video tensor, same shape as x
            normalize (bool): Whether to normalize input from [0, 1] to [-1, 1] before LPIPS

        Returns:
            Tensor: LPIPS value(s). Returns tensor with shape [N] for batch or scalar for single image.
        """
        if x.shape != y.shape:
            raise ValueError(f"LPIPS input shapes must match, got {x.shape} vs {y.shape}")

        x = normalize_if_out_of_range(x, name="x")
        y = normalize_if_out_of_range(y, name="y")

        x = x.to(self.device)
        y = y.to(self.device)

        if x.dim() == 3:  # Single image [C, H, W]
            x = x.unsqueeze(0)
            y = y.unsqueeze(0)
            squeeze_result = True
        else:  # Batch [N, C, H, W]
            squeeze_result = False

        # Normalize to [-1, 1] if requested (LPIPS expects this range)
        if normalize:
            x = 2 * x - 1
            y = 2 * y - 1

        scores = self.lpips_model(x, y).squeeze(-1).squeeze(-1)

        if squeeze_result:
            result = scores.squeeze(0)
            logger.info(f"Computed LPIPS: {result.item():.4f}")
        else:
            avg = scores.mean().item()
            logger.info(f"Computed mean LPIPS: {avg:.4f}")
            return avg

        return result

    def vmaf(
            self,
            x: torch.Tensor,
            y: torch.Tensor = None,
            fps: int = 24,
            codec: str = "libx264",
            crf: int = 23,
            return_aux: bool = False,
            timeout: int = 60,
    ) -> Union[float, Tuple[float, Dict[str, float]]]:
        """
        Compute VMAF (Video Multi-Method Assessment Fusion) between two video tensors.

        Args:
            x (Tensor): Original video tensor, shape [T, C, H, W]
            y (Tensor): Distorted video tensor, same shape as x. If None, uses x
            fps (int): Frames per second for video encoding
            codec (str): Video codec for encoding
            crf (int): Constant Rate Factor for compression
            return_aux (bool): Whether to return auxiliary information
            timeout (int): Timeout in seconds for VMAF computation

        Returns:
            float or tuple: VMAF score, optionally with auxiliary info dict
        """
        if x.dim() != 4:
            raise ValueError(f"VMAF requires 4D tensor [T, C, H, W], got {x.dim()}D")

        if y is None:
            y = x

        if x.shape != y.shape:
            raise ValueError(f"VMAF input shapes must match, got {x.shape} vs {y.shape}")

        x = normalize_if_out_of_range(x, name="x")
        y = normalize_if_out_of_range(y, name="y")

        temp_files = []
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f1:
                file1_name = Path(f1.name)
                temp_files.append(file1_name)

            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f2:
                file2_name = Path(f2.name)
                temp_files.append(file2_name)

            logger.debug(f"Creating original video: {file1_name}")
            tensor_to_video(x, file1_name, ffmpeg_bin=self.ffmpeg_bin, fps=fps, codec=codec, crf=crf)

            logger.debug(f"Creating distorted video: {file2_name}")
            tensor_to_video(y, file2_name, ffmpeg_bin=self.ffmpeg_bin, fps=fps, codec=codec, crf=crf)

            logger.debug("Computing VMAF...")
            vmaf_score = self._vmaf_on_file(file1_name, file2_name, timeout=timeout)

            if vmaf_score is None:
                logger.error("VMAF computation failed")
                return None if not return_aux else (None, {})

            logger.info(f"Computed VMAF: {vmaf_score:.4f}")

            if return_aux:
                aux = self._compute_vmaf_aux(file1_name, file2_name, x, y, fps)
                return vmaf_score, aux

            return vmaf_score

        except Exception as e:
            logger.error(f"VMAF computation error: {str(e)}")
            return None if not return_aux else (None, {})
        finally:
            for fname in temp_files:
                if fname.exists():
                    try:
                        fname.unlink()
                    except OSError as e:
                        logger.warning(f"Failed to delete temporary file {fname}: {e}")


    def _vmaf_on_file(self, vid_original: Path, vid_distorted: Path, timeout: int = 60) -> Optional[float]:
        """Compute VMAF between two video files."""
        if not vid_original.exists() or not vid_distorted.exists():
            logger.error(f"One or both video files don't exist: {vid_original}, {vid_distorted}")
            return None

        info_cmd = [
            self.ffmpeg_bin, "-i", str(vid_original), "-i", str(vid_distorted),
            "-hide_banner", "-f", "null", "-"
        ]

        try:
            result = subprocess.run(info_cmd, capture_output=True, text=True, timeout=10)  # nosec
            if result.returncode != 0:
                logger.error(f"Video file validation failed: {result.stderr}")
                return None
        except subprocess.TimeoutExpired:
            logger.error("Timeout checking video file validity")
            return None

        cmd = [
            self.ffmpeg_bin, "-hide_banner", "-i", str(vid_original), "-i", str(vid_distorted),
            "-lavfi", "[0:v][1:v]libvmaf=log_fmt=json:log_path=vmaf_output.json",
            "-f", "null", "-"
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)  # nosec
            if result.returncode != 0:
                logger.error(f"VMAF computation failed: {result.stderr}")
                return None
            return self._parse_vmaf_output(result)
        except subprocess.TimeoutExpired:
            logger.error(f"VMAF computation timed out after {timeout} seconds")
            return None
        except Exception as e:
            logger.error(f"VMAF computation error: {str(e)}")
            return None


    def _parse_vmaf_output(self, result: subprocess.CompletedProcess) -> Optional[float]:
        json_path = Path("vmaf_output.json")

        if json_path.exists():
            try:
                import json
                with open(json_path, "r") as f:
                    vmaf_data = json.load(f)
                    if "pooled_metrics" in vmaf_data and "vmaf" in vmaf_data["pooled_metrics"]:
                        score = vmaf_data["pooled_metrics"]["vmaf"]["mean"]
                        logger.debug(f"Parsed VMAF score from JSON: {score}")
                        return float(score)
                    else:
                        logger.error("VMAF JSON output missing expected 'pooled_metrics.vmaf.mean' field")
            except Exception as e:
                logger.error(f"Failed to parse VMAF JSON: {str(e)}")
            finally:
                try:
                    json_path.unlink()
                except OSError as e:
                    logger.warning(f"Failed to delete {json_path}: {e}")

        stderr_output = result.stderr
        logger.debug(f"FFmpeg stderr: {stderr_output}")
        for line in stderr_output.split("\n"):
            if "VMAF score" in line:
                match = re.search(r"VMAF score[:\s]*([0-9.]+)", line)
                if match:
                    score = float(match.group(1))
                    logger.debug(f"Parsed VMAF score from stderr: {score}")
                    return score
            elif "vmaf=" in line.lower():
                match = re.search(r"vmaf=([0-9.]+)", line.lower())
                if match:
                    score = float(match.group(1))
                    logger.debug(f"Parsed VMAF score from stderr (vmaf=): {score}")
                    return score

        logger.error("Could not parse VMAF score from output")
        return None


    def _compute_vmaf_aux(self, file1_name: Path, file2_name: Path,
                        x: torch.Tensor, y: torch.Tensor, fps: int) -> Dict[str, float]:
        """Compute auxiliary VMAF information."""
        MB = 1024 * 1024
        filesize1 = file1_name.stat().st_size / MB
        filesize2 = file2_name.stat().st_size / MB
        duration1 = len(x) / fps
        duration2 = len(y) / fps
        bps1 = filesize1 / duration1 if duration1 > 0 else 0
        bps2 = filesize2 / duration2 if duration2 > 0 else 0

        return {
            "filesize1": filesize1,
            "filesize2": filesize2,
            "duration1": duration1,
            "duration2": duration2,
            "bps1": bps1,
            "bps2": bps2,
        }
