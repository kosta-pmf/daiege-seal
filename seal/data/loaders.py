from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from turbomark.data.backends import available_backends
from turbomark.logger import logger


class VideoLoader:
    """Video decoding utility that supports multiple backends.

    Supports: torchcodec, decord, torchvision, opencv.
    Automatically falls back to the first available backend if the preferred one is unavailable.
    """

    def __init__(self, output_resolution=(256, 256), num_workers=4, backend="decord", fallback: bool = True):
        """
        Args:
            output_resolution (Tuple[int, int]): Desired output resolution as (width, height). Use (-1, -1) to keep original size.
            num_workers (int): Number of workers used (for interface parity; currently unused).
            backend (str): Preferred video decoding backend.
            fallback (bool): If True, fall back to another available backend if the preferred one is not found.
        """
        self.output_resolution = output_resolution
        self.num_workers = num_workers
        self.backend = self._get_backend(backend, fallback=fallback)

    def _get_backend(self, preferred: str, fallback: bool) -> str:
        """Selects a backend, with an option to fallback.

        Args:
            preferred (str): The desired backend.
            fallback (bool): If `True`, will search for another available backend
                if the preferred one is not available. If `False`, will raise
                an error if the preferred backend is not available.

        Returns:
            str: The name of the selected backend.

        Raises:
            RuntimeError: If the preferred backend is unavailable and fallback is
                disabled, or if no backends are available at all.
        """
        if preferred in available_backends and available_backends[preferred]:
            logger.debug(f"Using preferred backend: '{preferred}'")
            return preferred

        if not fallback:
            raise RuntimeError(f"Preferred backend '{preferred}' is not available and fallback is disabled.")

        logger.warning(f"Preferred backend '{preferred}' unavailable. Searching for a fallback...")
        for fallback_name in ["torchcodec", "decord", "opencv", "torchvision"]: # TODO: Order based on benchmark performance
            if available_backends.get(fallback_name):
                logger.warning(f"Falling back to '{fallback_name}'")
                return fallback_name

        raise RuntimeError("No supported video backend available.")

    def load_video(self, video_path: Path):
        """Load a video using the selected backend.

        Args:
            video_path (Path): Path to the video file.

        Returns:
            torch.Tensor: Video tensor of shape (T, C, H, W).
        """
        if self.backend == "torchcodec":
            return self._load_with_torchcodec(video_path)
        elif self.backend == "torchvision":
            return self._load_with_torchvision(video_path)
        elif self.backend == "decord":
            return self._load_with_decord(video_path)
        elif self.backend == "opencv":
            return self._load_with_opencv(video_path)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _load_with_torchcodec(self, path: Path):
        """Load video using TorchCodec with resizing and normalization."""
        from torchcodec.decoders import VideoDecoder
        from torchvision.transforms.v2.functional import resize

        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            decoder = VideoDecoder(str(path), device=device, num_ffmpeg_threads=4)
            video = decoder[:]  # returns (T, C, H, W)

            if self.output_resolution != (-1, -1):
                video = resize(video, self.output_resolution)

            if video.dtype == torch.uint8:
                video = video.float() / 255.0
            else:
                video = video.float()

            return video

        except Exception as e:
            logger.warning(f"TorchCodec error for {path}: {e}")
            return None

    def _load_with_torchvision(self, path: Path):
        """Load video using TorchVision VideoReader"""
        from torchvision.io import VideoReader
        from torchvision.transforms.v2.functional import resize

        try:
            reader = VideoReader(str(path), stream='video', num_threads=self.num_workers)
            frames = [frame['data'] for frame in reader]
            if not frames:
                return None
            video = torch.stack(frames)

            if self.output_resolution != (-1, -1):
                video = resize(video, self.output_resolution)

            video = video.float() / 255.0
            return video

        except Exception as e:
            logger.warning(f"TorchVision VideoReader error for {path}: {e}")
            return None


    def _load_with_decord(self, path: Path):
        """Decode video using decord."""
        import decord

        try:
            decord.bridge.set_bridge("torch")

            if self.output_resolution != (-1, -1):
                vr = decord.VideoReader(
                    str(path),
                    ctx=decord.cpu(0),
                    width=self.output_resolution[1],
                    height=self.output_resolution[0],
                    num_threads=self.num_workers
                )
            else:
                vr = decord.VideoReader(
                    str(path),
                    ctx=decord.cpu(0),
                    num_threads=self.num_workers
                )

            video = vr.get_batch(list(range(len(vr))))  # Decord bridge with torch returns (T, H, W, C)

            video = video.float() / 255.0
            return video

        except Exception as e:
            logger.warning(f"Decord error for {path}: {e}")
            return None

    def _load_with_opencv(self, path: Path):
        """Decode video using OpenCV with per-frame resize and multithreading via ThreadPoolExecutor."""
        import cv2

        def process_frame(frame, frame_idx):
            """Convert BGR to RGB, resize frame if needed, handle exceptions."""
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.output_resolution != (-1, -1):
                    # output_resolution assumed (height, width)
                    frame_rgb = cv2.resize(frame_rgb, (self.output_resolution[1], self.output_resolution[0]))
                return frame_idx, frame_rgb
            except Exception as e:
                logger.warning(f"Error processing frame {frame_idx}: {e}")
                return frame_idx, None

        try:
            cap = cv2.VideoCapture(str(path))
            frames = []
            frame_idx = 0

            # Read all frames from the video
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append((frame.copy(), frame_idx))
                frame_idx += 1
            cap.release()

            if not frames:
                return None

            # Process frames in parallel
            processed_frames = {}
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = {executor.submit(process_frame, f, idx): idx for f, idx in frames}
                for future in as_completed(futures):
                    idx, result = future.result()
                    if result is not None:
                        processed_frames[idx] = result

            # Reassemble frames in order
            ordered_frames = [processed_frames[i] for i in range(len(frames)) if i in processed_frames]
            if not ordered_frames:
                return None

            video_np = np.stack(ordered_frames)
            video = torch.from_numpy(video_np).float() / 255.0
            return video

        except Exception as e:
            logger.warning(f"OpenCV error for {path}: {e}")
            return None
