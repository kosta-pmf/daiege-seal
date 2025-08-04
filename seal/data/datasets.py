import os
import random
import sys
import threading
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from turbomark.data.loaders import VideoLoader
from turbomark.logger import logger


def custom_collate_fn(batch):
    """Custom collate function for VideoDataset"""
    batch = [item for item in batch if item is not None and item != []]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


def create_data_loader(video_dir: str = "dataset",
                       batch_size: int = 4,
                       backend: str = "decord",
                       shuffle: bool = True,
                       output_resolution: Tuple[int, int] = (256, 256),
                       load_full_videos: bool = False,
                       skip_short_videos: bool = False,
                       skip_long_videos: bool = False,
                       clips_per_video: int = 1,
                       frames_per_clip: int = 16,
                       allow_clip_overlap: bool = False,
                       num_workers: int = 1,
                       use_buffer: bool = True,
                       max_buffer_size: int = 100) -> DataLoader:
    """
    Create a PyTorch DataLoader for loading video or clip batches.

    Args:
        video_dir (str): Directory containing video files.
        batch_size (int): Number of videos/clips per batch.
        backend (str): Backend used for decoding.
        shuffle (bool): Whether to shuffle the dataset.
        output_resolution (Tuple[int, int]): Output resolution for each frame.
        load_full_videos (bool): Load entire videos instead of clips.
        skip_short_videos (bool): Skip too-short videos in clip mode.
        skip_long_videos (bool): Skip overly large videos.
        clips_per_video (int): Number of clips per video.
        frames_per_clip (int): Number of frames per clip.
        allow_clip_overlap (bool): Allow clip overlap in temporal sampling.
        num_workers (int): DataLoader workers.
        use_buffer (bool): Enable caching of decoded videos.
        max_buffer_size (int): Size of in-memory video buffer.

    Returns:
        DataLoader: PyTorch DataLoader ready for training/inference.
    """

    if load_full_videos and batch_size != 1:
        logger.warning(f"Batch size forced to 1 when load_full_videos=True (was {batch_size})")
        batch_size = 1

    dataset = VideoDataset(
        video_dir=video_dir,
        backend=backend,
        output_resolution=output_resolution,
        load_full_videos=load_full_videos,
        skip_short_videos=skip_short_videos,
        skip_long_videos=skip_long_videos,
        clips_per_video=clips_per_video,
        frames_per_clip=frames_per_clip,
        allow_clip_overlap=allow_clip_overlap,
        num_workers=num_workers,
        use_buffer=use_buffer,
        max_buffer_size=max_buffer_size,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=custom_collate_fn,
        persistent_workers=False,
        multiprocessing_context="fork" if sys.platform == "darwin" else None,
    )

    return dataloader


class VideoDataset(Dataset):
    """
    A PyTorch Dataset for loading videos or clips from a directory.

    Supports full video loading or clip-based loading with options for
    backend selection, buffering, resolution adjustment, and filtering
    based on length or size.

    Args:
        video_dir (str): Directory containing .mp4 video files.
        backend (str): Decoding backend to use (e.g., 'decord', 'torchcodec').
        output_resolution (Tuple[int, int]): Target output resolution (W, H).
        load_full_videos (bool): Load entire videos instead of clips.
        skip_short_videos (bool): Skip videos shorter than required clip length.
        skip_long_videos (bool): Skip videos larger than max_video_size_mb.
        clips_per_video (int): Number of clips to extract per video.
        frames_per_clip (int): Number of frames in each clip.
        allow_clip_overlap (bool): Allow temporal overlap between clips.
        max_video_size_mb (int): Skip videos larger than this size.
        num_workers (int): Number of workers used for video decoding.
        use_buffer (bool): Cache decoded videos to speed up access.
        max_buffer_size (int): Maximum number of videos to buffer in memory.
    """

    def __init__(self,
                 video_dir: str = "dataset",
                 backend: str = "decord",
                 output_resolution: Tuple[int, int] = (256, 256), # use (-1, -1) to keep original resolution
                 load_full_videos: bool = False,
                 skip_short_videos: bool = False, # only when loading clips i.e. load_full_videos=False
                 skip_long_videos: bool = False,
                 clips_per_video: int = 1, # only when loading clips i.e. load_full_videos=False
                 frames_per_clip: int = 16, # only when loading clips i.e. load_full_videos=False
                 allow_clip_overlap: bool = False, # only when loading clips i.e. load_full_videos=False
                 max_video_size_mb: int = 1024, # 1GB in MB, skip videos larger than this
                 num_workers: int = 4,
                 use_buffer: bool = True, # only when loading clips i.e. load_full_videos=False
                 max_buffer_size: int = 100):

        self.video_dir = Path(video_dir)
        self.output_resolution = output_resolution
        self.load_full_videos = load_full_videos

        self.skip_short_videos = skip_short_videos
        self.clips_per_video = clips_per_video
        self.frames_per_clip = frames_per_clip
        self.allow_clip_overlap = allow_clip_overlap

        self.skip_long_videos = skip_long_videos
        self.max_video_size_mb = max_video_size_mb

        self.num_workers = num_workers

        self.decoder = VideoLoader(output_resolution=self.output_resolution,
                                    num_workers=self.num_workers,
                                    backend=backend)

        # Buffer for caching loaded videos (thread-safe)
        self.use_buffer = use_buffer
        self.max_buffer_size = max_buffer_size
        self.video_buffer = {}
        self._buffer_lock = None # Will be created per process to avoid pickle issues

        self.video_paths = list(self.video_dir.rglob("*.mp4"))

        if (not isinstance(self.output_resolution, (tuple, list, np.ndarray)) or len(self.output_resolution) != 2):
            self.output_resolution = (-1, -1) # keep original resolution

        if self.skip_long_videos:
            self.video_paths = [
                p for p in self.video_paths
                if os.path.getsize(p) <= self.max_video_size_mb * 1024 * 1024
            ]

        if not self.video_paths:
            raise RuntimeError(f"No videos found in directory: {self.video_dir}")

        logger.info(f"Found {len(self.video_paths)} video files")


    @property
    def buffer_lock(self):
        """Lazy creation of buffer lock to avoid pickle issues"""
        if self._buffer_lock is None:
            self._buffer_lock = threading.Lock()
        return self._buffer_lock

    def __len__(self):
        return len(self.video_paths) if self.load_full_videos else len(self.video_paths) * self.clips_per_video

    def __getitem__(self, idx):
        if self.load_full_videos:
            return self._get_full_video(idx)
        else:
            video_idx = idx // self.clips_per_video
            clip_idx = idx % self.clips_per_video
            return self._get_video_clip(video_idx, clip_idx)

    def _get_full_video(self, idx: int):
        video = self.decoder.load_video(self.video_paths[idx])
        if video is None or len(video) == 0:
            logger.warning(f"Failed to load video {self.video_paths[idx]}")
            return None
        return video

    def _get_video_clip(self, video_idx: int, clip_idx: int):
        """Get a clip from video with buffering support"""
        video_path = self.video_paths[video_idx]

        if self.use_buffer:
            with self.buffer_lock:
                if video_path in self.video_buffer:
                    clips = self.video_buffer[video_path]
                    return clips[min(clip_idx, len(clips) - 1)]

        loaded_video = False
        while not loaded_video:
            video = self.decoder.load_video(video_path)
            if self.skip_short_videos and len(video) < self.frames_per_clip * self.clips_per_video:
                logger.warning(f"Skipping video {video_path} because it is shorter than required")
                video = None

            if video is not None and len(video) > 0:
                loaded_video = True
            else:
                video_idx = random.randint(0, len(self.video_paths) - 1) # nosec B311
                video_path = self.video_paths[video_idx]

        clips = self._split_into_clips(video)

        if self.use_buffer and clips:
            with self.buffer_lock:
                if len(self.video_buffer) >= self.max_buffer_size:
                    n_remove = max(1, int(0.1 * self.max_buffer_size))
                    for _ in range(n_remove):
                        self.video_buffer.pop(next(iter(self.video_buffer)))

                self.video_buffer[video_path] = clips

        return clips[min(clip_idx, len(clips) - 1)] if clips else torch.zeros((self.frames_per_clip, 3, *self.output_resolution))

    def _split_into_clips(self, video: torch.Tensor) -> list:
        """
        Split a decoded video into evenly spaced clips.

        Pads the video if it's shorter than the required total length.

        Args:
            video (torch.Tensor): Tensor of shape (T, C, H, W)

        Returns:
            List[torch.Tensor]: List of clips with shape (frames_per_clip, C, H, W)
        """
        total_frames = len(video)
        frames_needed = self.frames_per_clip * self.clips_per_video
        if self.allow_clip_overlap:
            frames_needed = self.frames_per_clip + self.clips_per_video - 1

        if total_frames < frames_needed:
            padding_needed = frames_needed - total_frames
            last_frame = video[-1:] if total_frames > 0 else torch.zeros_like(video[:1])
            padding = last_frame.repeat(padding_needed, 1, 1, 1)
            video = torch.cat([video, padding], dim=0)

        start_indices = np.linspace(0, total_frames - self.frames_per_clip, self.clips_per_video, dtype=int)
        return [video[start:start + self.frames_per_clip] for start in start_indices]

    def clear_buffer(self):
        with self.buffer_lock:
            self.video_buffer.clear()
