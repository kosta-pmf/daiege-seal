import io
import subprocess  # nosec B404
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class VideoCompression(nn.Module):
    """
    Simulate video compression artifacts by compressing and decompressing
    a video using ffmpeg. Includes support for straight-through estimator.
    """

    def __init__(self, codec: str = "libx264", crf: int = 28, fps: int = 24):
        super().__init__()
        self.codec = codec
        self.crf = crf
        self.fps = int(fps)
        self.pix_fmt = "yuv420p"

    def _preprocess_frames(self, frames: torch.Tensor) -> np.ndarray:
        frames = frames.clamp(0, 1).permute(0, 2, 3, 1)
        return (frames * 255).to(torch.uint8).detach().cpu().numpy()

    def _postprocess_frames(self, frames: List[np.ndarray]) -> torch.Tensor:
        if len(frames) == 0:
            raise ValueError("No frames were returned after decompression.")
        frames = np.stack(frames).astype(np.float32) / 255.0
        return torch.from_numpy(frames).permute(0, 3, 1, 2)

    def _compress_frames(self, buffer: io.BytesIO, frames: np.ndarray) -> io.BytesIO:
        assert frames.ndim == 4 and frames.shape[-1] == 3, f"Expected (T, H, W, 3), got {frames.shape}" # nosec B101

        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{frames.shape[2]}x{frames.shape[1]}",
            "-r", str(self.fps),
            "-i", "pipe:",
            "-c:v", self.codec,
            "-crf", str(self.crf),
            "-preset", "veryfast",
            "-pix_fmt", self.pix_fmt,
            "-f", "matroska",
            "pipe:"
        ]

        try:
            input_pipe = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) # nosec B603 B607

            stdout_data, stderr_data = input_pipe.communicate(input=frames.tobytes())
            buffer.write(stdout_data)
            buffer.seek(0)

            if input_pipe.returncode != 0:
                raise RuntimeError(f"[FFmpeg] Failed with return code {input_pipe.returncode}:\n{stderr_data.decode()}")

            return buffer

        except Exception as e:
            raise RuntimeError(f"Compression failed: {e}")

    def _decompress_frames(self, buffer: io.BytesIO, num_frames: int, height: int, width: int) -> List[np.ndarray]:
        output_frames = []

        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-i", "pipe:",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-vcodec", "rawvideo",
                "pipe:",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) # nosec B603 B607

        proc.stdin.write(buffer.getvalue())
        proc.stdin.close()
        raw_data = proc.stdout.read()
        proc.wait()

        frame_size = height * width * 3
        for i in range(num_frames):
            start = i * frame_size
            end = start + frame_size
            frame = np.frombuffer(raw_data[start:end], dtype=np.uint8)
            if frame.size != frame_size:
                break
            frame = frame.reshape((height, width, 3))
            output_frames.append(frame)

        return output_frames

    def forward(
        self,
        frames: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        crf: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        original_shape = frames.shape

        H, W = frames.shape[-2], frames.shape[-1]
        if H % 2 != 0 or W % 2 != 0:
            pad_h = H % 2
            pad_w = W % 2
            frames = nn.functional.pad(frames, (0, pad_w, 0, pad_h), value=0)
            if mask is not None:
                mask = nn.functional.pad(mask, (0, pad_w, 0, pad_h), value=0)

        input_frames = self._preprocess_frames(frames)

        with io.BytesIO() as buffer:
            buffer = self._compress_frames(buffer, input_frames)
            output_frames = self._decompress_frames(buffer,
                                                    num_frames=frames.shape[0],
                                                    height=frames.shape[2],
                                                    width=frames.shape[3])

        output_tensor = self._postprocess_frames(output_frames).to(frames.device)

        if output_tensor.shape != original_shape:
            output_tensor = output_tensor[:, :, :original_shape[2], :original_shape[3]]

        if self.training:
            compressed = frames + (output_tensor - frames).detach()
        else:
            compressed = output_tensor

        return compressed, mask

    def __repr__(self) -> str:
        return f"VideoCompression(codec={self.codec}, crf={self.crf}, fps={self.fps})"


class H264(VideoCompression):
    """
    Specialized VideoCompression that randomizes CRF within a range.
    """

    def __init__(self, min_crf: int = 23, max_crf: int = 28, fps: int = 24):
        super().__init__(codec="libx264", fps=fps)
        if min_crf is None or max_crf is None:
            raise ValueError("min_crf and max_crf must be provided")

        self.min_crf = min_crf
        self.max_crf = max_crf
    def get_random_crf(self, generator: Optional[torch.Generator] = None) -> int:
        return torch.randint(self.min_crf, self.max_crf + 1, (1,), generator=generator).item()

    def forward(
        self,
        frames: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        crf: Optional[int] = None,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        crf = crf if crf is not None else self.get_random_crf(generator=generator)
        return super().forward(frames, mask=mask, crf=crf)

    def __repr__(self) -> str:
        return f"H264(min_crf={self.min_crf}, max_crf={self.max_crf}, fps={self.fps})"
