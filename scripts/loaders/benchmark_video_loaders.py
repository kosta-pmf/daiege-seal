"""
Benchmark script for video loading backends with CLI and YAML config support.
Compares performance across torchcodec, torchvision, decord, and opencv.
"""

import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from turbomark.data.loaders import VideoLoader
from turbomark.logger import logger
from turbomark.utils import load_config


def parse_args_with_overrides(config: Dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video loading benchmark")

    parser.add_argument("--video-dir", default=config.get("video_dir", "dataset"))
    parser.add_argument(
        "--output-resolution",
        type=int,
        nargs=2,
        default=[config.get("output_resolution", {}).get("width", 256),
                 config.get("output_resolution", {}).get("height", 256)],
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument("--max-videos", type=int, default=config.get("max_videos", 10),
                        help="Use 0 for all videos")
    parser.add_argument("--num-workers", type=int, default=config.get("num_workers", 1))
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["torchcodec", "torchvision", "decord", "opencv"],
        default=config.get("backends", None),
        help="Backends to benchmark (default: all)",
    )

    return parser.parse_args()


class VideoLoaderBenchmark:
    def __init__(
        self,
        video_dir: str,
        output_resolution: Tuple[int, int],
        max_videos: Optional[int],
        num_workers: int,
        backends: Optional[List[str]],
    ):
        self.video_dir = Path(video_dir)
        self.output_resolution = output_resolution
        self.max_videos = max_videos
        self.num_workers = num_workers
        self.backends = backends or ["torchcodec", "torchvision", "decord", "opencv"]
        self.video_paths = list(self.video_dir.rglob("*.mp4"))[:max_videos or None]
        if not self.video_paths:
            raise ValueError(f"No MP4 files found in {video_dir}")
        self.results: Dict[str, Dict] = {}

    def benchmark_backend(self, backend_name: str) -> Dict:
        logger.info(f"🧪 Benchmarking backend: {backend_name}")
        try:
            loader = VideoLoader(
                output_resolution=self.output_resolution,
                num_workers=self.num_workers,
                backend=backend_name,
                fallback=False,
            )
        except Exception as e:
            logger.warning(f"Failed to init {backend_name}: {e}")
            return {"available": False}

        times, succ, frames = [], 0, 0
        for idx, path in enumerate(self.video_paths, start=1):
            logger.debug(f"Loading [{idx}/{len(self.video_paths)}] {path.name}")
            t0 = time.time()
            video = loader.load_video(path)
            t1 = time.time()
            if video is not None:
                elapsed = t1 - t0
                times.append(elapsed)
                succ += 1
                frames += video.shape[0]
                logger.debug(f"Elapsed: {elapsed:.3f}s, shape {video.shape}")
            else:
                logger.warning(f"Failed to load {path.name}")

        if not times:
            return {"available": True, "successful_loads": 0, "total_videos": len(self.video_paths)}

        return {
            "available": True,
            "successful_loads": succ,
            "total_videos": len(self.video_paths),
            "avg_time": np.mean(times),
            "std_time": np.std(times),
            "min_time": np.min(times),
            "max_time": np.max(times),
            "total_frames": frames,
            "all_times": times,
        }

    def run(self):
        logger.info("🔍 Starting benchmark")
        logger.info(f"Video dir: {self.video_dir}, resolution: {self.output_resolution}, "
                    f"videos: {len(self.video_paths)}, workers: {self.num_workers}")
        for b in self.backends:
            self.results[b] = self.benchmark_backend(b)
        self._print_results()

    def _print_results(self):
        logger.info("BENCHMARK RESULTS")
        logger.info("=" * 60)

        available = {
            name: result
            for name, result in self.results.items()
            if result.get("available", False) and result.get("successful_loads", 0) > 0
        }

        if not available:
            logger.warning("No successful backend results to display.")
            return

        sorted_results = sorted(available.items(), key=lambda kv: kv[1]["avg_time"])

        header = f"{'Backend':<12} {'Success Rate':<12} {'Avg Time':<10} {'Min Time':<10} {'Max Time':<10}"
        separator = "-" * len(header)
        logger.info(header)
        logger.info(separator)

        for i, (backend, result) in enumerate(sorted_results):
            success_rate = f"{result['successful_loads']}/{result['total_videos']}"
            avg = f"{result['avg_time']:.3f}s"
            mn = f"{result['min_time']:.3f}s"
            mx = f"{result['max_time']:.3f}s"
            rank = ["🥇", "🥈", "🥉", "4️⃣"][min(i, 3)]
            logger.info(f"{rank} {backend:<10} {success_rate:<12} {avg:<10} {mn:<10} {mx:<10}")



def main():
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", default="configs/loaders/video_loader_benchmark.yaml")
    base_args, _ = base.parse_known_args()
    config = load_config(Path(base_args.config))

    args = parse_args_with_overrides(config)
    config = {**config, **vars(args)}
    if args.max_videos == 0:
        config["max_videos"] = None
    config["output_resolution"] = tuple(args.output_resolution)

    logger.info(f"Final config:\n{config}")

    benchmark = VideoLoaderBenchmark(
        video_dir=config["video_dir"],
        output_resolution=config["output_resolution"],
        max_videos=config["max_videos"],
        num_workers=config["num_workers"],
        backends=config.get("backends"),
    )
    benchmark.run()


if __name__ == "__main__":
    main()
