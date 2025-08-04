from pathlib import Path

import torch

from turbomark.augmentation.augmenter import Augmenter
from turbomark.data.loaders import VideoLoader
from turbomark.eval.video_metrics import VideoMetrics
from turbomark.eval.watermark_metrics import WatermarkMetrics
from turbomark.logger import logger
from turbomark.models.videoseal import VideoSealModel
from turbomark.runner.base import ModelRunner
from turbomark.watermark import WatermarkProcessor


class VideoSealRunner(ModelRunner):
    """
    Runner for VideoSeal model that operates on raw .mp4 videos using VideoLoader.
    Responsible for embedding watermarks, applying augmentations, extracting watermarks,
    and computing video quality and watermark accuracy metrics.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
        self.video_dir = Path(config.get("video_dir"))
        self.results_dir = Path(config.get("results_dir", "results"))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.output_resolution = (
            config.get("output_resolution", {}).get("width"),
            config.get("output_resolution", {}).get("height"),
        )
        self.backend = config.get("backend")
        self.max_videos = config.get("max_videos")
        self.num_workers = config.get("num_workers")
        self.video_loader = None
        self.watermark_processor = WatermarkProcessor(
            message_length=config.get("message_length")
        )
        self.augmenter_configs = []
        self.augmenters = []

    def _setup_data_loader(self):
        """
        Setup the VideoLoader from configuration.
        """
        self.video_loader = VideoLoader(
            output_resolution=self.output_resolution,
            num_workers=self.num_workers,
            backend=self.backend,
        )
        logger.debug("VideoLoader initialized with resolution %s and backend '%s'", self.output_resolution, self.backend)

    def _setup_model(self):
        """
        Setup the VideoSeal model instance.
        """
        self.model = VideoSealModel()
        self.model.train(False)
        logger.debug("VideoSeal model initialized and set to eval mode")

    def _setup_metrics(self):
        """
        Setup video and watermark metrics from configuration.
        """
        self.video_metrics = {}
        self.watermark_metrics = {}

        # Video metrics
        video_metrics_config = self.config["video_metrics"]
        vm = VideoMetrics()
        for name in video_metrics_config:
            if hasattr(vm, name):
                self.video_metrics[name] = getattr(vm, name)
            else:
                raise ValueError(f"Unknown video metric: {name}")
        logger.debug("Loaded video metrics: %s", list(self.video_metrics.keys()))

        # Watermark metrics
        watermark_metrics_config = self.config["watermark_metrics"]
        wm = WatermarkMetrics()
        for name in watermark_metrics_config:
            if hasattr(wm, name):
                self.watermark_metrics[name] = getattr(wm, name)
            else:
                raise ValueError(f"Unknown watermark metric: {name}")
        logger.debug("Loaded watermark metrics: %s", list(self.watermark_metrics.keys()))

    def _setup_augmenter_configs(self):
        """Create individual augmenter configs from main config."""
        aug_cfg = self.config.get("augmentation", {})
        all_augs = aug_cfg.get("augs", {})
        all_params = aug_cfg.get("augs_params", {})
        seed = self.config.get("seed", {}).get("augmentation")
        masks = aug_cfg.get("masks", {})
        generator = torch.Generator().manual_seed(seed)

        for aug_name, prob in all_augs.items():
            if prob <= 0.0:
                continue

            augs = {aug_name: 1.0}
            augs_params = {aug_name: all_params.get(aug_name, {})}

            augmenter = Augmenter(
                augs=augs,
                augs_params=augs_params,
                masks=masks,
                num_augs=1,
                generator=generator
            )
            augmenter.train(False)
            self.augmenters.append((aug_name, augmenter))
        logger.debug("Initialized %d augmenters", len(self.augmenters))

    def embed(
        self,
        video: torch.Tensor,
        watermark: torch.Tensor,
        is_video: bool = True
    ) -> torch.Tensor:
        """Embed watermark into video using the VideoSeal model."""
        return self.model.embed(video, watermark, is_video=is_video)

    def extract(self, video: torch.Tensor, is_video: bool) -> torch.Tensor:
        """Extract watermark from a possibly modified video."""
        return self.model.extract(video, is_video=is_video)

    def run(self):
        """
        Execute full pipeline over all videos:
        - load video
        - embed watermark
        - compute video quality
        - apply each augmentation
        - extract watermark
        - compute watermark accuracy
        - aggregate statistics
        """
        self.setup()
        results = {}
        video_paths = list(self.video_dir.glob("*.mp4"))
        if not video_paths:
            raise RuntimeError(f"No .mp4 videos found in {self.video_dir}")

        video_paths = video_paths[:self.max_videos]
        max_frames = 100  # Maximum number of frames to sample

        for idx, video_path in enumerate(video_paths):
            logger.info("[%d/%d] Processing %s", idx + 1, len(video_paths), video_path.name)

            video_tensor = self.video_loader.load_video(video_path)
            if video_tensor is None:
                logger.warning("Failed to load video: %s", video_path)
                continue

            if video_tensor.shape[-1] in [3, 4]:
                video_tensor = video_tensor.permute(0, 3, 1, 2)

            num_frames = video_tensor.shape[0]
            if num_frames > max_frames:
                random_indices = torch.randperm(num_frames)[:max_frames]
                random_indices = torch.sort(random_indices)[0]
                video_tensor = video_tensor[random_indices]
                logger.debug("Sampled %d random frames from %d total frames", max_frames, num_frames)

            watermark = self.watermark_processor.create_random_watermark(batch_size=1)
            embedded, _ = self.embed(video_tensor, watermark, is_video=True)
            logger.info("✓ Embedded watermark into %s", video_path.name)

            quality = self.evaluate_video_quality(video_tensor, embedded)
            self.store_video_quality(results, video_idx=idx, quality=quality)

            for aug_name, augmenter in self.augmenters:
                aug_video, _, _ = self.apply_augmentation(embedded, augmenter)
                extracted = self.extract(aug_video, is_video=True)
                metrics = self.evaluate_watermark_accuracy(watermark, extracted)
                self.store_watermark_metrics(results, video_idx=idx, aug_name=aug_name, metrics=metrics)

                metric_values_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
                logger.info("Accuracy for %s: %s", repr(augmenter), metric_values_str)

        logger.info("Finished processing all videos. Computing statistics...")
        self.compute_final_statistics(results)
        logger.info("All metrics and statistics computed successfully. Results stored in %s", self.results_dir)
