from abc import ABC, abstractmethod
from typing import Any

from turbomark.augmentation.augmenter import Augmenter
from turbomark.utils import (aggregate_metrics_by_name,
                             compute_metric_statistics, save_histogram)


class BaseRunner(ABC):
    """
    Abstract base class for all runners.
    Defines the common interface and lifecycle for model benchmarking.
    """

    def __init__(self, config: dict):
        self.config = config

    def setup(self) -> None:
        """
        Optional shared setup method. Override if needed.
        """
        pass

    @abstractmethod
    def run(self) -> Any:
        """
        Run the complete pipeline: loading data, embedding, augmentation, extraction, evaluation.
        Must be implemented by all subclasses.
        """
        pass


class ModelRunner(BaseRunner):
    """
    Base class for runners that operate on a model.
    Adds lifecycle hooks for embedding, extraction, augmentation, and evaluation.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.model = None
        self.data_loader = None
        self.augmenter_configs = []
        self.video_metrics = []
        self.watermark_metrics = []
        self.results_storage = {}

    def setup(self):
        """
        Setup data loader, metrics, and augmenter configs.
        Override in subclasses for model-specific setup.
        """
        self._setup_data_loader()
        self._setup_metrics()
        self._setup_augmenter_configs()
        self._setup_model()

    @abstractmethod
    def embed(self, video: Any, mask: Any = None) -> Any:
        """Embed watermark into video."""
        pass

    @abstractmethod
    def extract(self, video: Any) -> Any:
        """Extract watermark from video."""
        pass

    @abstractmethod
    def _setup_data_loader(self):
        """Setup data loader. Model-specific implementation."""
        pass

    @abstractmethod
    def _setup_model(self):
        """Setup model. Model-specific implementation."""
        pass

    def _setup_metrics(self):
        """Setup video and watermark metrics from config."""
        pass

    def _setup_augmenter_configs(self):
        """Create individual augmenter configs from main config."""
        pass

    def apply_augmentation(self, video: Any, augmenter: Augmenter, generator: Any = None) -> tuple[Any, Any]:
        """Apply augmentation using current augmenter."""
        if augmenter is None:
            return video
        return augmenter(video, generator=generator, is_video = True)

    def evaluate_video_quality(self, original: Any, modified: Any) -> dict:
        results = {}
        for name, metric in self.video_metrics.items():
            results[name] = metric(original, modified)
        return results

    def evaluate_watermark_accuracy(self, extracted: Any, ground_truth: Any = None) -> dict:
        """Evaluate watermark extraction accuracy."""
        results = {}
        for name, metric in self.watermark_metrics.items():
            results[name] = metric(extracted, ground_truth)
        return results

    def store_video_quality(self, results: dict, video_idx: int, quality: dict):
        """Store video quality metrics in results structure (no augmentation)."""
        if 'video_quality' not in results:
            results['video_quality'] = {}
        results['video_quality'][video_idx] = quality

    def store_watermark_metrics(self, results: dict, video_idx: int, aug_name: str, metrics: dict):
        """Store watermark accuracy metrics in results structure."""
        if 'watermark_accuracy' not in results:
            results['watermark_accuracy'] = {}
        if aug_name not in results['watermark_accuracy']:
            results['watermark_accuracy'][aug_name] = {}
        results['watermark_accuracy'][aug_name][video_idx] = metrics

    def compute_final_statistics(self, results: dict):
        """Compute mean/std/min/max/histograms for all metrics and augmentations."""
        results['statistics'] = {
            'video_quality': {},
            'watermark_accuracy': {}
        }

        # Video quality
        if "video_quality" in results:
            grouped_vq = aggregate_metrics_by_name(results["video_quality"])
            for metric_name, values in grouped_vq.items():
                stats = compute_metric_statistics(values)
                results["statistics"]["video_quality"][metric_name] = stats

                # Save histogram image
                hist_img_path = self.results_dir / f"histogram_video_quality_{metric_name}.png"
                save_histogram(stats["histogram"], title=f"Video Quality - {metric_name}", save_path=hist_img_path)

        # Watermark accuracy (per augmentation)
        for aug_name, videos in results.get('watermark_accuracy', {}).items():
            results["statistics"]["watermark_accuracy"][aug_name] = {}
            grouped = aggregate_metrics_by_name(videos)
            for metric_name, values in grouped.items():
                stats = compute_metric_statistics(values)
                results["statistics"]["watermark_accuracy"][aug_name][metric_name] = stats

                # Save histogram image
                hist_img_path = self.results_dir / f"histogram_wm_{aug_name}_{metric_name}.png"
                save_histogram(stats["histogram"], title=f"WM Accuracy - {aug_name} - {metric_name}", save_path=hist_img_path)
