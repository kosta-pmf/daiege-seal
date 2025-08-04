from abc import ABC

from .base_embedder import BaseEmbedder
from .base_extractor import BaseExtractor


class BaseWatermarkModel(BaseEmbedder, BaseExtractor, ABC):
    """
    Combined abstract interface for watermark models that implement
    both embedding and extraction.

    Subclasses must implement:
        - embed(input, **kwargs)
        - extract(input, **kwargs)
    """

    def __init__(self):
        super().__init__()
