from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch

from turbomark.utils import logger

from .base import Exporter


class PyTorchExporter(Exporter):
    def __init__(self, precision: str = "fp32", save_state_dict: bool = False):
        super().__init__()
        if precision not in ["fp16", "fp32"]:
            raise ValueError(f"Invalid precision: {precision}")
        self.precision = precision
        self.save_state_dict = save_state_dict  # Save only the state dict (no model architecture, only weights)

    def _load_model(self, model_or_path) -> torch.nn.Module:
        """
        Load a model from a path or a PyTorch model.
        Args:
            model_or_path: The model to load. Can be a path to a .pt/.pth file or a PyTorch model.
        Returns:
            A PyTorch model.
        """
        if isinstance(model_or_path, torch.nn.Module):
            model = model_or_path
        elif isinstance(model_or_path, (str, Path)):
            model_path = Path(model_or_path)
            if model_path.suffix in [".pt", ".pth"]:
                # Try loading as full model first, fallback to state dict
                try:
                    model = torch.load(model_path, map_location="cpu") #nosec B614
                    if isinstance(model, dict):
                        raise ValueError("Loaded state dict but expected full model")
                except Exception:
                    # Assume it's a state dict, need model architecture
                    raise ValueError("Cannot load state dict without model architecture. Pass nn.Module instance instead.")
            else:
                raise ValueError(f"Unsupported file extension: {model_path.suffix}")
        else:
            raise TypeError("PyTorchExporter expects an nn.Module or path to .pt/.pth file.")

        return model

    def _prepare_model(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Prepare model for export by setting precision and eval mode.
        Args:
            model: The model to prepare.
        Returns:
            Prepared model.
        """
        model.eval()

        if self.precision == "fp16":
            model = model.half()
        elif self.precision == "fp32":
            model = model.float()

        return model

    def export(self, model_or_path: Union[torch.nn.Module, str, Path],
               model_name: str,
               example_inputs: Tuple[torch.Tensor, ...],
               output_dir: str) -> None:
        """
        Export a model to PyTorch native format.
        Args:
            model_or_path: The model to export. Can be a path to a .pt/.pth file or a PyTorch model.
            model_name: The name of the model.
            example_inputs: The example inputs (unused for PyTorch export but kept for API consistency).
            output_dir: The directory to save the exported model.
        """
        out_path = Path(output_dir) / model_name / f"{model_name}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        model = self._load_model(model_or_path)
        model = self._prepare_model(model)

        try:
            if self.save_state_dict:
                # Save only the state dict (no model architecture, only weights)
                torch.save(model.state_dict(), str(out_path))
                logger.info(f"Saved model state dict to: {out_path}")
            else:
                # Save the entire model
                torch.save(model, str(out_path))
                logger.info(f"Saved full model to: {out_path}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise
