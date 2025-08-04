# src/exporters/torchscript_exporter.py
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

from turbomark.utils import logger

from .base import Exporter


class TorchScriptExporter(Exporter):
    def __init__(self, precision: str = "fp16", strict_trace: bool = True, scripting_first: bool = True, freeze: bool = True, optimize_for_inference: bool = False):
        super().__init__()
        if precision not in ["fp16", "fp32"]:
            raise ValueError(f"Invalid precision: {precision}")
        self.precision = precision
        self.strict_trace = strict_trace
        self.scripting_first = scripting_first
        self.freeze = freeze
        self.optimize_for_inference = optimize_for_inference

    def _script_or_trace(self, model: torch.nn.Module, example_inputs: Tuple[torch.Tensor, ...]) -> torch.jit.ScriptModule:
        """
        Prefer scripting (captures control flow), fallback to trace if needed.
        If scripting fails, try tracing with the provided example inputs.
        If tracing fails, raise an error.
        Args:
            model: The model to script or trace.
            example_inputs: The example inputs to use for tracing.
        Returns:
            The scripted or traced model.
        """
        model.eval()
        if self.scripting_first:
            try:
                return torch.jit.script(model)
            except Exception as e_script:
                if not example_inputs:
                    raise RuntimeError(f"Scripting failed and no example inputs provided for tracing: {e_script}") from e_script
                logger.warning("Scripting failed, trying tracing...")
                traced = torch.jit.trace(model, example_inputs, strict=self.strict_trace)
                with torch.inference_mode():
                    alt = tuple(torch.randn_like(x) if x.is_floating_point() else x for x in example_inputs)
                    _ = traced(*alt) # Validate trace with a different input to catch data‑dependent control flow
            return traced
        else:
            traced = torch.jit.trace(model, example_inputs, strict=self.strict_trace)
            try:
                return torch.jit.script(model)
            except Exception:
                return traced

    def _load_model(self, model_or_path, example_inputs: Tuple[torch.Tensor, ...]):
        """
        Load a model from a path or a PyTorch model.
        Args:
            model_or_path: The model to load. Can be a path to a .pt/.ts/.jit file or a PyTorch model.
            example_inputs: Example inputs for tracing if needed.
        Returns:
            A PyTorch model.
        """
        if isinstance(model_or_path, torch.jit.RecursiveScriptModule):
            model = model_or_path  # already scripted
        elif isinstance(model_or_path, torch.nn.Module):
            if self.precision == "fp16":
                model_or_path = model_or_path.half()
                example_inputs = tuple(
                    t.half() if isinstance(t, torch.Tensor) and t.dtype.is_floating_point else t
                    for t in example_inputs
                )
            model = self._script_or_trace(model_or_path, example_inputs)
        elif isinstance(model_or_path, (str, Path)) and (model_or_path.endswith(".pt") or model_or_path.endswith(".pth")):
            model = torch.load(model_or_path, map_location="cpu").eval() #nosec B614
        else:
            raise TypeError("TorchScriptExporter expects an eager nn.Module or a ScriptModule.")
        return model

    def export(self, model_or_path, model_name: str, example_inputs: Tuple[torch.Tensor, ...], output_dir: str) -> None:
        """
        Export a model to TorchScript.
        Args:
            model_or_path: The model to export. Can be a path to a .pt/.ts/.jit file or a PyTorch model.
            model_name: The name of the model.
            example_inputs: The example inputs to use for tracing.
            output_dir: The directory to save the exported model.
        """
        out_path = Path(output_dir) / model_name / f"{model_name}.ts"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        model = self._load_model(model_or_path, example_inputs)

        # Optional freeze / optimize

        # --- Skipped: freeze/optimize block ---
        # if self.freeze:
        #     try:
        #         # Freeze prunes unused weights/branches and inlines constants.
        #         model = torch.jit.freeze(model)
        #     except Exception:
        #         pass
        # if self.optimize_for_inference:
        #     try:
        #         model = torch.jit.optimize_for_inference(model)
        #     except Exception:
        #         pass

        try:
            torch.jit.save(model, str(out_path))
            logger.info(f"Saved model to: {out_path}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            raise
