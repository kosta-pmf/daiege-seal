from pathlib import Path

import torch

from turbomark.logger import logger

from .base import Exporter
from .onnx_patches import apply_legacy_symbolic_patches  # ReLU + interpolate


class ONNXExporter(Exporter):
    def __init__(self, opset: int = 18, do_constant_folding: bool = True, dynamo: bool = False, precision: str = "fp16", apply_patches: bool = False, dynamic_axes: dict = None, input_names: list = None, output_names: list = None):
        self.opset = opset
        self.do_constant_folding = do_constant_folding
        self.dynamo = dynamo
        self.precision = precision
        if precision not in ["fp16", "fp32"]:
            raise ValueError(f"Invalid precision: {precision}")
        self.apply_patches = apply_patches
        self.dynamic_axes = dynamic_axes
        self.input_names = input_names
        self.output_names = output_names

    def _load_model(self, model_or_path):
        """
        Load a model from a path or a PyTorch model.
        Args:
            model_or_path: The model to load. Can be a path to a .pt/.ts/.jit file or a PyTorch model.
        Returns:
            A PyTorch model.
        """
        model = model_or_path
        if isinstance(model_or_path, (str, Path)) and (model_or_path.endswith(".ts") or model_or_path.endswith(".jit")):
            model = torch.jit.load(str(model_or_path), map_location="cpu").eval() #nosec B614
        elif isinstance(model_or_path, (str, Path)) and (model_or_path.endswith(".pt") or model_or_path.endswith(".pth")):
            model = torch.load(str(model_or_path), map_location="cpu").eval() #nosec B614
        elif isinstance(model_or_path, torch.nn.Module) or isinstance(model_or_path, torch.jit.ScriptModule):
            model = model_or_path.to("cpu").eval()
        else:
            raise ValueError(f"Invalid model: {type(model_or_path)}")
        return model

    def export(self, model_or_path, model_name: str, example_inputs: tuple, output_dir: str):
        """
        Export a model to ONNX.
        Args:
            model_or_path: The model to export. Can be a path to a .pt/.ts file or a PyTorch model.
            model_name: The name of the model.
            example_inputs: A tuple of example inputs to the model.
            output_dir: The directory to export the model to.
        Returns:
            An ExportResult object containing the path to the exported model and metadata.
        """
        out_path = Path(output_dir) / model_name / f"{model_name}.onnx"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        model = self._load_model(model_or_path)

        # Patch for legacy exporter (only for scripted models)
        if self.apply_patches:
            apply_legacy_symbolic_patches()

        if self.precision == "fp16":
            model = model.half()
            example_inputs = tuple(x.half() if isinstance(x, torch.Tensor) and x.dtype.is_floating_point else x
                                   for x in example_inputs)
        try:
            torch.onnx.export(
            model,
            example_inputs,
            str(out_path),
            opset_version=self.opset,
            input_names=self.input_names,
            output_names=self.output_names,
            dynamic_axes=self.dynamic_axes,
            do_constant_folding=self.do_constant_folding,
            dynamo=bool(self.dynamo)
        )
        except Exception as e:
            logger.error(f"Error exporting model to ONNX: {e}")
            raise e
