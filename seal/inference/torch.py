from typing import Dict, Mapping

import numpy as np
import torch

from .base import InferenceEngine, ModelSignature

_DT2TORCH = {
    "float32": torch.float32, "float16": torch.float16,
    "int64": torch.int64, "int32": torch.int32
}

class PyTorchEngine(InferenceEngine):
    def __init__(self, model_path: str, signature: ModelSignature,
                 device: str = "cuda", precision: str = "float32"):
        super().__init__(model_path, signature)
        self.device = torch.device(device)
        self.precision = precision

        # Load PyTorch model (not TorchScript)
        self.model = torch.load(model_path, map_location=self.device) #nosec B614

        # Handle both full model and state dict
        if isinstance(self.model, dict):
            raise ValueError("Loaded state dict but expected full model. Use model architecture + state dict loading instead.")

        self.model.eval()

        # Set precision
        if precision == "float16":
            self.model.half()
        elif precision == "float32":
            self.model.float()

    def _to_tensor(self, arr: np.ndarray) -> torch.Tensor:
        """
        Convert a numpy array to a tensor.
        Args:
            arr: The numpy array to convert.
        Returns:
            A tensor.
        """
        t = torch.from_numpy(arr)
        t = t.to(self.device)
        return t.to(_DT2TORCH.get(self.precision, torch.float32)) if t.dtype.is_floating_point else t

    @torch.inference_mode()
    def run(self, inputs: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Run the model with the given inputs.
        Args:
            inputs: A dictionary of input names and numpy arrays or tensors.
            The names must match the input names of the model.
        Returns:
            A dictionary of output names and numpy arrays.
        """
        # Convert inputs to tensors in the order specified by signature
        ordered = [self._to_tensor(inputs[s.name]) for s in self.signature.inputs if isinstance(inputs[s.name], np.ndarray)]

        # Run model
        outs = self.model(*ordered)

        # Handle single output case
        if isinstance(outs, torch.Tensor):
            outs = (outs,)

        # Convert outputs back to numpy and map to signature names
        result = {spec.name: out.detach().cpu().numpy() for spec, out in zip(self.signature.outputs, outs)}
        return result

    def close(self):
        """Clean up resources."""
        # Move model to CPU to free GPU memory
        if hasattr(self, 'model'):
            self.model.cpu()
            del self.model
