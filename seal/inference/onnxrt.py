from typing import Dict, Mapping

import numpy as np
import onnxruntime as ort

from .base import InferenceEngine, ModelSignature


class OnnxRuntimeEngine(InferenceEngine):
    def __init__(self, model_path: str, signature: ModelSignature,
                 optimization_level: str | None = None):
        super().__init__(model_path, signature)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = self._resolve_optimization_level(optimization_level)

        #TODO: enable user to specify providers and provider options
        self.sess = ort.InferenceSession(model_path,
                                         sess_options=sess_opts,
                                         providers=ort.get_available_providers())

        self.input_names = [s.name for s in signature.inputs]
        self.output_names = [s.name for s in signature.outputs]

    def _resolve_optimization_level(self, optimization_level: str):
        """
        Resolve the optimization level for the ONNX Runtime session.
        Args:
            optimization_level: The optimization level to resolve.
            None: Disable all optimizations.
            "disable": Disable all optimizations.
            "basic": Enable basic optimizations.
            "extended": Enable extended optimizations.
            "all": Enable all optimizations.
        Returns:
            The optimization level for the ONNX Runtime session.
        """
        # BASIC – safe rewrites like constant‑folding, dead‑code elimination, removing no‑ops, simple cast/transpose/reshape cleanup.
        # EXTENDED – more aggressive fusions and pattern rewrites (e.g., Conv+BN(+Relu), GELU/LayerNorm fusions, transpose sinking/hoisting, memory planning tweaks).
        # ALL – everything above plus layout optimizations (e.g., converting tensor layout to formats that are faster for a given EP/CPU, such as NCHWc on CPU).
        # ALL = BASIC + EXTENDED + layout.
        if optimization_level is None:
            return ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        elif optimization_level == "disable":
            return ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        elif optimization_level == "basic":
            return ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        elif optimization_level == "extended":
            return ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        elif optimization_level == "all":
            return ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        else:
            raise ValueError(f"Invalid optimization level: {optimization_level}")

    def run(self, inputs: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Run the model with the given inputs.
        Args:
            inputs: A dictionary of input names and numpy arrays.
            The names must match the input names of the model.
        Returns:
            A dictionary of output names and numpy arrays.
        """
        ort_inputs = {name: np.ascontiguousarray(inputs[name]) for name in self.input_names}
        outs = self.sess.run(self.output_names, ort_inputs)
        return {name: arr for name, arr in zip(self.output_names, outs)}

    def close(self):
        """Clean up resources."""
        # Clean up ONNX Runtime session
        if hasattr(self, 'sess') and self.sess is not None:
            del self.sess
