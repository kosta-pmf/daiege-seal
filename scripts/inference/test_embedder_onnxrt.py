import sys
from pathlib import Path

import numpy as np
import torch

from turbomark.inference.base import ModelSignature, TensorSpec
from turbomark.inference.onnxrt import OnnxRuntimeEngine
from turbomark.inference.torchscript import TorchScriptEngine  # noqa: F401
from turbomark.logger import logger

logger.info("=== Testing Inference Engines: TorchScript vs ONNX ===")

# Define model signature for embedder
signature = ModelSignature(
    inputs=[
        TensorSpec("imgs", "float32", (None, 1, 256, 256)),  # batch, channels, height, width
        TensorSpec("msgs", "float32", (None, 256)),          # batch, message_dim
    ],
    outputs=[
        TensorSpec("out", "float32", (None, 1, 256, 256)),  # batch, channels, height, width
    ]
)

# Model paths
torchscript_path = "models/y_256b_img.jit"
onnx_path = "models/onnx/embedder/embedder.onnx"

# Check if models exist
if not Path(torchscript_path).exists():
    logger.error(f"TorchScript model not found at: {torchscript_path}")
    sys.exit(1)

if not Path(onnx_path).exists():
    logger.error(f"ONNX model not found at: {onnx_path}")
    sys.exit(1)

# Create test inputs
batch_size = 4
imgs = np.random.uniform(0, 1, (batch_size, 1, 256, 256)).astype(np.float32)
msgs = np.random.randint(0, 2, (batch_size, 256)).astype(np.int32)

inputs = {"imgs": imgs, "msgs": msgs}

# Load TorchScript model
logger.info("1. Loading TorchScript model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

try:
    # Load the full model and extract embedder
    model = torch.jit.load(torchscript_path).to(device).eval() #nosec B614
    embedder = model.embedder.eval().float().to(device)
    logger.info("TorchScript model loaded and embedder extracted successfully")
except Exception as e:
    logger.error(f"Failed to load TorchScript model: {e}")
    sys.exit(1)

# Run TorchScript inference
logger.info("2. Running TorchScript inference...")
try:
    # Convert inputs to tensors
    imgs_tensor = torch.from_numpy(imgs).to(device)
    msgs_tensor = torch.from_numpy(msgs).to(device)

    with torch.no_grad():
        ts_result = embedder(imgs_tensor, msgs_tensor)

    # Convert back to numpy
    ts_result = ts_result.detach().cpu().numpy()

    logger.info(f"TorchScript output shape: {ts_result.shape}")
    logger.info(f"TorchScript output dtype: {ts_result.dtype}")
    logger.info(f"TorchScript output range: [{ts_result.min():.6f}, {ts_result.max():.6f}]")
except Exception as e:
    logger.error(f"TorchScript inference failed: {e}")
    sys.exit(1)

# Initialize ONNX engine
logger.info("3. Initializing ONNX engine...")
try:
    onnx_engine = OnnxRuntimeEngine(onnx_path, signature)
    logger.info("ONNX engine initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize ONNX engine: {e}")
    sys.exit(1)

# Run ONNX inference
logger.info("4. Running ONNX inference...")
try:
    onnx_result = onnx_engine.run(inputs)["out"]
    logger.info(f"ONNX output shape: {onnx_result.shape}")
    logger.info(f"ONNX output dtype: {onnx_result.dtype}")
    logger.info(f"ONNX output range: [{onnx_result.min():.6f}, {onnx_result.max():.6f}]")
except Exception as e:
    logger.error(f"ONNX inference failed: {e}")
    sys.exit(1)

# Calculate differences
logger.info("5. Comparing outputs...")
abs_diff = np.abs(ts_result - onnx_result)
rel_diff = abs_diff / (np.abs(ts_result) + 1e-8)

max_abs_diff = np.max(abs_diff)
max_rel_diff = np.max(rel_diff)
mean_abs_diff = np.mean(abs_diff)
mean_rel_diff = np.mean(rel_diff)

# Print comparison results
logger.info("=== Comparison Results ===")
logger.info(f"Max absolute difference: {max_abs_diff:.8f}")
logger.info(f"Mean absolute difference: {mean_abs_diff:.8f}")
logger.info(f"Max relative difference: {max_rel_diff:.8f}")
logger.info(f"Mean relative difference: {mean_rel_diff:.8f}")

# Determine if outputs are similar enough
tolerance_abs = 1e-5
tolerance_rel = 1e-4

is_similar = (max_abs_diff < tolerance_abs) or (max_rel_diff < tolerance_rel)

if is_similar:
    logger.info("OUTPUTS ARE SIMILAR - Export appears successful!")
else:
    logger.warning("OUTPUTS DIFFER SIGNIFICANTLY - Check export settings")
    if max_abs_diff > 1e-3:
        logger.warning("   Large absolute differences detected")
    if max_rel_diff > 1e-2:
        logger.warning("   Large relative differences detected")

# Additional statistics
logger.info("=== Additional Statistics ===")
logger.info(f"Elements within 1e-5 absolute: {(abs_diff < 1e-5).mean():.2%}")
logger.info(f"Elements within 1e-4 relative: {(rel_diff < 1e-4).mean():.2%}")
logger.info(f"Elements within 1e-3 relative: {(rel_diff < 1e-3).mean():.2%}")


del onnx_engine
del model, embedder  # Clean up TorchScript model

logger.info("=== Test Complete ===")
