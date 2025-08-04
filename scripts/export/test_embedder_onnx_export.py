from pathlib import Path

import torch

from turbomark.export.onnx import ONNXExporter
from turbomark.logger import logger
from turbomark.utils import load_config

if __name__ == "__main__":
    model_path = "models/y_256b_img.jit"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.jit.load(model_path).to(device).train(False) # nosec B614

# Use embedder submodule, not the whole model
embedder = model.embedder
embedder.eval().float().to(device)
logger.info("Embedder model loaded and prepared")

batch_size = 4
imgs = torch.rand(batch_size, 1, 256, 256, dtype=torch.float32).to(device)
msgs = torch.randint(0, 2, (batch_size, 256), dtype=torch.int32).to(device)

example_inputs = (imgs, msgs)

cfg_path = Path(__file__).parents[2] / "configs" / "export" / "onnx_embedder.yaml"
cfg = load_config(cfg_path)

logger.info("Starting ONNX export...")
exporter = ONNXExporter(**cfg)
exporter.export(embedder, "embedder", example_inputs, "models/onnx")
logger.info("Export successful")
