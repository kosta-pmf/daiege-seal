from pathlib import Path

import torch

from turbomark.data.datasets import create_data_loader
from turbomark.export.onnx import ONNXExporter
from turbomark.logger import logger
from turbomark.utils import load_config

model_path = "models/y_256b_img.jit"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.jit.load(model_path).to(device).train(False) # nosec B614

# Use detector submodule, not the whole model
detector = model.detector
detector.eval().float().to(device)
logger.info("Detector model loaded and prepared")

batch_size = 4

loader = create_data_loader(Path(__file__).parents[2] / "assets", batch_size=batch_size,num_workers=0)
#video = next(iter(loader))[0]#torch.randn(batch_size, 3, 256, 256, dtype=torch.float32).to(device)
for video in loader:
    print(video.shape)
    break

example_inputs = video.reshape(-1, *video.shape[2:]).permute(0, 3, 1, 2)

print(example_inputs.shape)
input("Press Enter to continue...")

cfg_path = Path(__file__).parents[2] / "configs" / "export" / "onnx_detector.yaml"
cfg = load_config(cfg_path)

logger.info("Starting ONNX export...")
exporter = ONNXExporter(**cfg)
exporter.export(detector, "detector", example_inputs, "models/onnx")
logger.info("Export successful")
