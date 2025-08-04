from pathlib import Path

import torch

from turbomark.export.torchscript import TorchScriptExporter
from turbomark.models import DummyEmbedder
from turbomark.utils import logger


def test_torchscript_export():
    logger.info("=== Testing TorchScript Export ===")

    # Create dummy model
    logger.info("1. Creating dummy model...")
    model = DummyEmbedder()
    precision = "fp32"
    if precision == "fp16":
        model.half()
    model.eval()

    # Create example inputs
    batch_size = 2
    imgs = torch.randn(batch_size, 1, 256, 256, dtype=torch.float32 if precision == "fp32" else torch.float16)
    msgs = torch.randn(batch_size, 256, dtype=torch.float32 if precision == "fp32" else torch.float16)

    example_inputs = (imgs, msgs)

    logger.info(f"Input shapes - Imgs: {imgs.shape}, Msgs: {msgs.shape}")
    # Run original model
    logger.info("2. Running original PyTorch model...")
    with torch.no_grad():
        original_output = model(*example_inputs)

    logger.info(f"Original output shape: {original_output.shape}")
    logger.info(f"Original output range: [{original_output.min():.6f}, {original_output.max():.6f}]")

        # Export to TorchScript using custom exporter
    logger.info("3. Exporting to TorchScript...")

    exporter = TorchScriptExporter(
            precision=precision,
            strict_trace=True,
            scripting_first=True,
            freeze=False,
            optimize_for_inference=False
    )

    model_name = "dummy_watermark"
    try:
        exporter.export(model, model_name, example_inputs, "models/torchscript")
        logger.info("Export completed successfully")
    except Exception as e:
        logger.error(f"Export failed: {e}")
        return False

    # Load exported model
    exported_path = Path("models/torchscript") / model_name / f"{model_name}.ts"
    logger.info(f"Loading exported model from: {exported_path}")

    if not exported_path.exists():
        logger.error(f"Exported model not found at: {exported_path}")
        return False

    try:
        exported_model = torch.jit.load(str(exported_path), map_location="cpu") #nosec B614
        exported_model.eval()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load exported model: {e}")
        return False

    # Run exported model
    logger.info("4. Running exported TorchScript model...")
    with torch.no_grad():
        exported_output = exported_model(*example_inputs)

    logger.info(f"Exported output shape: {exported_output.shape}")
    logger.info(f"Exported output range: [{exported_output.min():.6f}, {exported_output.max():.6f}]")

    # Compare outputs
    logger.info("5. Comparing outputs...")
    abs_diff = torch.abs(original_output - exported_output)
    rel_diff = abs_diff / (torch.abs(original_output) + 1e-8)

    max_abs_diff = torch.max(abs_diff).item()
    max_rel_diff = torch.max(rel_diff).item()
    mean_abs_diff = torch.mean(abs_diff).item()
    mean_rel_diff = torch.mean(rel_diff).item()

    # Print comparison results
    logger.info("=== Comparison Results ===")
    logger.info(f"Max absolute difference: {max_abs_diff:.8f}")
    logger.info(f"Mean absolute difference: {mean_abs_diff:.8f}")
    logger.info(f"Max relative difference: {max_rel_diff:.8f}")
    logger.info(f"Mean relative difference: {mean_rel_diff:.8f}")

    # Check if identical (should be for TorchScript)
    tolerance = 1e-6
    is_identical = max_abs_diff < tolerance

    if is_identical:
        logger.info("OUTPUTS ARE IDENTICAL - Export successful!")
        return True
    else:
        logger.warning(f"OUTPUTS DIFFER - Max diff: {max_abs_diff:.2e}")

        # Additional stats
        logger.info("=== Additional Statistics ===")
        logger.info(f"Elements with exact match: {(abs_diff == 0).float().mean().item():.2%}")
        logger.info(f"Elements within 1e-6: {(abs_diff < 1e-6).float().mean().item():.2%}")
        logger.info(f"Elements within 1e-5: {(abs_diff < 1e-5).float().mean().item():.2%}")

        return False


if __name__ == "__main__":
    logger.info("Starting TorchScript export tests...")

    success = test_torchscript_export()

    logger.info("=== Final Results ===")
    logger.info(f"Basic export test: {'PASSED' if success else 'FAILED'}")

    logger.info("=== Test Complete ===")
