# RealESRGAN x2plus to LiteRT: Conversion and Validation

## Source checkpoint
The supplied `RealESRGAN_x2plus.pth` contains a `params_ema` state dictionary. It is a PyTorch checkpoint, not a mobile-ready LiteRT model. Never rename the checkpoint to `.tflite` or package the raw checkpoint in the Android app.

## Implemented architecture harness
`tools/export_realesrgan_litert.py` reconstructs the RRDBNet x2plus graph and loads the checkpoint. The current checkpoint passed a strict key/shape load and a PyTorch smoke test:
- 16,703,171 parameters
- NHWC boundary input: 1 x 16 x 16 x 3
- NHWC output: 1 x 32 x 32 x 3
- finite output values

This verifies architecture/checkpoint compatibility and the expected 2x output shape. It does not yet verify LiteRT conversion or Android performance.

Run the smoke test:
```bash
python tools/export_realesrgan_litert.py --checkpoint RealESRGAN_x2plus.pth --smoke-test
```

## LiteRT conversion
Use a Linux Python 3.11 environment. LiteRT Torch is currently a beta PyTorch-to-LiteRT converter; operator coverage and numerical parity must be tested rather than assumed.

```bash
python -m pip install litert-torch
python tools/export_realesrgan_litert.py \
  --checkpoint RealESRGAN_x2plus.pth \
  --output app/src/main/assets/realesrgan_x2plus.tflite \
  --convert
```

The export script converts directly from PyTorch (no ONNX intermediate), checks the LiteRT result against PyTorch on a smoke-test tensor, and exports only if the initial numerical tolerance passes.

## Required validation before packaging
1. Preserve the original checkpoint and record its SHA-256.
2. Test several real images at multiple dimensions, including non-square inputs and edge/tile boundaries.
3. Confirm pixel-unshuffle behavior, tensor layout, dtype, normalization, output range, and 2x scale from the graph.
4. Record max/mean absolute error, PSNR/SSIM, model size, peak memory, and inference latency.
5. Test CPU first; test GPU only if the Mali/Android delegate supports all operators and is stable.
6. Test bounded tiling, cancellation, OOM recovery, and repeated runs on the actual phone.
7. Package only a model that passes numerical and on-device tests.

## Android integration contract
- Load the model from app-private assets/files.
- Use bounded input dimensions and tiling to avoid memory spikes.
- Keep inference off the UI thread.
- Handle cancellation and out-of-memory errors.
- Recycle temporary bitmaps and close LiteRT resources.
- Expose measured inference time and selected backend in diagnostics.
- Never label preview-only output as AI-upscaled output.

## Important distinction
A validated image upscaler is not automatically a live game upscaler. Real-time game enhancement requires a separate supported frame acquisition and presentation path. See [Graphics Access Architecture](GRAPHICS_ACCESS_ARCHITECTURE.md).
