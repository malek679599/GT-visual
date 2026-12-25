# RealESRGAN x2plus to LiteRT: Conversion and Validation Plan

## Source checkpoint
The project owner supplied `RealESRGAN_x2plus.pth`. The checkpoint is a PyTorch state dictionary, not a mobile-ready LiteRT model. Do not package the checkpoint in the Android app or rename it to `.tflite`.

## Required conversion work
1. Preserve a copy of the original checkpoint and record its SHA-256.
2. Load the official Real-ESRGAN x2plus architecture and weights in a controlled conversion environment.
3. Export an inference-only graph with fixed, documented input/output contracts.
4. Confirm the model's pixel-unshuffle behavior, input channel count, tensor layout, dtype, normalization, output range, and scale factor from the exported graph—not assumptions.
5. Convert using the current LiteRT PyTorch conversion workflow where operator coverage permits.
6. If direct conversion fails, isolate unsupported operators and evaluate a supported export route. Do not silently replace operations or alter weights.
7. Run numerical comparisons on a fixed validation corpus between PyTorch and LiteRT outputs.
8. Record maximum absolute error, mean absolute error, PSNR/SSIM where appropriate, model size, peak memory, and inference latency.
9. Test CPU first, then GPU acceleration only if the target device delegate supports all required operators and remains stable.
10. Package only a model that passes numerical and on-device tests.

## Android integration contract
- Load the model from app-private assets/files.
- Use bounded input dimensions and tiling to avoid memory spikes.
- Keep inference off the UI thread.
- Handle cancellation and out-of-memory errors.
- Recycle temporary bitmaps and close LiteRT resources.
- Expose actual measured inference time and selected backend in diagnostics.
- Never label preview-only output as AI-upscaled output.

## Initial acceptance tests
- A known test image produces a 2x output in each dimension.
- Output is finite, RGB, and has expected value range.
- PyTorch and LiteRT outputs meet a documented tolerance.
- Repeated runs do not leak native memory.
- App remains responsive during inference.
- CPU fallback works when GPU delegate initialization fails.

## Important distinction
A validated image upscaler is not automatically a live game upscaler. Real-time game enhancement requires a separate supported frame acquisition and presentation path. See [Graphics Access Architecture](GRAPHICS_ACCESS_ARCHITECTURE.md).
