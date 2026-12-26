#!/usr/bin/env python3
"""Load RealESRGAN_x2plus checkpoint and optionally export LiteRT.

Smoke test:
  python tools/export_realesrgan_litert.py --checkpoint RealESRGAN_x2plus.pth --smoke-test

Convert on Linux with Python 3.11 and litert-torch installed:
  python tools/export_realesrgan_litert.py --checkpoint RealESRGAN_x2plus.pth --output app/src/main/assets/realesrgan_x2plus.tflite --convert

The converter is beta; do not ship the output until numerical and Android-device
validation pass. This script intentionally does not export ONNX.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


class ResidualDenseBlock5C(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x + 0.2 * x5


class RRDB(nn.Module):
    def __init__(self, nf: int = 64, gc: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock5C(nf, gc)
        self.rdb2 = ResidualDenseBlock5C(nf, gc)
        self.rdb3 = ResidualDenseBlock5C(nf, gc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return x + 0.2 * out


class RealESRGANx2Plus(nn.Module):
    """RRDBNet x2plus architecture matching the supplied checkpoint keys."""
    def __init__(self):
        super().__init__()
        nf, gc, nb = 64, 32, 23
        self.conv_first = nn.Conv2d(12, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RGB NCHW in [0, 1]; pixel-unshuffle x2 followed by two x2 upsampling stages.
        feat = self.conv_first(F.pixel_unshuffle(x, 2))
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class NHWCWrapper(nn.Module):
    """Expose NHWC tensors at the LiteRT boundary; network remains NCHW."""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.model(x.permute(0, 3, 1, 2).contiguous())
        return y.permute(0, 2, 3, 1).contiguous()


def load_model(checkpoint: Path) -> RealESRGANx2Plus:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "params_ema" not in state:
        raise ValueError("Expected a checkpoint containing the 'params_ema' state dictionary")
    model = RealESRGANx2Plus()
    missing, unexpected = model.load_state_dict(state["params_ema"], strict=False)
    if missing or unexpected:
        raise ValueError(f"Checkpoint mismatch. Missing={missing}; unexpected={unexpected}")
    return model.eval()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("realesrgan_x2plus.tflite"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--convert", action="store_true")
    parser.add_argument("--tile-size", type=int, default=64,
                        help="Even test tile size; conversion specializes to this input shape")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.tile_size < 16 or args.tile_size % 2:
        parser.error("--tile-size must be an even integer >= 16")

    torch.set_grad_enabled(False)
    model = load_model(args.checkpoint)
    wrapper = NHWCWrapper(model).eval()
    sample = torch.rand(1, args.tile_size, args.tile_size, 3, dtype=torch.float32)
    output = wrapper(sample)
    expected = (1, args.tile_size * 2, args.tile_size * 2, 3)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected output shape {tuple(output.shape)}; expected {expected}")
    if not torch.isfinite(output).all():
        raise RuntimeError("Model produced non-finite values")
    print(f"Checkpoint loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Smoke test passed: {tuple(sample.shape)} -> {tuple(output.shape)}")
    print(f"Raw output range: [{output.min().item():.5f}, {output.max().item():.5f}] (not clamped)")

    if args.convert:
        try:
            import litert_torch
        except ImportError:
            print("Missing dependency. Install litert-torch in Python 3.11 Linux.", file=sys.stderr)
            return 2
        edge_model = litert_torch.convert(wrapper, (sample,))
        edge_output = edge_model(sample)
        torch_output = wrapper(sample)
        # LiteRT-Torch returns a NumPy array for the exported LiteRT model.
        # Convert it to a tensor before computing parity metrics.
        edge_tensor = torch.from_numpy(edge_output).to(dtype=torch_output.dtype)
        max_error = (torch_output - edge_tensor).abs().max().item()
        mean_error = (torch_output - edge_tensor).abs().mean().item()
        print(f"PyTorch/LiteRT comparison: max_abs={max_error:.8g}, mean_abs={mean_error:.8g}")
        if not torch.allclose(torch_output, edge_tensor, atol=1e-4, rtol=1e-4):
            raise RuntimeError("LiteRT output did not meet the initial numerical tolerance")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        edge_model.export(str(args.output))
        print(f"Exported: {args.output} ({args.output.stat().st_size:,} bytes)")
    elif not args.smoke_test:
        parser.error("Choose --smoke-test or --convert")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
