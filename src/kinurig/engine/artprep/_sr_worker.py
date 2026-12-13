"""Local, offline 4x colour and opacity inference for small portrait plates.

Can run under a separate Python installation. Expects the official
Real-ESRGAN animevideov3 weights. Only the exact pinned state is accepted.
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

SHA256 = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"


def enhance(folder, checkpoint):
    import torch
    import torch.nn.functional as ops

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected animevideov3 checkpoint")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["params"]
    torch.set_num_threads(3)
    with torch.inference_mode():
        for source in sorted(folder.glob("tile-*.npy")):
            samples = torch.from_numpy(np.load(source, allow_pickle=False))
            rgb = samples.permute(0, 3, 1, 2).float() / 255.0
            x = rgb
            for i in range(0, 35, 2):
                x = ops.conv2d(x, weights[f"body.{i}.weight"], weights[f"body.{i}.bias"], padding=1)
                if i < 34:
                    x = ops.prelu(x, weights[f"body.{i + 1}.weight"])
            result = ops.pixel_shuffle(x, 4) + ops.interpolate(rgb, scale_factor=4, mode="nearest")
            out = result.permute(0, 2, 3, 1).clamp(0, 1).mul(255).round().byte()
            np.save(source.with_suffix(".out"), out.numpy())


if __name__ == "__main__":
    enhance(Path(sys.argv[1]), Path(sys.argv[2]))
