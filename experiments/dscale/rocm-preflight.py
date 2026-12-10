"""Check each visible MI250X GCD and validate the real-weight smoke outputs."""

import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.nn import functional as F


def check_devices(expected_arch="gfx90a"):
    if torch.version.hip is None or torch.cuda.device_count() != 4:
        raise RuntimeError("expected native ROCm PyTorch with four allocated GPUs")
    if transformers.__version__ != "4.57.3":
        raise RuntimeError(f"unexpected Transformers version {transformers.__version__}")
    print(
        f"PyTorch {torch.__version__}, HIP {torch.version.hip}, "
        f"Transformers {transformers.__version__}"
    )
    for rank in range(4):
        device = torch.device(f"cuda:{rank}")
        props = torch.cuda.get_device_properties(device)
        if props.gcnArchName.split(":")[0] != expected_arch:
            raise RuntimeError(f"expected {expected_arch} for {device}: {props.gcnArchName}")
        with torch.cuda.device(device):
            tensor = torch.ones((1, 2, 16, 128), device=device, dtype=torch.bfloat16)
            projection = tensor @ tensor.transpose(-1, -2)
            attention = F.scaled_dot_product_attention(tensor, tensor, tensor, is_causal=True)
            if not (projection == 128).all().item() or not torch.allclose(attention, tensor):
                raise RuntimeError(f"BF16 projection or attention failed on {device}")
        print(f"{device} {props.name} {props.gcnArchName} {props.total_memory} bytes")


def check_smoke(root):
    for model in ("4b", "8b"):
        (trace,) = (root / model / "smoke").glob("trace-*.npz")
        with np.load(trace) as data:
            labels = data["labels"]
            features = data["features"]
            if (
                not len(labels)
                or features.shape != (len(labels), 1710)
                or not np.isfinite(features).all()
            ):
                raise RuntimeError(f"invalid smoke features for {model}")
            print(
                f"{model} smoke: {len(labels)} eligible steps, "
                f"{int(data['target_agree'])}/{int(data['target_compared'])} target tokens agree"
            )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        check_smoke(Path(sys.argv[1]))
    else:
        check_devices()
