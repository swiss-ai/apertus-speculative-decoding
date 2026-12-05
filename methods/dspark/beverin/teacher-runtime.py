"""Prove the native MI300A deployment uses the released teacher bytes."""

import hashlib
import inspect
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

REVISION = "aeba489e0809b4d72f8fc69701af66cd545f7ec3"
TEMPLATE_SHA256 = "d23af2850029e9df88bb017e06e0c14a0462604588f1dbe4f519cdfac3e260e0"
TOKENIZER_SHA256 = "1f2f6198ea5789e5a90ec7c5ec5cf0d5242cf5b8de007105537c91d777581582"
MODEL_CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def digest(path, kind="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, kind).hexdigest()


def check(item):
    path, expected = item
    actual = digest(path)
    if expected and actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}")
    return path, actual


def main(model, image, reference, out):
    import torch
    from vllm.model_executor.models import apertus, apertus_mm

    if not torch.version.hip or torch.cuda.device_count() != 4:
        raise ValueError("Expected one native four-GPU ROCm allocation.")
    if (model / ".revision").read_text().strip() != REVISION:
        raise ValueError("Unexpected teacher revision.")
    if metadata.version("vllm") != "0.26.0+apertus1p5.rocm":
        raise ValueError("Expected the native Apertus 1.5 ROCm build.")
    vllm_native = Path(inspect.getfile(apertus_mm))
    vllm_decoder = Path(inspect.getfile(apertus))
    index = json.loads((model / "model.safetensors.index.json").read_text())
    weights = set(index["weight_map"].values())
    ref = {}
    for line in reference.read_text().splitlines():
        sha256, path = line.split(maxsplit=1)
        ref[Path(path).name] = sha256
    for name in (*MODEL_CONFIG_FILES, *sorted(weights), "chat_template.jinja", "tokenizer.json"):
        path = model / name
        metadata_path = model / ".cache/huggingface/download" / f"{name}.metadata"
        commit, expected, *_ = metadata_path.read_text().splitlines()
        if commit != REVISION:
            raise ValueError(f"Unexpected Hugging Face revision for {path}")
        if len(expected) == 40:
            data = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if actual != expected:
                raise ValueError(f"Git blob hash mismatch for {path}")
        elif expected != (TOKENIZER_SHA256 if name == "tokenizer.json" else ref[name]):
            raise ValueError(f"Unexpected release digest for {path}")
    files = {
        image: None,
        vllm_native: None,
        vllm_decoder: None,
        model / "tokenizer.json": TOKENIZER_SHA256,
        model / "chat_template.jinja": TEMPLATE_SHA256,
        **{model / name: None for name in MODEL_CONFIG_FILES},
        **{model / name: ref[name] for name in weights},
    }
    with ThreadPoolExecutor(5) as pool:
        verified = dict(pool.map(check, files.items()))
    (out / "runtime-sha256.txt").write_text(
        "".join(f"{verified[path]}  {path}\n" for path in sorted(verified))
    )
    (out / "image-sha256.txt").write_text(verified[image] + "\n")
    (out / "native-model-sha256.txt").write_text(verified[vllm_native] + "\n")
    packages = {}
    for name in ("torch", "vllm", "transformers", "tokenizers", "aiohttp"):
        distribution = metadata.distribution(name)
        direct_url = distribution.read_text("direct_url.json")
        packages[name] = {
            "version": distribution.version,
            "source": json.loads(direct_url) if direct_url else None,
        }
    (out / "runtime.json").write_text(json.dumps({
        "packages": packages,
        "torch_git_revision": torch.version.git_version,
        "hip": torch.version.hip,
        "devices": [str(torch.cuda.get_device_properties(i)) for i in range(4)],
        "target_revision": REVISION,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
