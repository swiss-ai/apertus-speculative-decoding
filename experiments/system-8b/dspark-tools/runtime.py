"""Bind the pinned tool parsers over the historical DSpark image."""

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
SPEC = importlib.util.spec_from_file_location("paired", HERE.parent / "dspark-paired/run.py")
paired = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paired)
RUNTIME = paired.RUNTIME
TEMPLATE = "chat_template.jinja"
PARSERS = {
    "apertus_reasoning_parser.py": "reasoning",
    "apertus_tool_parser.py": "tool_parsers",
}


def prepare(root: Path):
    sources = root / "sources"
    archive = root.parent / "paired-dspark-8b-20261202"
    mounts = {}
    for key in ("patches", "overlays"):
        for name, digest in RUNTIME["runtime_" + key].items():
            dest = root / key / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(archive / key / name, dest)
            paired.verify_file(dest, digest)
            if key == "overlays":
                mounts["/" + name] = dest
    for name, digest in PINS["sha256"].items():
        paired.verify_file(sources / name, digest)
    for variant in ("current", "reference"):
        folder = root / variant
        folder.mkdir(exist_ok=True)
        for name, package in PARSERS.items():
            prefix = "old_" if variant == "reference" else ""
            code = (sources / (prefix + name)).read_text()
            if not prefix:
                # The image predates two module moves. Leave parser logic unchanged.
                code = code.replace(
                    "vllm.entrypoints.generate.base.protocol",
                    "vllm.entrypoints.openai.engine.protocol",
                )
                code = code.replace("vllm.renderers.chat_utils", "vllm.entrypoints.chat_utils")
            target = folder / name
            if not target.exists():
                target.write_text(code)
            if target.read_text() != code:
                raise ValueError(target)
            mounts[f"/workspace/vllm/vllm/{package}/{name}"] = target
        config = (
            (paired.HERE / "environment.toml")
            .read_text()
            .format(
                image=RUNTIME["image"],
                overlays="\n".join(f'  "{src}:{dest}",' for dest, src in mounts.items()),
            )
        )
        env = folder / "environment.toml"
        if not env.exists():
            env.write_text(config)
        if env.read_text() != config:
            raise ValueError(env)


def verify(root, out, variant):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("compute allocation required")
    prepare(root)
    hashes = {}
    for name, package in PARSERS.items():
        mounted = Path("/workspace/vllm/vllm") / package / name
        hashes[name] = paired.verify_file(mounted, paired.sha256(root / variant / name))
    paired.write_json(out / "parsers.json", {"variant": variant, "mounted": hashes, "pins": PINS})
    return paired.verify_runtime(root, out)


def serve(root, dest, gpu, arm, k):
    extra = ("--reasoning-parser", "apertus", "--chat-template", str(root / "sources" / TEMPLATE))
    return paired.server(dest, gpu, arm, k, extra=extra)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
