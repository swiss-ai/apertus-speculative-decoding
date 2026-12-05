"""Certify sealed pilot rows and the separate, same-launch native context check."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from regenerate import MAX_CONTEXT, MODEL_REVISION, SAMPLING, digest, verify_ready

ATTESTATION = "PILOT_COMPLETE.json"
REFERENCE_RUNTIME_SHA256 = "03d5f3e8165a06466dc90e0e7dfd2b97106160bad7720003f3cd4f1dee637ce8"
SOURCE_SHA256 = "2774ba94f32a7a1c468d3ac34170e1bb2047c8b7ee45ef1139edecb286a0b6b9"
RELEASE_HASHES = {
    "apertus.py": "3336b94e92fcd4af14f5bb2caf03ecb1a65557ae92fa71a0d33dc0aa311fb18e",
    "apertus_mm.py": "44eaababde3b72cb0fe3d6e0a4fc73ac48a26027d9899c20ddc6912d07326962",
    "config.json": "fdc3e1d6c2bd2829d31910c002be742c4baada8f86a90c758b8d844b69b9aa96",
    "generation_config.json": "9131f56adebe0d591ba8ddc2d18d18edaf762a1ebce6750b24319c86b1d7d6d5",
    "special_tokens_map.json": "358c249e2fb29060c6b73157d428853b0c48710deffc8ee670ab1013880946c9",
    "tokenizer.json": "1f2f6198ea5789e5a90ec7c5ec5cf0d5242cf5b8de007105537c91d777581582",
    "tokenizer_config.json": "43cdc9d1f25c45ae88cd4ee6509ec63a8088a19af1dc7300d13b874a626de871",
    "model.safetensors.index.json": (
        "0a37fd2455d4f0a77aebd96039074612247a391eab82c1253abbfc995e1054e3"
    ),
}
NATIVE_CHECKS = dict.fromkeys(("native", "same_tokens", "correct", "reasoning", "finish"), True)


def read_manifest(manifest):
    hashes = {}
    for line in manifest.read_text().splitlines():
        sha256, path = line.split(maxsplit=1)
        hashes[Path(path).name] = sha256
    return hashes


def certify(part, out, current_job, reference_runtime):
    ready = verify_ready(out, part)
    job = str(ready["job"])
    if not job.isdecimal() or (current_job is not None and job != current_job):
        raise ValueError("Sealed rows must come from the named pilot job.")
    launch = out / f"launch-{job}"
    context_path = launch / "native-context.json"
    if not context_path.is_file():
        raise ValueError(f"Pilot {job} is incomplete: the native context check is missing.")
    context = json.loads(context_path.read_text())
    if (
        context["context_length"] != MAX_CONTEXT
        or context["rendered_prompt_tokens"] != MAX_CONTEXT - 1
        or context["completion_tokens"] != 1
        or context["dynamic_max_tokens"] != 1
        or context["finish_reason"] not in {"stop", "length"}
        or context["seconds"] <= 0
    ):
        raise ValueError(f"Pilot {job} did not exercise the last native context slot.")

    record = dict(line.split("=", 1) for line in (launch / "run.txt").read_text().splitlines())
    manifest = launch / "runtime-sha256.txt"
    hashes = read_manifest(manifest)
    if digest(reference_runtime) != REFERENCE_RUNTIME_SHA256:
        raise ValueError("Expected the admitted runtime manifest for Clariden job 4107741.")
    reference_hashes = read_manifest(reference_runtime)
    for name, expected in (reference_hashes | RELEASE_HASHES).items():
        if not name.endswith(".sqsh") and hashes.get(name) != expected:
            raise ValueError(f"Pilot {job} has an unexpected release or runtime digest for {name}.")
    images = [value for name, value in hashes.items() if name.endswith(".sqsh")]
    if (
        record["job"] != job
        or record["mode"] != "pilot"
        or part.name != f"part-{record['part']}.jsonl"
        or record["part"] != "000"
        or images != [ready["image_sha256"]]
        or record["image_sha256"] != ready["image_sha256"]
        or hashes["apertus_mm.py"] != record["native_model_sha256"]
        or hashes["apertus_mm.py"] != ready["native_model_sha256"]
        or hashes["config.json"] != ready["model_config_sha256"]
        or hashes["tokenizer.json"] != ready["tokenizer_sha256"]
        or hashes["chat_template.jinja"] != ready["template_sha256"]
    ):
        raise ValueError(f"Pilot {job} runtime and generation identities differ.")

    identity_keys = (
        "model_revision", "sampling", "mode", "source_sha256", "limit", "template_sha256",
        "client_sha256", "context_length", "image_sha256", "native_model_sha256",
        "tokenizer_sha256", "model_config_sha256",
    )
    identity = {key: ready[key] for key in identity_keys}
    contract = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (
        contract != ready["contract"]
        or ready["model_revision"] != MODEL_REVISION
        or ready["sampling"] != SAMPLING
        or ready["context_length"] != MAX_CONTEXT
        or ready["mode"] != "on"
        or ready["source_sha256"] != SOURCE_SHA256
        or ready["client_sha256"] != digest(
            Path(__file__).resolve().parents[1] / "train/thinking-on/regenerate.py"
        )
        or ready["limit"] != 192
        or ready["conversations"] != 192
        or {ready[k] for k in ("rows", "expected_turns", "accounted_turns")} != {260}
    ):
        raise ValueError(f"Pilot {job} has an unexpected corpus coverage or generation contract.")

    [probe] = out.glob(f"native-probe-{job}-*.json")
    modes = json.loads(probe.read_text())
    if (
        len(modes) != 2
        or {mode["mode"] for mode in modes} != {False, True}
        or modes[0]["prompt_ids"] == modes[1]["prompt_ids"]
        or any(mode["checks"] != NATIVE_CHECKS for mode in modes)
    ):
        raise ValueError(f"Pilot {job} failed the native thinking-mode comparison.")
    paths = (
        probe, manifest, context_path, launch / "runtime.json", launch / "environment.toml",
        launch / "run.txt", launch / "serve-command.txt", launch / "client-command.txt",
        launch / "preflight-start.epoch", launch / "serve-start.epoch",
        launch / "serve-ready.epoch", launch / "client-end.epoch",
    )
    return {
        "schema": "beverin-native-teacher-pilot-v1",
        "job": job,
        "revision": record["git"],
        "certifier_sha256": digest(Path(__file__)),
        "source_sha256": ready["source_sha256"],
        "ready_sha256": digest(out / "READY.json"),
        "contract": contract,
        "native_context_sha256": digest(context_path),
        "runtime_sha256": digest(manifest),
        "files": {str(path.relative_to(out)): digest(path) for path in paths},
    }


def run(part, out, job, reference_runtime, verify_only):
    marker = out / ATTESTATION
    if verify_only and not marker.is_file():
        raise ValueError(f"Pilot {out} is incomplete: {ATTESTATION} is missing.")
    receipt = certify(part, out, job, reference_runtime)
    if marker.is_file():
        if json.loads(marker.read_text()) != receipt:
            raise ValueError(f"Pilot evidence differs from {marker}.")
        return
    with NamedTemporaryFile(mode="w", dir=out, prefix="pilot-complete-", delete=False) as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.chmod(0o660)
    temporary.replace(marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--reference-runtime", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.part, args.out, args.job, args.reference_runtime, args.verify_only)
