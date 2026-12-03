"""70B DSpark k-grid: one block of plain, k=3, k=5, k=7 deployments on one GH200 node.

Reproduces the design of the 8B k-headline run (experiments/task-speed/run-controlled.py
--ks 3,5,7; results/8b/k-headline/controlled-20261122T172956Z) for Apertus-v1.5-70B at
TP4: the same 28 task-speed slices x 32 prompts (corpus checked byte for byte against
the 8B run's), C=1/8/32/128 whole passes after a pre-warm pass, greedy, thinking off,
the same engine flags (max-model-len 32768, gpu-memory-utilization 0.8, 16,384 batched
tokens, 256 sequences, no prefix caching, bf16, the production chat template), the
same image and the four DSpark vLLM overlays of the production 8B pod. One block is
one Slurm job on one 4-GPU node: its arms run one after the other, each a fresh
engine on all four GPUs, in the 8B run's order (block b starts at arm b-1 of
plain, k3, k5, k7, so over four blocks every arm takes every position once).
The cell layout is the 8B one (block-N/<arm>/<slice>/<slice>/c<C>/), so
experiments/k-headline/report-k-headline.py reads it unchanged.

  run-block.py prepare --campaign DIR --inputs DIR [--suite S] [--ks 3,5,7] [--preflight F]
  run-block.py preflight --output FILE       (compute node: image, target, drafter hashes)
  run-block.py block --campaign DIR --block N (compute node, inside the container)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from apertus_bench import task_speed  # noqa: E402
from apertus_bench.node_sweep import _dspark_sha256, build_plan, run_arm  # noqa: E402

IMAGE = (
    "/capstor/store/cscs/swissai/infra01/container-images/ci/vllm_apertus_1.5_release-arm64.sqsh"
)
IMAGE_SHA256 = "f5fc017ff794fa8d80b73dd9a788028a1872dbfc2e21c0de043fb7738c11a0b5"
TARGET = "/capstor/store/cscs/swissai/infra01/hf_models/models/swiss-ai/Apertus-v1.5-70B"
TARGET_REVISION = "aeba489e0809b4d72f8fc69701af66cd545f7ec3"
TP = 4
DRAFTER = (
    "/iopsstor/scratch/cscs/faruk_zahiragic/apertus-dspark70b/heads/"
    "dspark-70b-opb-thinkoff-16n-alps-10epoch-e10"
)
DRAFTER_FILES = {
    "model.safetensors": "a7ce255505d6fe976212f5ea4189ebc61c0bf28ef3598357c5dfb23afb01e04e",
    "config.json": "962fe2e28df9cfc38b4f1947c3cf8eb5eb18341cb1d0ad65084b41511bd3ffeb",
}
# checkpoint_manifest_sha256 (config.json + weights), as node_sweep.hash_drafters
# recorded it for this head in the 2026-12-01 reduced run.
DRAFTER_CHECKPOINT_SHA256 = "b3107c84eb21490e4435bac198dedce545ae026b9738da6238dede9652c7a297"
DRAFTER_PROVENANCE = {
    "run": "opb-thinkoff-16n-alps-10epoch-20261107T134658Z/checkpoints/epochs/epoch-9",
    "global_step": "81795",
}
DRAFTER_SMALL_FILES = (
    "config.json", "checkpoint_sha256.txt", "export-report.json", "verified-finite.json",
    "val_metrics.json", "training_state.json",
)  # fmt: skip
# The production 8B DSpark pod (pilot dev-dspark-12h-20261029-a): its chat template
# (the model's own plus `enable_thinking = false`) and its four vLLM overlays.
PILOT = "/iopsstor/scratch/cscs/faruk_zahiragic/k-headline/pilot-dev-dspark-12h-20261029-a-restored"
CHAT_TEMPLATE_SHA256 = "7c5a2b5a7020a4b31b83e98f341b06d43474be0f340e27911776092d62de1eec"
OVERLAYS = {
    "workspace/vllm/vllm/v1/spec_decode/llm_base_proposer.py":
        "0e58aca33210246d305e00546487523e671419c8cfc3731773233a5b2d98b3fc",
    "workspace/vllm/vllm/model_executor/models/interfaces.py":
        "aa19923fdb16aad1f406f2c75a3d91b41925da9b7f740488db9e7bf1dafe2a70",
    "workspace/vllm/vllm/v1/worker/gpu/spec_decode/dspark/utils.py":
        "cc8caf1533025f3d6e35d5525fac1e84e518ac38d142139ef9dfdea0fb6a1312",
    "workspace/vllm/vllm/transformers_utils/configs/speculators/algos.py":
        "debc64af5f14ae5504c706b33403c51e27f43026c25582ee3217262fa89e0a96",
}  # fmt: skip
REFERENCE_RUN = REPO_ROOT / "results/8b/k-headline/controlled-20261122T172956Z"
# The pilot environment of the 8B run, minus its pilot-directory mount; the JIT caches
# are set per block by the job script.
ENVIRONMENT = """\
image = "{image}"

mounts = [
{overlays}
  "/capstor/store/cscs/swissai/infra01/opentela-share:/opentelabin",
  "/capstor",
  "/iopsstor",
  "/usr/lib64/libhwloc.so.15:/usr/lib/libhwloc.so.15",
  "/usr/lib64/libpciaccess.so.0:/usr/lib/libpciaccess.so.0",
  "/usr/lib64/libxml2.so.2:/usr/lib/libxml2.so.2",
  "/usr/lib64/libnuma.so.1:/usr/lib/libnuma.so.1",
]

workdir = "/workspace/"

[env]
VLLM_NO_USAGE_STATS = "1"
HF_HUB_OFFLINE = "1"
PYTHONNOUSERSITE = "1"
NCCL_NET = "AWS Libfabric"
NCCL_CROSS_NIC = "1"
NCCL_NET_GDR_LEVEL = "PHB"
NCCL_SOCKET_IFNAME = "hsn"
NCCL_PROTO = "^LL128"
FI_CXI_COMPAT = "0"
FI_MR_CACHE_MONITOR = "userfaultfd"
FI_CXI_RX_MATCH_MODE = "software"
FI_CXI_DEFAULT_CQ_SIZE = "131072"
FI_CXI_DEFAULT_TX_SIZE = "32768"
FI_CXI_DISABLE_HOST_REGISTER = "1"
OFI_NCCL_DISABLE_DMABUF = "1"
VLLM_ALLREDUCE_USE_SYMM_MEM = "0"

[annotations]
com.hooks.aws_ofi_nccl.enabled = "true"
com.hooks.aws_ofi_nccl.variant = "cuda13"
com.hooks.cxi.enabled = "true"
"""


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_all(paths: list[Path]) -> dict[str, str]:
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(map(str, paths), pool.map(sha256, paths), strict=True))


def arm_order(block: int, arms: int) -> list[int]:
    """The 8B run's Latin square: block b (GPU slot b-1 there) starts at arm b-1."""
    return [(block - 1 + i) % arms for i in range(arms)]


def kgrid_spec(suite: dict, corpus: Path, template: Path, ks: list[int]) -> dict:
    """The 8B run's node_sweep spec (task_speed.controlled_spec) for the 70B at TP4."""
    spec = task_speed.controlled_spec(suite, corpus, TARGET, DRAFTER, str(template), None, ks)
    spec["stage"] = "70b"
    for arm in spec["arms"]:
        arm["tensor_parallel_size"] = TP
    return spec


def check_corpus(manifest: dict, reference: dict) -> dict:
    """The chosen prompts per slice must be the 8B run's (its first N for fewer prompts)."""
    problems = []
    for label, entry in manifest["slices"].items():
        ref = reference["slices"].get(label)
        if ref is None:
            problems.append(f"{label}: not in the reference")
            continue
        for key in ("class", "source", "source_sha256"):
            if entry[key] != ref[key]:
                problems.append(f"{label}: {key} differs")
        if entry["ids"] != ref["ids"][: len(entry["ids"])]:
            problems.append(f"{label}: prompt IDs differ")
    full = manifest["prompts_per_slice"] == reference["prompts_per_slice"] and set(
        manifest["slices"]
    ) == set(reference["slices"])
    if full and manifest["corpus_sha256"] != reference["corpus_sha256"]:
        problems.append("corpus_sha256 differs from the reference run's")
    return {
        "reference": str(REFERENCE_RUN / "corpus-manifest.json"),
        "reference_corpus_sha256": reference["corpus_sha256"],
        "corpus_sha256": manifest["corpus_sha256"],
        "full_suite": full,
        "identical": full and not problems,
        "problems": problems,
    }


def prepare(args) -> None:
    suite = task_speed.load_suite(args.suite)
    # Absolute: the paths go into container mounts and the engine argv.
    root = args.campaign.resolve()
    root.mkdir(parents=True, exist_ok=False)
    corpus = root / "corpus.jsonl"
    manifest = task_speed.build_corpus(suite, args.inputs, corpus)
    write_json(root / "corpus-manifest.json", manifest)
    reference = json.loads((REFERENCE_RUN / "corpus-manifest.json").read_text())
    check = check_corpus(manifest, reference)
    write_json(root / "corpus-check.json", check)
    if check["problems"]:
        raise SystemExit(f"corpus differs from the 8B run's: {check['problems']}")
    shutil.copy2(args.suite, root / "suite.yaml")
    shutil.copy2(__file__, root / Path(__file__).name)
    template = root / "chat_template.jinja"
    shutil.copy2(Path(PILOT) / "chat_template.jinja", template)
    if sha256(template) != CHAT_TEMPLATE_SHA256:
        raise SystemExit("chat template differs from the production pod's")
    for name, digest in OVERLAYS.items():
        target = root / "overlays" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(PILOT) / "overlays" / name, target)
        if sha256(target) != digest:
            raise SystemExit(f"overlay {name} differs from the production pod's")
    drafter_dir = root / "drafter"
    drafter_dir.mkdir()
    for name in DRAFTER_SMALL_FILES:
        shutil.copy2(Path(DRAFTER) / name, drafter_dir / name)
    if sha256(drafter_dir / "config.json") != DRAFTER_FILES["config.json"]:
        raise SystemExit("drafter config.json differs from the exported head's")
    overlay_mounts = "\n".join(f'  "{root / "overlays" / name}:/{name}",' for name in OVERLAYS)
    (root / "environment.toml").write_text(ENVIRONMENT.format(image=IMAGE, overlays=overlay_mounts))
    if args.preflight:
        shutil.copy2(args.preflight, root / "preflight.json")
    spec = kgrid_spec(suite, corpus, template, args.ks)
    write_json(root / "spec.json", spec)
    plan = build_plan(spec, check_heads=False)
    names = [arm.name for arm in plan.arms]
    write_json(
        root / "campaign.json",
        {
            "created": datetime.now(UTC).isoformat(),
            "design": (
                "one block per Slurm job on one 4-GPU GH200 node; plain and one DSpark "
                "arm per k, one after the other, each a fresh TP4 engine on all four "
                "GPUs; arm order rotated by block (8B run's Latin square)"
            ),
            "reference_run": str(REFERENCE_RUN.relative_to(REPO_ROOT)),
            "image": IMAGE,
            "image_sha256": IMAGE_SHA256,
            "target": TARGET,
            "target_revision": TARGET_REVISION,
            "tensor_parallel_size": TP,
            "drafter": DRAFTER,
            "drafter_files": DRAFTER_FILES,
            "drafter_checkpoint_sha256": DRAFTER_CHECKPOINT_SHA256,
            "drafter_provenance": DRAFTER_PROVENANCE,
            "chat_template_sha256": CHAT_TEMPLATE_SHA256,
            "overlays": OVERLAYS,
            "overlay_source": PILOT,
            "ks": args.ks,
            "arms": names,
            "arm_order_by_block": {
                str(b): [names[i] for i in arm_order(b, len(names))] for b in range(1, 5)
            },
            "serve_argv": {
                # As served in the container (status.json records its python3 path).
                arm.name: ["python3", "-m", "vllm.entrypoints.openai.api_server"]
                + arm.serve_argv[2:]
                + ["--port", str(arm.port)]
                for arm in plan.arms
            },
            "suite": suite["name"],
            "corpus_sha256": manifest["corpus_sha256"],
            "preflight_source": str(args.preflight) if args.preflight else None,
        },
    )
    print(json.dumps({"campaign": str(root), "corpus": check, "arms": names}))


def target_files() -> list[Path]:
    """The files the 8B pilot's preflight hashed, for the 70B checkpoint."""
    names = [
        "chat_template.jinja", "config.json", "generation_config.json",
        "model.safetensors.index.json", "special_tokens_map.json", "tokenizer.json",
        "tokenizer_config.json",
    ]  # fmt: skip
    root = Path(TARGET)
    files = [root / name for name in names] + sorted(root.glob("model-*.safetensors"))
    return files


def runtime_files() -> list[Path]:
    """Image, target and drafter: what the 8B run's pilot preflight covered."""
    return [Path(IMAGE)] + target_files() + [Path(DRAFTER) / name for name in DRAFTER_FILES]


def preflight(args) -> None:
    """Hash the runtime once (in the smoke job); every block rechecks it after timing.

    The campaign's own inputs (chat template, overlays, corpus) are checked against
    their pinned digests by prepare and again inside each block job."""
    started = datetime.now(UTC).isoformat()
    digests = hash_all(runtime_files())
    expected = {
        IMAGE: IMAGE_SHA256,
        **{str(Path(DRAFTER) / name): digest for name, digest in DRAFTER_FILES.items()},
    }
    mismatched = [path for path, digest in expected.items() if digests[path] != digest]
    result = {
        "started": started,
        "finished": datetime.now(UTC).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "target_revision_file": (Path(TARGET) / ".revision").read_text().strip(),
        "files": digests,
        "mismatched_expected": mismatched,
        "passed": not mismatched,
    }
    write_json(args.output, result)
    print(json.dumps({"preflight": result["passed"], "files": len(digests)}))
    if mismatched:
        raise SystemExit(f"hash mismatch: {mismatched}")


def recheck_runtime(root: Path, out: Path) -> dict:
    """Hash image, target and drafter again after all timing, against the preflight."""
    expected = json.loads((root / "preflight.json").read_text())["files"]
    actual = hash_all([Path(p) for p in expected])
    files = [{"path": p, "expected": d, "actual": actual[p]} for p, d in expected.items()]
    result = {
        "verified_at": datetime.now(UTC).isoformat(),
        "passed": all(f["expected"] == f["actual"] for f in files),
        "files": files,
    }
    write_json(out / "runtime-recheck.json", result)
    return result


def artifact_manifest(out: Path) -> None:
    files = sorted(p for p in out.rglob("*") if p.is_file() and "vllm-cache" not in p.parts)
    write_json(
        out / "artifact-manifest.json",
        {str(p.relative_to(out)): sha256(p) for p in files if p.name != "artifact-manifest.json"},
    )


def mounted_overlays() -> dict[str, dict[str, str]]:
    """What the container actually serves at the overlay paths (proves the mounts)."""
    found = {}
    for name, digest in OVERLAYS.items():
        path = Path("/") / name
        actual = sha256(path) if path.exists() else None
        found[name] = {"expected": digest, "actual": actual}
    return found


async def run_block(args) -> None:
    root, number = args.campaign.resolve(), args.block
    out = root / f"block-{number}"
    out.mkdir(exist_ok=False)
    campaign = json.loads((root / "campaign.json").read_text())
    manifest = json.loads((root / "corpus-manifest.json").read_text())
    if task_speed.file_sha256(root / "corpus.jsonl") != manifest["corpus_sha256"]:
        raise SystemExit("corpus.jsonl does not match its manifest")
    if not json.loads((root / "preflight.json").read_text())["passed"]:
        raise SystemExit("preflight did not pass")
    for path, digest in [(root / "chat_template.jinja", CHAT_TEMPLATE_SHA256)] + [
        (root / "overlays" / name, digest) for name, digest in OVERLAYS.items()
    ]:
        if sha256(path) != digest:
            raise SystemExit(f"{path} differs from its pinned digest")
    overlays = mounted_overlays()
    if any(v["expected"] != v["actual"] for v in overlays.values()):
        raise SystemExit(f"overlays not mounted as expected: {overlays}")
    checkpoint_sha256 = _dspark_sha256(DRAFTER)
    if checkpoint_sha256 != DRAFTER_CHECKPOINT_SHA256:
        raise SystemExit(f"drafter checkpoint sha256 {checkpoint_sha256} differs")
    spec = json.loads((root / "spec.json").read_text())
    plan = build_plan(spec)
    order = arm_order(number, len(plan.arms))
    gpus = [int(g) for g in args.gpus.split(",")]
    provenance = {
        "branch": os.environ["KGRID_BRANCH"],
        "revision": os.environ["KGRID_REVISION"],
        "argv": sys.argv,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME"),
        "block": number,
        "gpus": gpus,
        "arm_order": [plan.arms[i].name for i in order],
        "gpu_inventory": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,clocks.max.sm,power.limit",
                "--format=csv",
            ],
            text=True,
        ),
        "mounted_overlays": overlays,
        "checkpoint_sha256": checkpoint_sha256,
        "python": sys.executable,
        "design": campaign["design"],
    }
    write_json(out / "provenance.json", provenance)
    statuses = []
    for index in order:
        arm = plan.arms[index]
        # The 8B run's server entry point (the release's module API server).
        arm.serve_argv[:2] = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
        arm.metadata.update(
            {
                "checkpoint_sha256": checkpoint_sha256,
                "target_revision": TARGET_REVISION,
                "target_model": TARGET,
                "target_tensor_parallel_size": str(TP),
                "source_revision": provenance["revision"],
                "source_branch": provenance["branch"],
                "pair": str(number),
                "block": str(number),
                "physical_gpu": ",".join(map(str, gpus)),
                "node": provenance["node"] or "",
                "corpus_sha256": manifest["corpus_sha256"],
                "suite": manifest["suite"],
                "drafter_run": DRAFTER_PROVENANCE["run"],
                "drafter_global_step": DRAFTER_PROVENANCE["global_step"],
                "slurm_job_id": provenance["slurm_job_id"] or "",
            }
        )
        print(f"start block={number} arm={arm.name}", flush=True)
        status = await run_arm(arm, gpus, plan, out, f"k-headline-70b-block-{number}")
        statuses.append({"block": number, **status})
        write_json(out / "block-status.json", statuses)
        print(f"done block={number} arm={arm.name} status={status.get('status')}", flush=True)
        if status.get("status") != "ok":
            break  # the report rejects this block's missing arms
    recheck = recheck_runtime(root, out)
    artifact_manifest(out)
    failed = [s for s in statuses if s.get("status") != "ok"]
    print(json.dumps({"arms": len(statuses), "failed": len(failed), "runtime": recheck["passed"]}))
    if failed or len(statuses) != len(plan.arms) or not recheck["passed"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    prep.add_argument("--inputs", type=Path, required=True)
    prep.add_argument("--suite", type=Path, default=REPO_ROOT / "experiments/task-speed/suite.yaml")
    prep.add_argument(
        "--ks", type=lambda text: [int(k) for k in text.split(",")], default=[3, 5, 7]
    )
    prep.add_argument("--preflight", type=Path, help="an earlier preflight.json to reuse")
    pre = sub.add_parser("preflight")
    pre.add_argument("--output", type=Path, required=True)
    blk = sub.add_parser("block")
    blk.add_argument("--campaign", type=Path, required=True)
    blk.add_argument("--block", type=int, required=True)
    blk.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "preflight":
        preflight(args)
    else:
        asyncio.run(run_block(args))


if __name__ == "__main__":
    main()
