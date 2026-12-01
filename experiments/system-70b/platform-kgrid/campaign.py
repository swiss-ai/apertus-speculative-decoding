"""Drive the 70B platform k-grid campaign: 4 blocks x (plain, k3, k5, k7) windows.

  campaign.py plan     --campaign-dir DIR [--replace NEW=OLD]
  campaign.py status   --campaign-dir DIR [--json]
  campaign.py next     --campaign-dir DIR
  campaign.py estimate [--json]
  campaign.py reject-window --campaign-dir DIR --block N --mode M --reason TEXT
  campaign.py manifest --campaign-dir DIR
  campaign.py shell-env                      # platform settings for pod-window.sh
  campaign.py adopt    --campaign-dir DIR --fetched TMP --block N --mode M   (fetch helper)
  campaign.py refs     --toggle-dir OUT     (gates: the pod and its ConfigMaps, for the shell)
  campaign.py check-gates --toggle-dir OUT --block N --mode M   (gates: every check, gates.json)

DIR is the local campaign directory, results/70b/platform-kgrid/<campaign>; the
client pod holds the same tree under /work/live/<campaign> (pod-window.sh).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

from apertus_bench import platform_kgrid as kgrid
from apertus_bench import task_speed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAMPAIGN = HERE / "campaign.yaml"
SWEEPS = ROOT / "results/70b/sweeps"
CLARIDEN_70B = {
    "plain": "dspark-10ep-task-speed-plain-20261201T091314Z",
    "k3": "dspark-10ep-task-speed-k3-20261201T091427Z",
    "k7": "dspark-10ep-task-speed-k7-20261201T091431Z",
}
REFERENCE_8B = ROOT / "results/8b/k-headline/report-20261122/k-grid-results.json"


def load(args):
    campaign = kgrid.load_campaign(args.campaign_file)
    suite = task_speed.load_suite(ROOT / campaign["suite"])
    return campaign, suite


def read_plan(root: Path) -> dict:
    path = root / "campaign-plan.json"
    if not path.exists():
        sys.exit(f"{path} missing: run `campaign.py plan` first")
    return json.loads(path.read_text())


def cmd_plan(args) -> None:
    campaign, _ = load(args)
    unresolved = kgrid.placeholders(campaign)
    if unresolved and not args.allow_placeholders:
        sys.exit(f"fill these campaign.yaml values first: {', '.join(unresolved)}")
    path = args.campaign_dir / "campaign-plan.json"
    sha = hashlib.sha256(args.campaign_file.read_bytes()).hexdigest()
    old = json.loads(path.read_text()) if path.exists() else None
    if old and old["campaign_yaml_sha256"] != sha:
        sys.exit("campaign.yaml changed since the plan; never rewrite a started campaign")
    # Replacement blocks only ever add windows: earlier ones are kept.
    replacements = {int(k): v for k, v in (old or {}).get("replacements", {}).items()}
    for item in args.replace or []:
        new, _, replaced = item.partition("=")
        replacements[int(new)] = int(replaced)
    plan = kgrid.make_plan(campaign, replacements)
    if old:
        if plan["windows"][: len(old["windows"])] != old["windows"]:
            sys.exit(f"{path} holds a different plan; never rewrite a started campaign")
        plan["created"] = old["created"]
        plan["amended"] = datetime.now(UTC).isoformat()
    else:
        plan["created"] = datetime.now(UTC).isoformat()
    plan["campaign_yaml_sha256"] = sha
    args.campaign_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    print_plan(plan)


def toggle_text(step: dict, spec_k: int) -> str:
    """The Git change before a window (rob-poc, one PR each)."""
    return {
        "scale-up": f"window setup: pin the node, replicas: 1, SPEC_K={spec_k}",
        "set": f"set SPEC_K={spec_k}",
        "restart": f"restart the pod (same SPEC_K={spec_k})",
    }[step["action"]]


def print_plan(plan: dict) -> None:
    print("| # | Block | Position | Mode | SPEC_K | Before it (Git) |")
    print("|---|---|---|---|---|---|")
    steps = {t["before_window"]: t for t in plan["toggles"]}
    for w in plan["windows"]:
        print(
            f"| {w['index']} | {w['block']} | {w['position']} | {w['mode']} | {w['spec_k']} | "
            f"{toggle_text(steps[w['index']], w['spec_k'])} |"
        )
    print(
        f"\n{kgrid.pod_starts(plan['toggles'])} pod starts; after the last window, "
        "replicas: 0 (Git)."
    )


def cmd_status(args) -> None:
    campaign, suite = load(args)
    plan = read_plan(args.campaign_dir)
    status = kgrid.campaign_status(args.campaign_dir, plan, suite)
    if args.json:
        print(json.dumps(status, indent=2))
        return
    cells = len(suite["slices"]) * len(suite["concurrencies"])
    print(
        "| # | Block | Mode | Status | Valid cells | Rejected attempts | Node | Started | Ended |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for w in status["windows"]:
        print(
            f"| {w['index']} | {w['block']} | {w['mode']} | {w['status']} | "
            f"{w['valid_cells']}/{w.get('cells', cells)}"
            f" | {w.get('rejected_attempts', 0)} | {w.get('node') or '–'} | "
            f"{w.get('started') or '–'} | {w.get('ended') or '–'} |"
        )
    print(f"\nComplete blocks: {status['complete_blocks'] or 'none'}.")
    if status["next"]:
        n = status["next"]
        print(f"Next: window {n['index']}, block {n['block']}, mode {n['mode']} ({n['status']}).")
    else:
        print("All planned windows ok: run report.py.")


def cmd_next(args) -> None:
    campaign, suite = load(args)
    plan = read_plan(args.campaign_dir)
    status = kgrid.campaign_status(args.campaign_dir, plan, suite)
    n = status["next"]
    if n is None:
        print("All planned windows ok. Scale the Deployment to replicas: 0 (Git), then:")
        print(
            f"  python3 {HERE / 'report.py'} --campaign-dir {args.campaign_dir} "
            f"--output results/70b/platform-kgrid/report-<date>"
        )
        return
    step = next(t for t in plan["toggles"] if t["before_window"] == n["index"])
    pw = HERE / "pod-window.sh"
    resume = n["status"] == "incomplete"
    print(
        f"Window {n['index']}/{len(plan['windows'])}: block {n['block']}, position "
        f"{n['position']}, mode {n['mode']} (arm {n['arm']}, SPEC_K={n['spec_k']})."
    )
    if resume:
        print(
            "The window started earlier: resume it on the same pod (no toggle). If the pod "
            "changed or the engine restarted, reject the window first:"
        )
        print(
            f"  python3 {HERE / 'campaign.py'} reject-window --campaign-dir {args.campaign_dir} "
            f"--block {n['block']} --mode {n['mode']} --reason '<why>'"
        )
    else:
        print(f"1. Toggle: {toggle_text(step, n['spec_k'])} (rob-poc PR), wait for Ready.")
    print(f"2. Gates:  {pw} gates {n['block']} {n['mode']}")
    print(f"3. Start:  {pw} start {n['block']} {n['mode']}")
    print(f"4. Watch:  {pw} status {n['block']} {n['mode']}   (exit 0 ok, 3 incomplete, 2 stop)")
    print(f"5. Fetch:  {pw} fetch {n['block']} {n['mode']}")
    print(f"6. Check:  python3 {HERE / 'campaign.py'} status --campaign-dir {args.campaign_dir}")


def cmd_reject(args) -> None:
    arm = kgrid.arm_name(args.mode)
    window = args.campaign_dir / f"block-{args.block}" / arm
    if not window.exists():
        sys.exit(f"{window} does not exist")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = args.campaign_dir / f"block-{args.block}" / "rejected" / f"{arm}-{stamp}"
    target.parent.mkdir(exist_ok=True)
    window.rename(target)
    (target / "rejected-window.json").write_text(
        json.dumps(
            {
                "block": args.block,
                "mode": args.mode,
                "arm": arm,
                "reason": args.reason,
                "rejected": stamp,
            },
            indent=2,
        )
        + "\n"
    )
    index = args.campaign_dir / "windows.json"
    if index.exists():
        windows = json.loads(index.read_text())
        kept = [w for w in windows if (w["block"], w["arm"]) != (args.block, arm)]
        index.write_text(json.dumps(kept, indent=2) + "\n")
    print(f"moved to {target}; rerun the window after a fresh toggle")


def cmd_adopt(args) -> None:
    """Take a fetched window over its local copy only if no local file is lost or changed
    (the pod's tree only grows: cells are never overwritten there)."""
    target = args.campaign_dir / f"block-{args.block}" / kgrid.arm_name(args.mode)
    if any(p.name == "corpus.jsonl" for p in args.fetched.rglob("*")):
        sys.exit("the fetched window holds a corpus.jsonl (restricted text); refusing")
    if target.exists():
        old, new = manifest(target), manifest(args.fetched)
        changed = [p for p, digest in old.items() if new.get(p) != digest and p != "window.json"]
        if changed:
            sys.exit(f"fetch would lose or change {len(changed)} local files, e.g. {changed[:3]}")
        stale = target.with_name(f".{target.name}-replaced")
        target.rename(stale)
        args.fetched.rename(target)
        for path in sorted(stale.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        stale.rmdir()
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        args.fetched.rename(target)
    print(f"{target}: {len(manifest(target))} files")


def manifest(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative != "artifact-manifest.json":
            files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def cmd_manifest(args) -> None:
    files = manifest(args.campaign_dir)
    if any(p.endswith("corpus.jsonl") for p in files):
        sys.exit("the campaign tree holds a corpus.jsonl (restricted text); remove it first")
    (args.campaign_dir / "artifact-manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    print(f"{len(files)} files")


def live_pod(pods: dict) -> dict:
    live = [p for p in pods["items"] if not p["metadata"].get("deletionTimestamp")]
    if len(live) != 1:
        sys.exit(f"expected one pod, found {len(live)}")
    return live[0]


def cmd_refs(args) -> None:
    """From the gates' `kubectl get pods`: keep the one live pod as pod.json and print
    the names the shell needs next (the ConfigMaps are hash-suffixed by kustomize)."""
    campaign, _ = load(args)
    container = campaign["platform"]["container"]
    pod = live_pod(json.loads((args.toggle_dir / "pods.json").read_text()))
    (args.toggle_dir / "pod.json").write_text(json.dumps(pod, indent=2) + "\n")
    try:
        mode_configmap = kgrid.mode_configmap_name(pod, container)
    except kgrid.WindowError as error:
        sys.exit(str(error))
    runtime = [
        v["configMap"]["name"]
        for v in pod["spec"].get("volumes") or []
        if "configMap" in v and v["configMap"]["name"] != mode_configmap
    ]
    values = {
        "POD": pod["metadata"]["name"],
        "POD_UID": pod["metadata"]["uid"],
        "MODE_CONFIGMAP": mode_configmap,
        "RUNTIME_CONFIGMAPS": " ".join(runtime),
    }
    for key, value in values.items():
        print(f"{key}={shlex.quote(value)}")


def check_gates(campaign: dict, toggle: Path, mode: str) -> dict:
    """Everything the gates can check from the files they collected after a toggle;
    the runner repeats the pod, ConfigMap, model and engine checks at window start."""

    def read(name: str) -> dict:
        return json.loads((toggle / name).read_text())

    pod, configmap = read("pod.json"), read("configmap.json")
    container = campaign["platform"]["container"]
    identity = kgrid.pod_identity(pod, container)
    kgrid.check_pod(identity, campaign)
    if any(identity["restarts"].values()):
        raise kgrid.WindowError(f"container restarts {identity['restarts']}")
    mode_configmap = kgrid.check_mode_configmap(pod, configmap, campaign)
    spec_k = kgrid.configmap_spec_k(configmap)
    if spec_k != kgrid.MODES[mode]:
        raise kgrid.WindowError(f"ConfigMap SPEC_K={spec_k}, window mode {mode}")
    ids = kgrid.served_models(campaign, mode)
    kgrid.check_models(read("models.json"), ids, campaign["engine"]["max_model_len"])
    engine = kgrid.check_engine(
        (toggle / "metrics.prom").read_text(), ids[0], campaign["engine"], mode
    )
    kgrid.check_start_record(read("start/mode.json"), read("start/verification.json"), mode, ids[0])
    gpus = [g for g in (toggle / "gpu-uuids.txt").read_text().split() if g]
    tp = int(campaign["target"]["tensor_parallel_size"])
    if len(gpus) != tp:
        raise kgrid.WindowError(f"{len(gpus)} GPUs visible in the pod, TP is {tp}")
    return {
        "passed": True,
        "mode": mode,
        "spec_k": spec_k,
        "pod": identity["pod"],
        "pod_uid": identity["pod_uid"],
        "node": identity["node"],
        "image_digest": identity["image_digest"],
        "mode_configmap": mode_configmap,
        "serving_identity": kgrid.serving_identity(pod, configmap),
        "served_models": ids,
        "process_start_time_seconds": engine["process_start_time_seconds"],
        "gpu_uuids": gpus,
    }


def cmd_check_gates(args) -> None:
    campaign, _ = load(args)
    unresolved = kgrid.placeholders(campaign)
    if unresolved:
        sys.exit(f"fill these campaign.yaml values first: {', '.join(unresolved)}")
    try:
        result = {"block": args.block, **check_gates(campaign, args.toggle_dir, args.mode)}
    except (kgrid.WindowError, FileNotFoundError, KeyError) as error:
        (args.toggle_dir / "gates.json").write_text(
            json.dumps({"passed": False, "error": str(error)}, indent=2) + "\n"
        )
        sys.exit(f"gates failed: {error}")
    (args.toggle_dir / "gates.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("pod", "node", "spec_k", "mode_configmap")}))


def cmd_shell_env(args) -> None:
    campaign, _ = load(args)
    unresolved = [k for k in kgrid.placeholders(campaign) if k.startswith("platform.")]
    if unresolved and not args.allow_placeholders:
        sys.exit(f"fill these campaign.yaml values first: {', '.join(unresolved)}")
    p = campaign["platform"]
    values = {
        "CONTEXT": p["context"],
        "NS": p["namespace"],
        "APP": p["app"],
        "DEPLOYMENT": p["deployment"],
        "CONTAINER": p["container"],
        "CONFIGMAP": p["configmap"],
        "SERVICE": p["service_url"],
        "CLIENT": p["client_pod"],
        "PIN_NODE": p.get("pin_node") or "",
        "CAMPAIGN_NAME": campaign["name"],
        "CORPUS_HOST": campaign["corpus"]["host"],
        "CORPUS_DIR": campaign["corpus"]["dir"],
        "CORPUS_SHA256": campaign["corpus"]["sha256"],
        "READY_TIMEOUT": f"{campaign['window']['ready_timeout_minutes']}m",
        "MODES": " ".join(f"{m}={k}" for m, k in kgrid.MODES.items()),
    }
    for key, value in values.items():
        print(f"{key}={shlex.quote(str(value))}")


# ---------------------------------------------------------------------------
# Duration estimate


def _arm_dir(sweep: Path) -> Path:
    dirs = [d for d in sweep.iterdir() if d.is_dir() and (d / "status.json").exists()]
    if not dirs:  # the tracked tree keeps only the cells
        dirs = [d for d in sweep.iterdir() if d.is_dir()]
    if len(dirs) != 1:
        sys.exit(f"{sweep}: expected one arm directory")
    return dirs[0]


def clariden_rates(sweeps: Path) -> dict[str, dict[str, dict]]:
    """Per measured mode and slice: tokens/request (C=1) and tok/s at C=1 and C=32."""
    rates = {}
    for mode, name in CLARIDEN_70B.items():
        arm = _arm_dir(sweeps / name)
        rates[mode] = {}
        for cell in sorted(arm.glob("*/*/c1/summary.json")):
            label = cell.parts[-3]
            if label == task_speed.PREWARM:
                continue
            c1 = json.loads(cell.read_text())
            c32 = json.loads((cell.parents[1] / "c32" / "summary.json").read_text())
            rates[mode][label] = {
                "tokens_per_request": c1["tokens"]["completion"] / c1["requests"]["attempted"],
                1: c1["tokens"]["output_tokens_per_second"],
                32: c32["tokens"]["output_tokens_per_second"],
            }
    return rates


def shape_8b(reference: Path) -> dict[tuple[str, str], dict[int, float]]:
    """8B tok/s at each C relative to C=1 (for C=8) and C=32 (for C=128), per mode
    and slice, geomean over the 4 blocks."""
    data = json.loads(reference.read_text())
    tokens: dict[tuple[str, str, int], list[float]] = {}
    for k, per_k in data["per_k"].items():
        for row in per_k["rows"]:
            for pair in row["pairs"]:
                tokens.setdefault((f"k{k}", row["slice"], row["concurrency"]), []).append(
                    pair["dspark_tokens_s"]
                )
                if k == "3":
                    tokens.setdefault(("plain", row["slice"], row["concurrency"]), []).append(
                        pair["plain_tokens_s"]
                    )
    rate = {key: statistics.geometric_mean(v) for key, v in tokens.items()}
    shape = {}
    for mode, label, c in rate:
        if c == 1:
            shape[(mode, label)] = {
                8: rate[(mode, label, 8)] / rate[(mode, label, 1)],
                128: rate[(mode, label, 128)] / rate[(mode, label, 32)],
            }
    return shape


def estimate(campaign: dict, suite: dict, sweeps: Path, reference: Path) -> dict:
    measured = clariden_rates(sweeps)
    measured["k5"] = {
        label: {
            "tokens_per_request": statistics.fmean(
                [measured[m][label]["tokens_per_request"] for m in ("k3", "k7")]
            ),
            **{c: (measured["k3"][label][c] * measured["k7"][label][c]) ** 0.5 for c in (1, 32)},
        }
        for label in measured["k3"]
    }
    shape = shape_8b(reference)
    windows = {}
    for mode in kgrid.MODES:
        rates = {}
        for label, m in measured[mode].items():
            s = shape[(mode, label)]
            rates[label] = kgrid.SliceRates(
                m["tokens_per_request"],
                {1: m[1], 8: m[1] * s[8], 32: m[32], 128: m[32] * s[128]},
            )
        windows[mode] = kgrid.window_seconds(rates, suite)
    plan = kgrid.make_plan(campaign)
    restart = 60 * float(campaign["window"]["restart_minutes"])
    measure = sum(windows[w["mode"]]["total"] for w in plan["windows"])
    starts = kgrid.pod_starts(plan["toggles"])
    restarts = starts * restart
    return {
        "windows": windows,
        "restart_seconds": restart,
        "pod_restarts": starts,
        "measurement_seconds": measure,
        "restart_total_seconds": restarts,
        "campaign_seconds": measure + restarts,
        "block_seconds": {
            b: sum(
                windows[w["mode"]]["total"] + restart for w in plan["windows"] if w["block"] == b
            )
            for b in sorted({w["block"] for w in plan["windows"]})
        },
    }


def cmd_estimate(args) -> None:
    campaign, suite = load(args)
    result = estimate(campaign, suite, args.sweeps, args.reference)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    def h(seconds: float) -> str:
        return f"{seconds / 3600:.2f} h"

    cs = suite["concurrencies"]
    print("| Mode | " + " | ".join(f"C={c}" for c in cs) + " | Pre-warm | Window |")
    print("|---" * (len(cs) + 3) + "|")
    for mode, w in result["windows"].items():
        print(
            f"| {mode} | "
            + " | ".join(f"{w[f'c{c}'] / 60:.0f} min" for c in cs)
            + f" | {w['prewarm'] / 60:.0f} min | {h(w['total'])} |"
        )
    print(
        f"\nCampaign: {h(result['measurement_seconds'])} measuring + "
        f"{result['pod_restarts']} pod restarts x {result['restart_seconds'] / 60:.0f} min = "
        f"{h(result['restart_total_seconds'])}; total {h(result['campaign_seconds'])} "
        f"(+10% rerun allowance: {h(1.1 * result['campaign_seconds'])})."
    )
    print(
        "Per block (windows + their restarts): "
        + ", ".join(f"{b}: {h(s)}" for b, s in result["block_seconds"].items())
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--campaign-file", type=Path, default=CAMPAIGN)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--campaign-dir", type=Path, required=True)
    p.add_argument("--replace", action="append", help="NEW=OLD: block NEW replaces block OLD")
    p.add_argument("--allow-placeholders", action="store_true", help="dry runs only")
    p.set_defaults(func=cmd_plan)
    for name, func in (("status", cmd_status), ("next", cmd_next), ("manifest", cmd_manifest)):
        p = sub.add_parser(name)
        p.add_argument("--campaign-dir", type=Path, required=True)
        p.add_argument("--json", action="store_true")
        p.set_defaults(func=func)
    p = sub.add_parser("reject-window")
    p.add_argument("--campaign-dir", type=Path, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--mode", choices=list(kgrid.MODES), required=True)
    p.add_argument("--reason", required=True)
    p.set_defaults(func=cmd_reject)
    p = sub.add_parser("adopt", help="pod-window.sh fetch: replace a local window copy safely")
    p.add_argument("--campaign-dir", type=Path, required=True)
    p.add_argument("--fetched", type=Path, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--mode", choices=list(kgrid.MODES), required=True)
    p.set_defaults(func=cmd_adopt)
    p = sub.add_parser("estimate")
    p.add_argument("--sweeps", type=Path, default=SWEEPS)
    p.add_argument("--reference", type=Path, default=REFERENCE_8B)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_estimate)
    p = sub.add_parser("shell-env")
    p.add_argument("--allow-placeholders", action="store_true")
    p.set_defaults(func=cmd_shell_env)
    p = sub.add_parser("refs", help="pod-window.sh gates: the live pod and its ConfigMaps")
    p.add_argument("--toggle-dir", type=Path, required=True)
    p.set_defaults(func=cmd_refs)
    p = sub.add_parser("check-gates", help="pod-window.sh gates: every check after a toggle")
    p.add_argument("--toggle-dir", type=Path, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--mode", choices=list(kgrid.MODES), required=True)
    p.set_defaults(func=cmd_check_gates)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
