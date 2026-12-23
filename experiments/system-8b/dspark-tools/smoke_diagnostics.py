"""Check #1134 cases on Clariden without exporting decoded outputs."""

import hashlib
import json
import re
import sys
from pathlib import Path


def expected(name, calls):
    if not calls or len(calls) != 1:
        return False
    try:
        function = calls[0]["function"]
        args = json.loads(function["arguments"])
        if function["name"] != "get_temperature" or not isinstance(args, dict):
            return False
        if name == "empty":
            return args == {}
        if args.get("city") != "Bern":
            return False
        if name == "default":
            return set(args) <= {"city", "days"} and args.get("days", 1) in (1, 2)
        return set(args) == {"city"}
    except (KeyError, ValueError, TypeError):
        return False


def continued(text):
    return bool(re.search(r"(?<![0-9.-])17(?![0-9])", text or ""))


def empty_diagnostics(text):
    # A failed tool parse can be returned as ordinary text with HTTP 200.
    body = text or ""
    prefix = "<|tools_prefix|>"
    suffix = "<|tools_suffix|>"
    payload = body.partition(prefix)[2].partition(suffix)[0].strip()
    try:
        parsed = json.loads(payload)
    except ValueError:
        parsed = None
    return dict(
        prefix=prefix in body,
        suffix=suffix in body,
        mentions_tool="get_temperature" in body,
        valid_list=isinstance(parsed, list),
        expected_payload=parsed == [{"get_temperature": {}}],
    )


def inspect(out):
    def read(name):
        return json.loads((out / (name + "-raw.json")).read_text())

    rows = {}
    for name in (
        "auto",
        "empty",
        "default",
        "missing-description",
        "continuation",
        "required",
        "named",
    ):
        raw = read(name)
        message = (raw.get("choices") or [{}])[0].get("message", {})
        stream = read(name + "-stream")
        if name == "continuation":
            rows[name] = [continued(message.get("content")), continued(stream.get("final_output"))]
        else:
            rows[name] = [expected(name, source.get("tool_calls")) for source in (message, stream)]
        if name == "empty":
            rows["empty_text"] = [
                empty_diagnostics(message.get("content")),
                empty_diagnostics(stream.get("final_output")),
            ]
    rows["replay"] = (out / "replay-raw.json").exists() and continued(
        read("replay").get("final_output")
    )
    return rows


def argument_types(message):
    shapes = []
    for call in message.get("tool_calls") or []:
        function = call["function"]
        try:
            kind = type(json.loads(function.get("arguments"))).__name__
        except (TypeError, ValueError):
            kind = "invalid_json"
        shapes.append(dict(name_ok=function.get("name") == "get_temperature", argument_type=kind))
    return shapes


def summarize(root):
    evidence = {}
    for path in sorted(root.glob("*/*/checks.json")):
        directory = path.parent

        def read(name, directory=directory):
            return json.loads((directory / name).read_text())

        checks = read("checks.json")
        forced = {}
        for key in ("required", "named"):
            raw = read(key + "-raw.json")
            message = (raw.get("choices") or [{}])[0].get("message") or {}
            forced[key] = [argument_types(message), argument_types(read(key + "-stream-raw.json"))]
        evidence[str(directory.relative_to(root))] = dict(
            checks_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            passed=checks["passed"],
            prompt_match=checks["prompt_match"],
            active_drafts=checks["counters"]["drafts"],
            accepted=checks["counters"]["accepted_tokens"],
            teardown=read("teardown.json")["passed"],
            startup_s=read("ready.json")["startup_seconds"],
            expected=inspect(directory),
            forced=forced,
        )
    if len(evidence) != 6:
        raise ValueError("expected five current deployments and one regression control")
    return evidence


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["--summary"]:
        print(json.dumps(summarize(folder), indent=2))
        sys.exit(0)
    for path in folder.glob("*/*/checks.json"):
        dest = path.with_name("diagnostics.json")
        if not dest.exists():
            with dest.open("x") as file:
                json.dump(inspect(path.parent), file, indent=2)
