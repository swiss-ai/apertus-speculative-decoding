"""Check #1134 cases on Clariden without exporting decoded outputs."""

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
    rows["replay"] = (out / "replay-raw.json").exists() and continued(
        read("replay").get("final_output")
    )
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for path in folder.glob("*/*/checks.json"):
        dest = path.with_name("diagnostics.json")
        if not dest.exists():
            with dest.open("x") as file:
                json.dump(inspect(path.parent), file, indent=2)
