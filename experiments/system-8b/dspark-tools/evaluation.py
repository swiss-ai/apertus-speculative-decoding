"""Adapter for the pinned evals-post-train driver, run in its own Python 3.11 env."""

import argparse
import hashlib
import json
import os
import random
import shutil
import threading
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

MODEL = "apertus-8b-paired"
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
AST = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)


def dump(path, value):
    with path.open("x") as stream:
        json.dump(value, stream)


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def synthetic(n):
    """Independent screen with selection, typed arguments, empty and parallel calls."""
    for i in range(n):
        key = 1000 + i
        names = ("lookup_order", "lookup_customer", "lookup_item", "lookup_invoice")
        name = names[(i // 4) % len(names)]
        functions = [
            {
                "name": fn,
                "description": "Look up one " + fn[7:] + " record by ID.",
                "parameters": {
                    "type": "dict",
                    "properties": {"id": {"type": "integer", "description": "Record ID."}},
                    "required": ["id"],
                },
            }
            for fn in names
        ]
        ids = [key, 5000 + key] if i % 4 == 2 else [key]
        text = f"Look up the {name[7:]} record for each ID in {ids}."
        truth = [{name: {"id": [j]}} for j in ids]
        if i % 4 == 0:
            functions = [fn for fn in functions if fn["name"] == name]
        if i % 4 == 3:
            functions = [
                {
                    "name": "local_time",
                    "description": f"Local time in zone {i}.",
                    "parameters": {"type": "dict", "properties": {}, "required": []},
                }
            ]
            truth, text = [{"local_time": {}}], f"Get the local time in zone {i}."
        category = ("simple_python", "multiple", "parallel_multiple", "simple_python")[i % 4]
        yield (
            category,
            {
                "id": f"pilot_{i}",
                "question": [[{"role": "user", "content": text}]],
                "function": functions,
            },
            truth,
        )


def corpus(pilot):
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

    if pilot:
        for cat, item, answer in synthetic(160):
            yield cat, item, item, answer
        return
    for cat in AST:
        plain = load_dataset_entry(cat, include_language_specific_hint=False)
        for item, check, ref in zip(
            load_dataset_entry(cat), plain, load_ground_truth_entry(cat), strict=True
        ):
            if item["id"] != check["id"]:
                raise ValueError("checker and generation order differ")
            yield cat, item, check, ref["ground_truth"]


def compile_tasks(handler, pilot):
    data = {}
    for cat, item, check, truth in corpus(pilot):
        request = handler._pre_query_processing_FC({}, item)
        request = handler._compile_tools(request, item)
        request = handler.add_first_turn_message_FC(request, item["question"][0])
        data[item["id"]] = dict(
            category=cat,
            messages=request["message"],
            tools=request["tools"],
            check=check,
            truth=truth,
        )
    if len(data) != (160 if pilot else 2501):
        raise ValueError("unexpected corpus size")
    return data


def valid_args(arg):
    try:
        return isinstance(json.loads(arg), dict)
    except (TypeError, ValueError):
        return False


def score(handler, task, task_id, calls):
    from bfcl_eval.eval_checker import eval_runner as runner

    cat = task["category"]
    language = "JAVA" if runner.is_java(cat) else "JAVASCRIPT" if runner.is_js(cat) else "PYTHON"
    truth = task["truth"]
    expected = Counter(next(iter(x)).replace(".", "_") for x in truth)
    actual = Counter(next(iter(x)) for x in calls)
    malformed = any(not valid_args(next(iter(call.values()))) for call in calls)
    result = runner._evaluate_single_ast_entry(
        handler,
        task_id,
        calls,
        truth,
        task["check"],
        handler.registry_name,
        cat,
        getattr(runner.Language, language),
        getattr(runner.ReturnFormat, language),
    )
    ok = bool(result["valid"])
    return dict(
        required=len(truth),
        function_ok=expected == actual,
        argument_ok=ok,
        malformed=malformed,
        checker_error=result.get("error_type"),
        correct=ok,
    )


def response_details(response):
    """Observe a reply without changing how the SDK handles an invalid body."""
    try:
        raw = response.json()
        choice = raw["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        usage = raw.get("usage") or {}
        if not isinstance(calls, list):
            return {"error": "MalformedResponse", "malformed": 1}
        malformed = sum(
            not isinstance(call, dict)
            or not isinstance(call.get("function"), dict)
            or not call["function"].get("name")
            or not valid_args(call["function"].get("arguments"))
            for call in calls
        )
        return dict(
            finish=choice.get("finish_reason"),
            calls=len(calls),
            unparsed_marker=not calls and "<|tools_prefix|>" in (message.get("content") or ""),
            malformed=malformed,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            reasoning=bool(message.get("reasoning")),
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return {"error": "MalformedResponse", "malformed": 1}


def trace(out):
    """Record SDK attempts, retries and simulator time without changing requests."""
    import httpx2 as httpx
    from bfcl_eval.model_handler import base_handler
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    send = httpx.Client.send
    execute = base_handler.execute_multi_turn_func_call
    infer = OpenAICompletionsHandler.inference
    local = threading.local()
    lock = threading.Lock()

    def record(**row):
        with lock, (out / "requests.jsonl").open("a") as f:
            print(json.dumps({"id": local.task, **row}), file=f)

    def tagged(self, test_entry, *args, **kwargs):
        local.task = test_entry["id"]
        return infer(self, test_entry, *args, **kwargs)

    def timed_send(self, request, *args, **kwargs):
        if not request.url.path.endswith("/chat/completions"):
            return send(self, request, *args, **kwargs)
        payload = json.loads(request.content)
        if payload.get("chat_template_kwargs") != OFF["chat_template_kwargs"] or (
            payload.get("temperature") != 0.001 or request.url.host != "127.0.0.1"
        ):
            raise ValueError("unexpected BFCL request settings")
        start = time.monotonic()
        row = {"kind": "serve", "status": None}
        try:
            response = send(self, request, *args, **kwargs)
            row["status"] = response.status_code
            if response.is_success:
                row.update(response_details(response))
            return response
        except Exception as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            record(**row, seconds=time.monotonic() - start)

    def timed_execution(*args, **kwargs):
        start = time.monotonic()
        try:
            return execute(*args, **kwargs)
        finally:
            record(kind="tool" if args[0] else "setup", seconds=time.monotonic() - start)

    OpenAICompletionsHandler.inference = tagged
    base_handler.execute_multi_turn_func_call = timed_execution
    httpx.Client.send = timed_send


def failure_type(failure):
    nested = failure.get("error")
    if isinstance(nested, dict):
        return nested.get("error_type", failure.get("error_type"))
    return failure.get("error_type")


def summarize(out, registry, categories, limit):
    from bfcl_eval.utils import load_dataset_entry

    summary = json.loads((out / "summary.json").read_text())
    rows = []
    for cat in categories:
        expected = [e["id"] for e in load_dataset_entry(cat)][:limit]
        (result,) = (out / "result" / registry).rglob(f"BFCL_v4_{cat}_result.json")
        (path,) = (out / "score" / registry).rglob(f"BFCL_v4_{cat}_score.json")
        entries = [json.loads(line) for line in result.read_text().splitlines() if line]
        bad = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()[1:])}
        totals = summary["categories"][cat]
        if (
            Counter(r["id"] for r in entries) != Counter(expected)
            or totals["total"] != len(expected)
            or len(expected) - len(bad) != totals["correct"]
            or bad.keys() - set(expected)
        ):
            raise ValueError(f"incomplete results for {cat}")
        truth = {}
        if cat in AST:
            from bfcl_eval.utils import load_ground_truth_entry

            truth = dict(zip(expected, load_ground_truth_entry(cat)[:limit], strict=True))
        for entry in entries:
            key = entry["id"]
            failure = bad.get(key, {})
            row = dict(
                id=key, category=cat, correct=key not in bad, error_type=failure_type(failure)
            )
            if cat in AST:
                wanted = Counter(
                    next(iter(x)).replace(".", "_") for x in truth[key]["ground_truth"]
                )
                calls = entry["result"] if isinstance(entry["result"], list) else []
                names = Counter(next(iter(x)) for x in calls)
                row.update(
                    function_ok=wanted == names,
                    argument_ok=row["correct"],
                    required=sum(wanted.values()),
                    missing=not calls,
                )
            rows.append(row)
    if not limit and (len(rows) != 4441 or summary["overall"] is None):
        raise ValueError("incomplete BFCL v3")
    served = {
        rec["id"]
        for rec in map(json.loads, (out / "requests.jsonl").read_text().splitlines())
        if rec["kind"] == "serve"
    }
    if served != {r["id"] for r in rows}:
        raise ValueError("incomplete HTTP trace")
    dump(out / "outcomes.json", rows)


def subset(categories, lane):
    from bfcl_eval.utils import load_dataset_entry

    return {cat: [e["id"] for e in load_dataset_entry(cat)][lane - 1 :: 4] for cat in categories}


def merge(out, driver, parts):
    """Restore the original ordering and score the complete union once."""
    from bfcl_eval.eval_checker.eval_runner import main as evaluate
    from bfcl_eval.utils import load_dataset_entry

    registry = driver.register(MODEL)
    cats = driver.V3_CATEGORIES
    with (out / "requests.jsonl").open("xb") as target:
        for part in parts:
            with (part / "requests.jsonl").open("rb") as source:
                shutil.copyfileobj(source, target)
    for cat in cats:
        records = {}
        ids = [item["id"] for item in load_dataset_entry(cat)]
        for lane, part in enumerate(parts, 1):
            folder = part / "result" / registry
            (path,) = folder.rglob(f"BFCL_v4_{cat}_result.json")
            entries = path.read_text().splitlines()
            by_id = {json.loads(line)["id"]: line for line in entries}
            if len(entries) != len(by_id) or set(by_id) != set(ids[lane - 1 :: 4]):
                raise ValueError(f"wrong shard for {cat}, lane {lane}")
            records.update(by_id)
        dest = out / "result" / registry / path.relative_to(folder)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as stream:
            for key in ids:
                print(records[key], file=stream)
    evaluate([registry], cats, None, None, partial_eval=False)
    summary = driver.summarize("v3", registry, out / "score")
    summary["inference_errors"] = driver.inference_errors(out / "result", registry)
    dump(out / "summary.json", summary)
    summarize(out, registry, cats, None)


def official(args, driver):
    trace(args.out)
    argv = [
        "--version",
        "v3",
        "--model",
        MODEL,
        "--api-base-url",
        args.url + "/v1",
        "--out-dir",
        str(args.out),
        "--num-threads",
        str(args.load),
        "--llm-args",
        json.dumps({"temperature": 0.001, "extra_body": OFF}),
    ]
    if args.lane:
        if args.limit:
            raise ValueError("shard and smoke limit cannot be combined")

        # The driver's --limit path selects entries by ID. Change only the ID
        # list, then discard partial scores and re-evaluate the union.
        def select_shard(categories, n, workdir):
            dump(workdir / "test_case_ids_to_generate.json", subset(categories, args.lane))

        driver.first_entries = select_shard
        argv += ["--limit", "1"]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    dump(args.out / "settings.json", dict(argv=argv, effective_temperature=0.01))
    if driver.main(argv):
        raise RuntimeError("driver failed")
    if args.lane:
        expected = {key for ids in subset(driver.V3_CATEGORIES, args.lane).values() for key in ids}
        requests = (args.out / "requests.jsonl").read_text().splitlines()
        if {r["id"] for r in map(json.loads, requests) if r["kind"] == "serve"} != expected:
            raise ValueError("incomplete shard trace")
    else:
        summarize(args.out, driver.registry_name(MODEL), driver.V3_CATEGORIES, args.limit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["official", "prepare", "score", "merge"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--lane", type=int, choices=range(1, 5))
    parser.add_argument("--parts", type=Path, nargs=4)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--load", type=int, choices=(1, 32))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--url")
    parser.add_argument("--tasks", type=Path)
    args = parser.parse_args()
    os.environ.update(BFCL_PROJECT_ROOT=str(args.out.resolve()), OPENAI_API_KEY="none")
    if version("bfcl-eval") != "2026.3.23":
        raise ValueError("unexpected BFCL package")
    import bfcl

    if args.mode == "merge":
        merge(args.out, bfcl, args.parts)
        return
    if args.mode == "official":
        official(args, bfcl)
        return
    from bfcl_eval.eval_checker.eval_runner import get_handler

    handler = get_handler(bfcl.register(MODEL))
    if args.mode == "prepare":
        tasks = compile_tasks(handler, args.pilot)
        keys = list(tasks)
        random.Random(1134).shuffle(keys)
        dump(args.out / "tasks.json", tasks)
        dump(args.out / "order.json", keys)
        dump(
            args.out / "corpus.json",
            dict(
                n=len(keys),
                sha256=digest([keys, tasks]),
                categories=Counter(t["category"] for t in tasks.values()),
            ),
        )
    else:
        tasks = json.loads(args.tasks.read_text())
        data = json.loads((args.out / "responses-raw.json").read_text())
        if data.keys() != tasks.keys():
            raise ValueError("missing responses")
        dump(
            args.out / "scores.json",
            {key: score(handler, tasks[key], key, calls) for key, calls in data.items()},
        )


if __name__ == "__main__":
    main()
