#!/usr/bin/env python3
"""Run the SGLang auxiliary-capture gate against the Apertus PR's model API.

This source-level check needs no installed SGLang, model weights or CUDA. It
executes the two upstream functions verbatim and uses the method names and
inheritance of the patched Apertus classes. The model methods are never run.
"""

import argparse
import ast
import json
from pathlib import Path


def definition(path, name, node_type):
    tree = ast.parse(path.read_text(), filename=str(path))
    return next(node for node in tree.body if isinstance(node, node_type) and node.name == name)


def function(path, name):
    node = definition(path, name, ast.FunctionDef)
    env = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env[name]


def placeholder(*args, **kwargs):
    raise AssertionError("The gate should stop before invoking a target method")


def model_api(node, parent):
    methods = {
        method.name: placeholder
        for method in node.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return type(node.name, (parent,), methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "src", type=Path, help="SGLang v0.5.23 checkout with Apertus PR 32979 applied"
    )
    parser.add_argument("config", type=Path, help="The draft checkpoint's config.json")
    args = parser.parse_args()
    srt = args.src / "python/sglang/srt"

    gamma = function(
        srt / "speculative/dspark_components/dspark_config.py",
        "dspark_gamma_from_num_draft_tokens",
    )
    assert (gamma(4), gamma(8)) == (3, 7)
    print("Verify windows 4 and 8 correspond to 3 and 7 proposed draft tokens.")

    text = definition(srt / "models/apertus.py", "ApertusForCausalLM", ast.ClassDef)
    multimodal = definition(
        srt / "models/apertus_mm.py", "Apertus1p5ForConditionalGeneration", ast.ClassDef
    )
    assert [base.id for base in multimodal.bases if isinstance(base, ast.Name)] == [text.name]
    model = object.__new__(model_api(multimodal, model_api(text, object)))
    capture = function(
        srt / "model_executor/model_runner_components/attention_backend_setup.py",
        "configure_aux_hidden_state_capture",
    )
    layer_ids = json.loads(args.config.read_text())["aux_hidden_state_layer_ids"]
    common = {
        "model": model,
        "eagle_use_aux_hidden_state": False,
        "eagle_aux_hidden_state_layer_ids": None,
        "dflash_target_layer_ids": layer_ids,
    }
    capture(**common, dflash_use_aux_hidden_state=False, is_dspark=False)
    try:
        capture(**common, dflash_use_aux_hidden_state=True, is_dspark=True)
    except ValueError as error:
        assert "set_dspark_layers_to_capture nor set_dflash_layers_to_capture" in str(error)
        print(error)
    else:
        raise AssertionError("The expected Apertus DSpark capture-gate failure was absent")


if __name__ == "__main__":
    main()
