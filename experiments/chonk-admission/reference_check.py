"""Run selected pinned vLLM methods on CPU fixtures and check page-bound results."""

import argparse
import ast
import hashlib
import json
from collections import defaultdict
from math import prod
from pathlib import Path
from types import SimpleNamespace

# Each file is authenticated before its selected methods are executed.
SHAPES = "vllm/model_executor/layers/mamba/mamba_utils.py"
SPEC = "vllm/model_executor/layers/mamba/abstract.py"
MANAGERS = "vllm/v1/core/single_type_kv_cache_manager.py"
HASHES = {
    ("snapshot", SHAPES): "fb15e26fcfe4f7ab72a61a64fee8b8ea0c49b7f28a23b6a9dede099e41489231",
    ("compact", SHAPES): "b1e57f7f034996be4ed477224141d4caa7df76ad99f558beb71524d048d5cb87",
    ("snapshot", SPEC): "7b53ee512a12067d323d9ebd4f877297dbea7800d476130d6442fb0ea5eee202",
    ("compact", SPEC): "aab6570c943c35bd599e0bfa7a3b13e84900645fc8cd00a798d57e32c2216e1f",
    ("snapshot", MANAGERS): "dc6d2e64cc4cd8cbb3f4bd77d2d035038658d75b6e52f9ace0cf637a4897f71f",
}


def methods(root, mode, filename, name, wanted, namespace, base=None):
    source = (root / filename).read_bytes()
    if hashlib.sha256(source).hexdigest() != HASHES[mode, filename]:
        raise ValueError(f"unexpected upstream source: {filename} ({mode})")
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {f.name for f in cls.body} == set(wanted)
    cls.bases = [] if base is None else [ast.Name(id=base, ctx=ast.Load())]
    cls.decorator_list = []
    # Avoid CUDA imports and the unrelated abstract methods of the source classes.
    definition = "from __future__ import annotations\n" + ast.unparse(cls)
    exec(compile(definition, filename, "exec"), namespace)
    return namespace[name]


def check(root, mode, rows, namespace):
    shape_methods = ["_orient_conv_shape", "kda_state_shape"]
    widths = [2, 4]
    if mode == "compact":
        shape_methods.append("append_kda_recoverssm_record")
        widths += [4, 2]
    shapes = methods(root, mode, SHAPES, "MambaStateShapeCalculator", shape_methods, namespace)
    layer = methods(root, mode, SPEC, "MambaBase", ["get_kv_cache_spec"], namespace)()
    for row in rows:
        k = row["k"]
        base = shapes.kda_state_shape(1, 28, 128, conv_kernel_size=4, num_spec=k)
        state = base
        if mode == "compact":
            state = shapes.append_kda_recoverssm_record(base, 28, 128, 1, 1 + k)
        nbytes = sum(prod(s) * w for s, w in zip(state, widths, strict=True))
        assert nbytes == (
            row["persistent_matrix_bytes_per_kda_layer"]
            + row["conv_bytes_per_kda_layer"]
            + (row["compact_record_bytes_per_kda_layer"] if mode == "compact" else 0)
        )
        page = row[f"{mode}_aligned_page_tokens"]
        assert (page - 16) * 1792 < nbytes <= page * 1792
        cfg = SimpleNamespace(
            cache_config=SimpleNamespace(
                mamba_block_size=page,
                mamba_page_size_padded=page * 1792,
                mamba_cache_mode="align",
                use_kda_recoverssm=(mode == "compact"),
            ),
            num_speculative_tokens=k,
            speculative_config=SimpleNamespace(num_speculative_tokens=k),
        )
        layer.get_state_shape = lambda s=state: s
        layer.get_state_dtype = lambda w=widths: w
        layer.mamba_type = "kda"
        spec = layer.get_kv_cache_spec(cfg)
        slots = row[f"{mode}_reference_extra_blocks_per_kda_group"]
        assert spec.num_speculative_blocks == slots
        for cache_mode in ["none", "align"]:
            m = namespace["MambaManager"]()
            m.kv_cache_spec = spec
            m.num_speculative_blocks = slots
            m.block_size = page
            m.mamba_cache_mode = cache_mode
            m.req_to_blocks = defaultdict(list)
            m.num_cached_block = {}
            m._allocated_block_reqs = set()
            m._partial_hit_reqs = set()
            assert m.get_num_blocks_to_allocate("cold", 400, [], 0, 0, 400) == 1 + slots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot_source", type=Path)
    p.add_argument("compact_source", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    rows = json.loads(args.result.read_text())["rows"]
    namespace = {
        "divide": lambda a, b: a // b,
        "is_conv_state_dim_first": lambda: False,
        "cdiv": lambda a, b: -(-a // b),
        "MambaSpec": SimpleNamespace,
    }
    methods(
        args.snapshot_source,
        "snapshot",
        MANAGERS,
        "SingleTypeKVCacheManager",
        ["get_num_blocks_to_allocate", "_get_num_evictable_blocks", "_has_partial_local_hit"],
        namespace,
    )
    methods(
        args.snapshot_source,
        "snapshot",
        MANAGERS,
        "MambaManager",
        ["get_num_blocks_to_allocate", "get_num_skipped_tokens"],
        namespace,
        base="SingleTypeKVCacheManager",
    )
    check(args.snapshot_source, "snapshot", rows, namespace)
    check(args.compact_source, "compact", rows, namespace)
    print("Verified state bytes, aligned page inequalities, spec slots and cold block requests")
    print(f"for {len(rows)} draft lengths, two cache layouts, and align/none reservation modes.")


if __name__ == "__main__":
    main()
