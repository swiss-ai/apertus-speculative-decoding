"""Construct the installed Chonk replay commit context from all trained decay/bias vectors."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from vllm.model_executor.models.apertus2 import Apertus2KDAAttention, Apertus2KDAForCausalLM
from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMCommitContext


def check(root, depth=3):
    hf = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    cache = SimpleNamespace(
        use_kda_recoverssm=True,
        mamba_cache_dtype="auto",
        mamba_block_size=256,
        mamba_page_size_padded=None,
        mamba_cache_mode="none",
    )
    model = SimpleNamespace(dtype=torch.bfloat16, hf_config=hf)
    cfg = SimpleNamespace(
        model_config=model,
        cache_config=cache,
        speculative_config=SimpleNamespace(num_speculative_tokens=depth),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        num_speculative_tokens=depth,
    )
    shapes = Apertus2KDAForCausalLM.get_mamba_state_shape_from_config(cfg)
    dtypes = Apertus2KDAForCausalLM.get_mamba_state_dtype_from_config(cfg)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    gate_keys = sorted(k for k in index if k.endswith(".self_attn.A_log"))
    assert len(gate_keys) == 31
    layers = []
    for key in gate_keys:
        layer = object.__new__(Apertus2KDAAttention)
        torch.nn.Module.__init__(layer)
        layer.head_dim = hf.linear_key_head_dim
        layer.local_num_heads = hf.linear_num_key_heads
        layer.gate_lower_bound = hf.gate_lower_bound
        for name in ("A_log", "dt_bias"):
            param = key.rsplit(".", 1)[0] + "." + name
            with safe_open(root / index[param], framework="pt", device="cpu") as f:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(f.get_tensor(param).float(), requires_grad=False),
                )
        layer.kv_cache = tuple(
            torch.empty((2, *shape), dtype=dt) for shape, dt in zip(shapes, dtypes, strict=True)
        )
        layers.append(layer)
    ctx = KDARecoverSSMCommitContext.create(layers, spec_query_len=depth + 1, max_num_reqs=256)
    assert ctx.conv_history_len == 3 and ctx.lower_bound == -5.0
    assert ctx.spec_query_len == depth + 1
    assert ctx.A_log.shape == (31, 28) and ctx.dt_bias.shape == (31, 28, 128)
    for i, layer in enumerate(layers):
        assert ctx.state_base_addrs[i].item() == layer.kv_cache[1].data_ptr()
        assert torch.equal(ctx.dt_bias[i], layer.dt_bias.view(28, 128))
        assert torch.equal(ctx.A_log[i], layer.A_log)
    path = Path(inspect.getfile(KDARecoverSSMCommitContext))
    return dict(
        passed=True,
        layers=len(layers),
        history=ctx.conv_history_len,
        window=ctx.spec_query_len,
        bound=ctx.lower_bound,
        stacked_decay=list(ctx.A_log.shape),
        stacked_bias=list(ctx.dt_bias.shape),
        cache_shapes=[list(t.shape) for t in layers[0].kv_cache],
        buffers=len(ctx.checkpoints),
        recoverssm_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 5, 7), default=3)
    args = parser.parse_args()
    print(json.dumps(check(args.target, args.depth), indent=2))
