"""Check both Chonk cache prepasses using the patched, installed vLLM runtime."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


def check(config, compact, depth=3):
    import torch
    from vllm.model_executor.models.apertus2 import Apertus2KDAAttention, Apertus2KDAForCausalLM
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAAttentionBackend

    hf = SimpleNamespace(**config)
    model = SimpleNamespace(dtype=torch.bfloat16, hf_config=hf)
    cache = SimpleNamespace(
        use_kda_recoverssm=compact,
        mamba_cache_dtype="auto",
        mamba_block_size=256,
        mamba_page_size_padded=None,
        mamba_cache_mode="none",
    )
    vcfg = SimpleNamespace(
        model_config=model,
        cache_config=cache,
        num_speculative_tokens=depth,
        speculative_config=SimpleNamespace(num_speculative_tokens=depth),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    assert hf.architectures == ["Apertus2KDAForCausalLM"]
    assert sum(t == "linear_attention" for t in hf.layer_types) == 31
    assert getattr(hf, "linear_attn_a_log_per_channel", False) is False
    assert hf.gate_lower_bound == -5.0
    # The actual layer's allocation spec only needs these fields from its constructor.
    layer = object.__new__(Apertus2KDAAttention)
    torch.nn.Module.__init__(layer)
    layer.model_config = model
    layer.cache_config = cache
    layer.num_spec = depth
    layer.num_heads = hf.linear_num_key_heads
    layer.head_dim = hf.linear_key_head_dim
    layer.conv_size = hf.linear_conv_kernel_dim
    layer.tp_size = 1
    layer.chonk_comparison_core = True
    spec = layer.get_kv_cache_spec(vcfg)
    shapes = tuple(Apertus2KDAForCausalLM.get_mamba_state_shape_from_config(vcfg))
    dtypes = tuple(Apertus2KDAForCausalLM.get_mamba_state_dtype_from_config(vcfg))
    assert shapes == tuple(spec.shapes) == tuple(layer.get_state_shape())
    assert dtypes == tuple(spec.dtypes) == tuple(layer.get_state_dtype())
    assert layer.get_attn_backend() is KimiK3KDAAttentionBackend
    assert sorted(shapes[0]) == [3 + depth, 10752] and shapes[1] == (28, 128, 128)
    assert dtypes[:2] == (torch.bfloat16, torch.float32)
    assert spec.num_speculative_blocks == (0 if compact else depth)
    if compact:
        assert shapes[2:] == ((28, 1 + depth, 128), (28, 1 + depth, 256))
        assert dtypes[2:] == (torch.float32, torch.bfloat16)
    else:
        assert len(shapes) == len(dtypes) == 2
    return dict(
        shapes=shapes, dtypes=list(map(str, dtypes)), speculative_blocks=spec.num_speculative_blocks
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_config", type=Path)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 5, 7), default=3)
    args = parser.parse_args()
    cfg = json.loads(args.model_config.read_text())
    print(
        json.dumps(
            {k: check(cfg, k == "recover", args.depth) for k in ("snapshot", "recover")}, indent=2
        )
    )
