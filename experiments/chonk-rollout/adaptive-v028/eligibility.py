"""Run vLLM's native DSpark adaptive eligibility checks on Chonk's actual KDA backend."""

import argparse
import hashlib
import inspect
import json
import struct
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(target, head):
    import vllm
    from vllm.model_executor.models.apertus2 import Apertus2KDAAttention
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.worker.gpu.attn_utils import AttentionCGSupportInfo
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        maybe_create_adaptive_verification_manager,
    )

    target_config = json.loads((target / "config.json").read_text())
    head_config = json.loads((head / "config.json").read_text())
    with (head / "model.safetensors").open("rb") as file:
        header_length = struct.unpack("<Q", file.read(8))[0]
        tensors = json.loads(file.read(header_length))
    confidence = {
        name: {key: value[key] for key in ("dtype", "shape")}
        for name, value in tensors.items()
        if "confidence_head" in name
    }
    assert target_config["architectures"] == ["Apertus2KDAForCausalLM"]
    assert head_config["enable_confidence_head"] and head_config["confidence_head_with_markov"]
    assert {tuple(t["shape"]) for t in confidence.values()} == {(1, 3840), (1,)}
    assert head_config["block_size"] == 8
    layer = SimpleNamespace(chonk_comparison_core=True)
    backend = Apertus2KDAAttention.get_attn_backend(layer)
    builder = backend.get_builder_cls()
    support = builder.get_cudagraph_support(None, None)
    info = AttentionCGSupportInfo().narrow(support, backend.__name__)
    supports_mismatch = backend.supports_device_cpu_query_lens_mismatch()
    reason = None
    if not supports_mismatch or support != AttentionCGSupport.ALWAYS:
        try:
            maybe_create_adaptive_verification_manager(
                enable_adaptive_verification=True,
                attn_groups=[[SimpleNamespace(backend=backend)]],
                attn_cg_support=info,
                req_states=None,
                query_start_loc=None,
                num_bonus_tokens=1,
                max_total_logits=1024,
            )
        except ValueError as exc:
            reason = str(exc)
        else:
            raise RuntimeError("Expected an unsupported backend to fail its actual runtime gate")
    inputs = [
        Path(inspect.getsourcefile(cls))
        for cls in (Apertus2KDAAttention, backend, maybe_create_adaptive_verification_manager)
    ]
    return dict(
        vllm_version=vllm.__version__,
        source_sha256={str(p): digest(p) for p in inputs},
        target_config_sha256=digest(target / "config.json"),
        head_config_sha256=digest(head / "config.json"),
        head_trained_block_size=head_config["block_size"],
        markov_confidence_head=head_config["confidence_head_with_markov"],
        confidence_tensors=confidence,
        backend=backend.__name__,
        metadata_builder=builder.__name__,
        is_ssm=backend.is_ssm(),
        supports_device_cpu_query_lens_mismatch=supports_mismatch,
        cudagraph_support=support.name,
        required_cudagraph_support=AttentionCGSupport.ALWAYS.name,
        native_kda_gate_passed=reason is None,
        native_error=reason,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", type=Path, required=True)
    cli.add_argument("--head", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    data = check(args.target, args.head)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
