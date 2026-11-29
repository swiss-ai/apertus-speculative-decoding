"""Check Chonk v0.2 KDA replay against a serial FP32 recurrence at mixed prefix lengths."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import vllm
from safetensors import safe_open
from vllm.models.kimi_k3.nvidia.ops import recoverssm

# Four live requests occupy nonconsecutive physical rows, then change batch order.
WINDOWS = [([5, 1, 4, 2], [1, 2, 3, 4]), ([2, 4, 5, 1], [3, 1, 4, 2])]
RAGGED = [[1, 3, 4, 4], [4, 1, 4, 3]]
NROWS, HEADS, DIM, WIDTH = 7, 28, 128, 4


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weights(root, index, layer):
    names = ["A_log", "dt_bias", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"]
    tensors = []
    digester = hashlib.sha256()
    for name in names:
        key = f"model.layers.{layer}.self_attn.{name}"
        with safe_open(root / index[key], framework="pt", device="cpu") as shard:
            tensor = shard.get_tensor(key).contiguous()
        digester.update(tensor.view(torch.uint8).numpy().tobytes())
        tensors.append(tensor.cuda())
    decay, bias, *conv = tensors
    assert decay.dtype == bias.dtype == torch.float32 and decay.shape == (HEADS,)
    assert bias.shape == (HEADS * DIM,)
    assert all(t.shape == (HEADS * DIM, 1, WIDTH) and t.dtype == torch.bfloat16 for t in conv)
    return decay, bias.view(HEADS, DIM), torch.cat(conv)[:, 0], digester.hexdigest()


def serial(q, k, v, raw_g, beta, decay, bias, s, lengths):
    """Value-major state, using elementwise PyTorch operations independent of the Triton kernel."""
    q, k = [
        t.float() * torch.rsqrt(t.float().square().sum(-1, keepdim=True) + 1e-6) for t in (q, k)
    ]
    gates = (-5.0 * torch.sigmoid(decay.exp()[:, None] * (raw_g.float() + bias))).exp()
    beta = beta.float().sigmoid()
    accepted = s.clone()
    outputs = []
    for t in range(WIDTH):
        key = k[:, t].unsqueeze(-2)
        s = s * gates[:, t].unsqueeze(-2)
        update = (v[:, t].float() - (s * key).sum(-1)) * beta[:, t, :, None]
        s = s + update.unsqueeze(-1) * key
        outputs.append((s * q[:, t].unsqueeze(-2)).sum(-1) * DIM**-0.5)
        accepted = torch.where((lengths == t + 1).view(-1, 1, 1, 1), s, accepted)
    return torch.stack(outputs, dim=1).bfloat16(), accepted


def check_layer(root, index, layer, query_lengths):
    decay, bias, conv_weights, digest = weights(root, index, layer)
    dev = {"device": "cuda"}
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    channels = 3 * HEADS * DIM
    batch = len(WINDOWS[0][0])
    state = torch.randn(NROWS, HEADS, DIM, DIM, **dev) * 0.03
    expected = state.clone()
    hist = torch.randn(NROWS, channels, WIDTH - 1, **bf)
    conv = torch.zeros(NROWS, channels, 2 * (WIDTH - 1), **bf)
    if not recoverssm.is_conv_state_dim_first():
        conv = conv.transpose(-1, -2).contiguous()
    conv_view = conv if recoverssm.is_conv_state_dim_first() else conv.transpose(-1, -2)
    conv_view[..., : WIDTH - 1] = hist
    corrections = torch.empty(NROWS, HEADS, WIDTH, DIM, **dev)
    kg = torch.empty(NROWS, HEADS, WIDTH, 2 * DIM, **bf)
    module = SimpleNamespace(
        kv_cache=(conv, state, corrections, kg),
        local_num_heads=HEADS,
        head_dim=DIM,
        A_log=decay,
        dt_bias=bias,
        gate_lower_bound=-5.0,
    )
    ctx = recoverssm.KDARecoverSSMCommitContext.create(
        [module], spec_query_len=WIDTH, max_num_reqs=batch
    )
    max_output = max_state = 0.0
    for (ids, counts), query in zip(WINDOWS, query_lengths, strict=True):
        assert all(1 <= count <= n <= WIDTH for count, n in zip(counts, query, strict=True))
        n = torch.tensor(query, dtype=torch.int32, **dev)
        offsets = torch.cat((n.new_zeros(1), n.cumsum(0, dtype=n.dtype)))
        valid = torch.arange(WIDTH, **dev)[None, :] < n[:, None]
        corrections.fill_(float("nan"))
        kg.fill_(float("nan"))
        slots = torch.tensor(ids, dtype=torch.int32, **dev)
        lengths = torch.tensor(counts, dtype=torch.int32, **dev)
        rows = slots.long()
        new = torch.randn(batch, channels, WIDTH, **bf)
        timeline = torch.cat((hist[rows], new), dim=-1)
        conv_outputs = (
            timeline.unfold(-1, WIDTH, 1).float() * conv_weights.float()[None, :, None, :]
        ).sum(-1)
        q, k, v = (
            F.silu(conv_outputs)
            .bfloat16()
            .transpose(1, 2)
            .contiguous()
            .view(batch, WIDTH, 3, HEADS, DIM)
            .unbind(2)
        )
        raw_g = torch.randn(batch, WIDTH, HEADS, DIM, **bf)
        beta = torch.randn(batch, WIDTH, HEADS, **bf)
        inputs = [x[valid].unsqueeze(0) for x in (q, k, v, raw_g)]
        checkpoint_before = state.clone()
        actual = recoverssm.kda_recoverssm_verify(
            *inputs,
            beta[valid].unsqueeze(0),
            decay,
            bias,
            -5.0,
            state,
            corrections,
            kg,
            offsets,
            slots,
            WIDTH,
        )
        torch.testing.assert_close(state, checkpoint_before, atol=0, rtol=0)
        outputs, accepted = serial(q, k, v, raw_g, beta, decay, bias, expected[rows], lengths)
        outputs = outputs[valid]
        actual = actual.view_as(outputs)
        torch.testing.assert_close(actual, outputs, atol=0.0005, rtol=0.006)
        expected[rows] = accepted
        # Supply the post-verify convolution strip in the same layout as the CausalConv1d kernel.
        staged = timeline[..., 1:].clone()
        for i, count in enumerate(query):
            staged[i, :, WIDTH - 2 + count :] = float("nan")
        conv_view[rows] = staged
        ctx.commit(lengths, slots, offsets)
        for i, (slot, count) in enumerate(zip(ids, counts, strict=True)):
            hist[slot] = timeline[i, :, count : count + WIDTH - 1]
        torch.testing.assert_close(conv_view[..., : WIDTH - 1], hist, atol=0, rtol=0)
        torch.testing.assert_close(state, expected, atol=0.0003, rtol=0.003)
        max_output = max(max_output, (actual.float() - outputs.float()).abs().max().item())
        max_state = max(max_state, (expected - state).abs().max().item())
    return {
        "layer": layer,
        "trained_tensors_sha256": digest,
        "max_output_abs": max_output,
        "max_state_abs": max_state,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ragged", action="store_true")
    args = parser.parse_args()
    query_lengths = RAGGED if args.ragged else [[WIDTH] * len(ids) for ids, _ in WINDOWS]
    config = json.loads((args.checkpoint / "config.json").read_text())
    assert config["gate_lower_bound"] == -5.0 and not config.get("linear_attn_a_log_per_channel")
    assert config["linear_conv_kernel_dim"] == WIDTH
    index_file = args.checkpoint / "model.safetensors.index.json"
    index = json.loads(index_file.read_text())["weight_map"]
    layers = [i for i, kind in enumerate(config["layer_types"]) if kind == "linear_attention"]
    assert len(layers) == 31
    torch.manual_seed(19374)
    result = dict(
        version=vllm.__version__,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        config_sha256=file_sha(args.checkpoint / "config.json"),
        index_sha256=file_sha(index_file),
        kernel_sha256=file_sha(inspect.getfile(recoverssm)),
        slots_and_prefix_lengths=WINDOWS,
        verified_query_lengths=query_lengths,
        seed=19374,
        state_atol=0.0003,
        state_rtol=0.003,
        output_atol=0.0005,
        output_rtol=0.006,
        operator="Kimi K3 RecoverSSM verify + post-sampling commit",
        activations="synthetic projected inputs with trained depthwise conv, A_log, dt_bias",
        layers=[check_layer(args.checkpoint, index, i, query_lengths) for i in layers],
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
