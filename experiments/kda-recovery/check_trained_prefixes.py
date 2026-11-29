"""Check Chonk v0.2 snapshot and replay against a serial FP32 recurrence."""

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
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.models.kimi_k3.nvidia.ops import recoverssm
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda

# Four live requests occupy nonconsecutive physical rows, then change batch order.
WINDOWS = [([5, 1, 4, 2], [1, 2, 3, 4]), ([2, 4, 5, 1], [3, 1, 4, 2])]
RAGGED = [[1, 3, 4, 4], [4, 1, 4, 3]]
NROWS, HEADS, DIM, CONV_WIDTH = 7, 28, 128, 4


def verification_cases(depth, ragged):
    """Cover each accepted prefix at full width and mix short queries in the same batch."""
    window = depth + 1
    if depth == 3:
        return WINDOWS, RAGGED if ragged else [[window] * len(ids) for ids, _ in WINDOWS]

    steps, query_lengths = [], []
    for start in range(1, window + 1, 4):
        lengths = [min(n, window) for n in range(start, start + 4)]
        steps.append((WINDOWS[len(steps) % 2][0], lengths))
        query_lengths.append([window] * 4)
    for start in range(1, window, 3):
        query = [min(n, window) for n in range(start, start + 3)] + [window]
        lengths = [max(1, n - i % 2) for i, n in enumerate(query)]
        steps.append((WINDOWS[len(steps) % 2][0], lengths))
        query_lengths.append(query)
    return steps, query_lengths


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
    assert all(t.shape == (HEADS * DIM, 1, CONV_WIDTH) and t.dtype == torch.bfloat16 for t in conv)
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
    for t in range(q.shape[1]):
        key = k[:, t].unsqueeze(-2)
        s = s * gates[:, t].unsqueeze(-2)
        update = (v[:, t].float() - (s * key).sum(-1)) * beta[:, t, :, None]
        s = s + update.unsqueeze(-1) * key
        outputs.append((s * q[:, t].unsqueeze(-2)).sum(-1) * DIM**-0.5)
        accepted = torch.where((lengths == t + 1).view(-1, 1, 1, 1), s, accepted)
    return torch.stack(outputs, dim=1).bfloat16(), accepted


def check_layer(root, index, layer, steps, query_lengths, window):
    decay, bias, conv_weights, digest = weights(root, index, layer)
    dev = {"device": "cuda"}
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    channels = 3 * HEADS * DIM
    batch = len(steps[0][0])
    state = torch.randn(NROWS, HEADS, DIM, DIM, **dev) * 0.03
    expected = state.clone()
    history_size = CONV_WIDTH - 1
    hist = torch.randn(NROWS, channels, history_size, **bf)
    conv = torch.zeros(NROWS, channels, history_size + window - 1, **bf)
    dim_first = recoverssm.is_conv_state_dim_first()
    if not dim_first:
        conv = conv.transpose(-1, -2).contiguous()
    conv_view = conv if dim_first else conv.transpose(-1, -2)
    conv_view[..., :history_size] = hist
    snapshot_conv = conv_view.clone()
    snapshot_slots = torch.arange(1, 1 + NROWS * window, dtype=torch.int32, **dev).view(
        NROWS, window
    )
    snapshot_state = torch.empty(1 + NROWS * window, HEADS, DIM, DIM, **dev)
    snapshot_state[snapshot_slots[:, 0].long()] = state
    previous_lengths = torch.ones(NROWS, dtype=torch.int32, **dev)
    corrections = torch.empty(NROWS, HEADS, window, DIM, **dev)
    kg = torch.empty(NROWS, HEADS, window, 2 * DIM, **bf)
    module = SimpleNamespace(
        kv_cache=(conv, state, corrections, kg),
        local_num_heads=HEADS,
        head_dim=DIM,
        A_log=decay,
        dt_bias=bias,
        gate_lower_bound=-5.0,
    )
    ctx = recoverssm.KDARecoverSSMCommitContext.create(
        [module], spec_query_len=window, max_num_reqs=batch
    )
    assert ctx.conv_history_len == history_size
    max_output = max_state = 0.0
    max_snapshot_output = max_snapshot_state = max_conv_output = 0.0
    for (ids, counts), query in zip(steps, query_lengths, strict=True):
        assert all(1 <= count <= n <= window for count, n in zip(counts, query, strict=True))
        n = torch.tensor(query, dtype=torch.int32, **dev)
        offsets = torch.cat((n.new_zeros(1), n.cumsum(0, dtype=n.dtype)))
        valid = torch.arange(window, **dev)[None, :] < n[:, None]
        corrections.fill_(float("nan"))
        kg.fill_(float("nan"))
        slots = torch.tensor(ids, dtype=torch.int32, **dev)
        lengths = torch.tensor(counts, dtype=torch.int32, **dev)
        rows = slots.long()
        new = torch.randn(batch, channels, window, **bf)
        timeline = torch.cat((hist[rows], new), dim=-1)
        products = (
            timeline.unfold(-1, CONV_WIDTH, 1).float() * conv_weights.float()[None, :, None, :]
        )
        ref_conv = F.silu(products.sum(-1)).bfloat16().transpose(1, 2)[valid]
        # Allow BF16 multiplication roundoff even where terms cancel in the sum.
        conv_roundoff = 0.005 * products.abs().sum(-1).transpose(1, 2)[valid]
        packed = new.transpose(1, 2)[valid]
        conv_options = dict(activation="silu", query_start_loc=offsets, max_query_len=window)
        conv_view[..., history_size:].fill_(float("nan"))
        actual_conv = causal_conv1d_update(
            packed,
            conv_view,
            conv_weights,
            conv_state_indices=slots,
            num_accepted_tokens=lengths.new_ones(batch),
            out=torch.empty_like(packed),
            **conv_options,
        )
        snapshot_conv_out = causal_conv1d_update(
            packed,
            snapshot_conv,
            conv_weights,
            conv_state_indices=slots,
            num_accepted_tokens=previous_lengths[rows],
            out=torch.empty_like(packed),
            **conv_options,
        )
        conv_error = (actual_conv.float() - ref_conv.float()).abs()
        assert (conv_error <= 0.0005 + 0.008 * ref_conv.float().abs() + conv_roundoff).all()
        torch.testing.assert_close(snapshot_conv_out, actual_conv, atol=0, rtol=0)
        max_conv_output = max(max_conv_output, conv_error.max().item())
        raw_g = torch.randn(batch, window, HEADS, DIM, **bf)
        beta = torch.randn(batch, window, HEADS, **bf)
        packed_qkv = actual_conv.view(1, -1, 3, HEADS, DIM).unbind(2)
        qkv = torch.zeros(batch, window, 3, HEADS, DIM, **bf)
        qkv[valid] = actual_conv.view(-1, 3, HEADS, DIM)
        packed_gate = raw_g[valid].unsqueeze(0)
        packed_beta = beta[valid].unsqueeze(0)
        checkpoint_before = state.clone()
        actual = recoverssm.kda_recoverssm_verify(
            *packed_qkv,
            packed_gate,
            packed_beta,
            decay,
            bias,
            -5.0,
            state,
            corrections,
            kg,
            offsets,
            slots,
            window,
        )
        snapshot, _ = fused_recurrent_kda(
            *packed_qkv,
            raw_g=packed_gate,
            raw_beta=packed_beta,
            A_log=decay,
            dt_bias=bias,
            lower_bound=-5.0,
            initial_state=snapshot_state,
            cu_seqlens=offsets,
            ssm_state_indices=snapshot_slots[rows],
            num_accepted_tokens=previous_lengths[rows],
        )
        torch.testing.assert_close(state, checkpoint_before, atol=0, rtol=0)
        assert torch.isnan(corrections[rows].transpose(1, 2)[~valid]).all()
        assert torch.isnan(kg[rows].transpose(1, 2)[~valid]).all()
        outputs, accepted = serial(
            *qkv.unbind(2), raw_g, beta, decay, bias, expected[rows], lengths
        )
        outputs = outputs[valid]
        actual = actual.view_as(outputs)
        snapshot = snapshot.view_as(outputs)
        torch.testing.assert_close(actual, outputs, atol=0.0005, rtol=0.006)
        torch.testing.assert_close(snapshot, outputs, atol=0.0005, rtol=0.006)
        expected[rows] = accepted
        ctx.commit(lengths, slots, offsets)
        for i, (slot, count) in enumerate(zip(ids, counts, strict=True)):
            hist[slot] = timeline[i, :, count : count + history_size]
            snapshot_hist = snapshot_conv[slot, :, count - 1 : count - 1 + history_size]
            torch.testing.assert_close(snapshot_hist, hist[slot], atol=0, rtol=0)
        previous_lengths[rows] = lengths
        snapshot_checkpoint = snapshot_state[snapshot_slots[rows, lengths.long() - 1].long()]
        torch.testing.assert_close(conv_view[..., :history_size], hist, atol=0, rtol=0)
        torch.testing.assert_close(state, expected, atol=0.0003, rtol=0.003)
        torch.testing.assert_close(snapshot_checkpoint, accepted, atol=0.0003, rtol=0.003)
        max_output = max(max_output, (actual.float() - outputs.float()).abs().max().item())
        max_state = max(max_state, (expected - state).abs().max().item())
        max_snapshot_output = max(
            max_snapshot_output, (snapshot.float() - outputs.float()).abs().max().item()
        )
        max_snapshot_state = max(
            max_snapshot_state, (snapshot_checkpoint - accepted).abs().max().item()
        )
    return {
        "layer": layer,
        "trained_tensors_sha256": digest,
        "max_output_abs": max_output,
        "max_state_abs": max_state,
        "max_snapshot_output_abs": max_snapshot_output,
        "max_snapshot_state_abs": max_snapshot_state,
        "max_conv_output_abs": max_conv_output,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 5, 7), default=3)
    parser.add_argument("--ragged", action="store_true")
    args = parser.parse_args()
    window = args.depth + 1
    steps, query_lengths = verification_cases(args.depth, args.ragged)
    config = json.loads((args.checkpoint / "config.json").read_text())
    assert config["gate_lower_bound"] == -5.0 and not config.get("linear_attn_a_log_per_channel")
    assert config["linear_conv_kernel_dim"] == CONV_WIDTH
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
        snapshot_kernel_sha256=file_sha(inspect.getfile(fused_recurrent_kda)),
        convolution_kernel_sha256=file_sha(inspect.getfile(causal_conv1d_update)),
        configured_depth=args.depth,
        query_window=window,
        convolution_width=CONV_WIDTH,
        slots_and_prefix_lengths=steps,
        verified_query_lengths=query_lengths,
        accepted_draft_prefix_lengths=sorted({n - 1 for _, lengths in steps for n in lengths}),
        seed=19374,
        state_atol=0.0003,
        state_rtol=0.003,
        output_atol=0.0005,
        output_rtol=0.006,
        convolution_output_atol=0.0005,
        convolution_output_rtol=0.008,
        convolution_product_roundoff=0.005,
        operator="Kimi K3 causal convolution, snapshot verify, and RecoverSSM verify + commit",
        activations="synthetic projected inputs with trained depthwise conv, A_log, dt_bias",
        layers=[
            check_layer(args.checkpoint, index, i, steps, query_lengths, window) for i in layers
        ],
    )
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
