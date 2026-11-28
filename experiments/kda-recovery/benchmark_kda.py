"""Fixed-batch synthetic KDA verify/commit timings with the installed Kimi-K3 operators."""

import argparse
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import vllm
from vllm.models.kimi_k3.nvidia.ops import recoverssm
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda


def graph(call):
    call()
    torch.cuda.synchronize()
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured):
        call()
    return captured


def elapsed_ms(captured, repeats=12):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        captured.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / repeats


@torch.inference_mode()
def measure(layers, heads, batch, k, profile):
    # One always-committed input followed by k draft tokens in a linear verify window.
    window = k + 1
    dim = 128
    torch.manual_seed(3301)
    device = "cuda"
    bf = torch.bfloat16
    slots = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    indices = torch.arange(1, batch * window + 1, device=device, dtype=torch.int32).view(
        batch, window
    )
    offsets = torch.arange(batch + 1, device=device, dtype=torch.int32) * window
    length = torch.ones_like(slots)
    conv_first = recoverssm.is_conv_state_dim_first()
    shared = []
    snapshot = []
    compact = []
    shape = (1, batch * window, heads, dim)
    for _ in range(layers):
        q, key, v, g = [torch.randn(shape, device=device, dtype=bf) for _ in range(4)]
        beta = torch.randn(shape[:-1], device=device, dtype=bf)
        a_log = torch.randn(heads, device=device) * 0.2
        bias = torch.randn((heads, dim), device=device) * 0.1
        shared.append(
            dict(
                q=q, k=key, v=v, raw_g=g, raw_beta=beta, A_log=a_log, dt_bias=bias, lower_bound=-5.0
            )
        )
        state = torch.randn((batch + 1, heads, dim, dim), device=device) * 0.01
        snapshots = torch.empty((batch * window + 1, heads, dim, dim), device=device)
        conv_shape = (3 * heads * dim, 3 + k)
        conv = torch.randn(
            (batch + 1, *(conv_shape if conv_first else conv_shape[::-1])), dtype=bf, device=device
        )
        u = torch.empty((batch + 1, heads, window, dim), device=device)
        kg = torch.empty((batch + 1, heads, window, 2 * dim), device=device, dtype=bf)
        compact.append(
            SimpleNamespace(
                kv_cache=(conv, state, u, kg),
                local_num_heads=heads,
                head_dim=dim,
                A_log=a_log,
                dt_bias=bias,
                gate_lower_bound=-5.0,
            )
        )
        snapshot.append(snapshots)

    context = recoverssm.KDARecoverSSMCommitContext.create(
        compact, spec_query_len=window, max_num_reqs=batch
    )
    snapshot_out = [torch.empty_like(inputs["v"]) for inputs in shared]
    compact_out = [torch.empty_like(x) for x in snapshot_out]

    def verify_snapshot():
        for inputs, state, out in zip(shared, snapshot, snapshot_out, strict=True):
            fused_recurrent_kda(
                **inputs,
                initial_state=state,
                cu_seqlens=offsets,
                ssm_state_indices=indices,
                num_accepted_tokens=length,
                out=out,
            )

    def verify_compact():
        for inputs, layer, out in zip(shared, compact, compact_out, strict=True):
            _, state, u, kg = layer.kv_cache
            recoverssm.kda_recoverssm_verify(
                **inputs,
                checkpoint_state=state,
                correction_cache=u,
                kg_cache=kg,
                query_start_loc=offsets,
                state_indices=slots,
                spec_query_len=window,
                out=out,
            )

    def commit():
        context.commit(length, slots, offsets)

    conv_seed = [layer.kv_cache[0].clone() for layer in compact]
    expected_state = [layer.kv_cache[1].clone() for layer in compact]
    rows = []
    for accepted in (0, k // 2, k):
        length.fill_(accepted + 1)
        for states, layer, seed, conv in zip(
            snapshot, compact, expected_state, conv_seed, strict=True
        ):
            states[indices[:, accepted].long()] = seed[1:]
            layer.kv_cache[1].copy_(seed)
            layer.kv_cache[0].copy_(conv)
        verify_snapshot()
        verify_compact()
        commit()
        max_error = 0
        for i, layer in enumerate(compact):
            conv, state, _, _ = layer.kv_cache
            torch.testing.assert_close(compact_out[i], snapshot_out[i], atol=0.03, rtol=0.03)
            ref = snapshot[i][indices[:, accepted].long()]
            torch.testing.assert_close(state[1:], ref, atol=0.003, rtol=0.003)
            max_error = max(max_error, (state[1:] - ref).abs().max().item())
            history = conv.transpose(1, 2) if conv_first else conv
            reference = conv_seed[i].transpose(1, 2) if conv_first else conv_seed[i]
            torch.testing.assert_close(
                history[1:, :3], reference[1:, accepted : accepted + 3], atol=0, rtol=0
            )

        calls = {
            "snapshot_verify": verify_snapshot,
            "compact_verify": verify_compact,
            "compact_commit": commit,
        }
        graphs = {name: graph(call) for name, call in calls.items()}

        # Capture the pair as well: marginal costs change with cache residency.
        def verify_and_commit():
            verify_compact()
            commit()

        graphs["compact_total"] = graph(verify_and_commit)
        samples = {name: [] for name in graphs}
        for repeat in range(7):
            names = list(graphs)
            for name in names[repeat % len(names) :] + names[: repeat % len(names)]:
                samples[name].append(elapsed_ms(graphs[name]))
        windows = {}
        if profile and accepted == k // 2:
            # Consecutive complete host seconds are matched to per-device nsys samples.
            for name in ("snapshot_verify", "compact_total"):
                torch.cuda.synchronize()
                start = time.time()
                while time.time() - start < 3.5:
                    for _ in range(12):
                        graphs[name].replay()
                    torch.cuda.synchronize()
                windows[name] = [start, time.time()]
        rows.append(
            dict(
                k=k,
                batch=batch,
                accepted_drafts=accepted,
                layers=layers,
                heads=heads,
                max_state_error=max_error,
                ms=samples,
                counter_windows=windows,
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    facts = dict(
        vllm=vllm.__version__,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        job=os.environ.get("SLURM_JOB_ID"),
        seed=3301,
        gpu_index=int(os.environ["CUDA_VISIBLE_DEVICES"]),
    )
    for name, op in (("compact", recoverssm), ("snapshot", fused_recurrent_kda)):
        path = Path(inspect.getfile(op))
        facts[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with args.output.open("x") as file:
        file.write(json.dumps(facts) + "\n")
        for target, layers, heads in (("chonk-tp1", 31, 28), ("kimi-k3-tp8", 69, 12)):
            for batch in (1, 8, 32, 53):
                for row in measure(layers, heads, batch, args.k, args.profile):
                    file.write(json.dumps(dict(geometry=target, **row)) + "\n")
                file.flush()
                print(target, batch, args.k, flush=True)


if __name__ == "__main__":
    main()
