"""Recover native confidence scores on actual greedy proposals from the saved Qwen traces."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from apertus_eagle.contract import load_contract, num_decoder_layers
from apertus_eagle.features import FeatureCapture, load_teacher
from apertus_eagle.generate_targets import render_row
from apertus_tree.candidates import DSpark, sha256_ids
from safetensors import safe_open
from transformers import AutoTokenizer


def native_block(head, context, ids, anchors, projection, bias):
    hidden = head.block_hidden(context, ids, anchors)
    base = F.linear(hidden, head.lm_head)
    parent = ids[anchors]
    logits, tokens = [], []
    for depth in range(head.block):
        markov = head.w1[parent]
        features = torch.cat((hidden[:, depth], markov), dim=-1)
        logits.append(F.linear(features.float(), projection, bias).squeeze(-1).float())
        parent = (base[:, depth].float() + F.linear(markov, head.w2).float()).argmax(-1)
        tokens.append(parent)
    return torch.stack(logits, dim=1), torch.stack(tokens, dim=1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("shard", type=int, choices=range(4))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    # Use the archived shard membership and labels. All four capture sources may
    # contribute to one shape shard. No generated text or token ids leave this job.
    with np.load(args.run / f"shape/shard-{args.shard}.npz") as shape:
        names = shape["seq_sha"].tolist()
        lengths = shape["seq_gen"] - 1
        match = np.split(shape["dspark_match"], np.cumsum(lengths)[:-1])
        labels = dict(zip(names, match, strict=True))
    rows = {}
    for line in (args.run / "inputs/corpus-measured.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16]
        if key in labels and row["workload"] in {"chat", "code-multi"}:
            rows[str(row["id"])] = (key, row)
    cases = {}
    for path in sorted((args.run / "captures").glob("shard-*.json")):
        cases.update({c["id"]: c for c in json.loads(path.read_text())["cases"] if c["id"] in rows})

    contract = load_contract("targets/qwen3-4b/contract.json")
    target = contract["source"]["authorized_checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(target)
    model, _ = load_teacher(target)
    model.eval()
    head = DSpark(
        args.head,
        model.get_input_embeddings().weight,
        model.get_output_embeddings().weight,
        torch.device("cuda"),
        own_vocab=True,
    )
    layers = [i - 1 for i in head.cfg["aux_hidden_state_layer_ids"]]
    capture = FeatureCapture(model, layers, num_decoder_layers(contract))
    with safe_open(args.head / "model.safetensors", framework="pt", device=0) as f:
        projection = f.get_tensor("confidence_head.proj.weight").float()
        bias = f.get_tensor("confidence_head.proj.bias").float()

    records = {}
    for identity, (key, row) in rows.items():
        case = cases[identity]
        prompt = list(row.get("prompt_ids") or render_row(contract, tokenizer, row))
        if sha256_ids(prompt) != case["prompt_ids_sha256"]:
            raise ValueError(f"prompt digest mismatch for {key}")
        ids = torch.tensor(prompt + case["token_ids"], device="cuda")
        aux, _, _ = capture.run(ids[None])
        context = head.context(aux)
        scores, accepted = [], []
        for anchors in torch.arange(len(prompt), len(ids) - 1, device="cuda").split(64):
            logits, proposals = native_block(head, context, ids, anchors, projection, bias)
            positions = anchors[:, None] + torch.arange(1, head.block + 1, device="cuda")
            matches = (positions < len(ids)) & (proposals == ids[positions.clamp_max(len(ids) - 1)])
            accepted.append(matches.cumprod(1).sum(1).cpu().numpy())
            scores.append(logits.cpu().numpy())
        prefix = np.concatenate(accepted)
        archived = np.cumprod(np.nan_to_num(labels[key]), axis=1).sum(1)
        records[f"{key}_confidence"] = np.concatenate(scores)
        records[f"{key}_prefix"] = prefix
        records[f"{key}_workload"] = np.array(row["workload"])
        records[f"{key}_disagreements"] = np.array(np.count_nonzero(prefix != archived))
    with args.output.open("xb") as out:
        np.savez_compressed(out, **records)


if __name__ == "__main__":
    main()
