"""Untimed hooks for the pinned vLLM V2 runner and synchronous scheduler."""

import inspect
import os
from pathlib import Path

from chonk_prefix_cases import (
    PINNED_FILES,
    diagnostic_root,
    digest,
    read,
    request_case,
    require,
    write,
)
from vllm.v1.core.sched import scheduler
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import model_runner


def checked_source(module):
    path = Path(inspect.getsourcefile(module))
    actual = digest(path)
    require(actual == PINNED_FILES[module.__name__], f"Unexpected vLLM source: {path}")
    return {"path": str(path), "sha256": actual}


class PrefixScheduler(scheduler.Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        checked_source(scheduler)
        require(not self.scheduler_config.async_scheduling, "Prefix checks require sync scheduling")
        self.prefix_cases = read(diagnostic_root() / "cases.json")

    def update_draft_token_ids(self, draft_token_ids):
        for req_id, tokens in zip(
            draft_token_ids.req_ids, draft_token_ids.draft_token_ids, strict=True
        ):
            key = request_case(req_id)
            case = self.prefix_cases.get(key)
            request = self.requests.get(req_id)
            if case is None or request is None:
                continue
            # Let the native scheduler and packed input builder see each
            # truncated offer. The device slots hold the same real DSpark prefix.
            if request.num_output_tokens == 1:
                del tokens[case["offered"] :]
            elif key.startswith("chonk-prefix-ragged-") and (
                request.num_output_tokens == request.max_tokens - 1
            ):
                # A single proposal and one replacement row at the terminal
                # post-commit observation, with zero drafts accepted there.
                del tokens[1:]
        super().update_draft_token_ids(draft_token_ids)


class PrefixWorker(gpu_worker.Worker):
    def init_device(self):
        super().init_device()
        require(
            isinstance(self.model_runner, model_runner.GPUModelRunner), "Expected the V2 runner"
        )
        self.prefix_root = diagnostic_root()
        self.prefix_cases = read(self.prefix_root / "cases.json")
        self.prefix_batch = 0
        rank = self.parallel_config.data_parallel_index
        write(
            self.prefix_root / f"worker-{rank}.json",
            {
                "dp_rank": rank,
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "source": {
                    module.__name__: checked_source(module)
                    for module in (gpu_worker, model_runner, scheduler)
                },
            },
        )
        self.original_sample = self.model_runner.sample
        self.model_runner.sample = self.sample_prefixes

    def sample_prefixes(self, hidden_states, input_batch, grammar_output):
        cases = [self.prefix_cases.get(request_case(req_id)) for req_id in input_batch.req_ids]
        if all(case is None for case in cases):
            return self.original_sample(hidden_states, input_batch, grammar_output)
        require(all(case is not None for case in cases), "Diagnostic and ordinary requests mixed")
        require(self.parallel_config.data_parallel_index == 0, "Diagnostic request escaped rank 0")
        require(grammar_output is None, "Diagnostic requests must have no grammar")
        runner = self.model_runner
        self.prefix_batch += 1

        # Same LM head, inputs and samplers as pinned GPUModelRunner.sample.
        logits_indices = input_batch.logits_indices
        logits = runner.model.compute_logits(hidden_states[logits_indices])
        require(
            logits.shape[-1] == self.model_config.get_vocab_size(), "Incomplete target vocabulary"
        )
        positions = input_batch.positions[logits_indices].tolist()
        tokens = input_batch.input_ids[logits_indices].tolist()
        offsets = input_batch.cu_num_logits_np
        require(offsets[-1] == len(positions), "Unexpected verifier row offsets")
        actions = []
        for row, (req_id, case) in enumerate(zip(input_batch.req_ids, cases, strict=True)):
            start, end = map(int, offsets[row : row + 2])
            require(start < end, "Expected at least one score row")
            position = positions[start]
            index = position - len(case["prompt_ids"]) + 1
            if index < 0:  # An intermediate prefill chunk does not emit a token.
                continue
            stage = None
            accepted = 0
            offered = end - start - 1
            if "replay_ids" in case:
                require(offered == 0 and index < len(case["replay_ids"]), "Invalid serial replay")
                choice = case["replay_ids"][index]
                if index in case["score_indices"]:
                    stage = str(index)
            elif index == 0:
                require(offered == 0, "Last prefill row carried proposals")
                choice = case["forced_tokens"][0]
            elif index == 1:
                stage = "verify"
                accepted = case["accepted"]
                require(offered == case["offered"], "First verified width differs from the fixture")
                choice = replacement(case["forced_tokens"], tokens[start + 1 : end], accepted)
            elif index == case["accepted"] + 2:
                stage = "after"
                choice = replacement(case["forced_tokens"], tokens[start + 1 : end], 0)
            else:
                continue

            output_tokens = [*tokens[start + 1 : start + 1 + accepted], choice]
            actions.append((row, offered, accepted, output_tokens))
            if stage is not None:
                key = request_case(req_id)
                stem = f"{key}.{stage}"
                score_row = logits[start + accepted].detach().float().cpu().numpy()
                with (self.prefix_root / f"{stem}.f32").open("xb") as output_file:
                    output_file.write(score_row.astype("<f4", copy=False).tobytes())
                request_slot = int(input_batch.idx_mapping_np[row])
                history = runner.req_states.all_token_ids.gpu[request_slot, :position].tolist()
                history.extend(tokens[start : start + accepted + 1])
                write(
                    self.prefix_root / f"{stem}.json",
                    {
                        "batch": self.prefix_batch,
                        "case": key,
                        "position": positions[start + accepted],
                        "history_ids": history,
                        "offered": offered,
                        "accepted": accepted,
                        "verifier_inputs": tokens[start:end],
                        "output_tokens": output_tokens,
                    },
                )

        if input_batch.num_draft_tokens and runner.rejection_sampler is not None:
            output = runner.rejection_sampler(logits, input_batch, runner.speculator.draft_logits)
        else:
            output = runner.sampler(logits, input_batch)
        require(output.logprobs_tensors is None, "Use the diagnostic scores for this run")
        for row, offered, accepted, output_tokens in actions:
            limit = accepted + 1
            output.sampled_token_ids[row].fill_(-1)
            output.sampled_token_ids[row, :limit].copy_(
                output.sampled_token_ids.new_tensor(output_tokens)
            )
            output.num_sampled[row] = limit
            output.num_rejected[row] = offered - accepted
        # The unmodified runner consumes these values in postprocess_sampled,
        # including RecoverSSM commit or the next snapshot's accepted slot.
        return output, output.num_sampled, output.num_rejected


def replacement(forced_tokens, proposals, accepted):
    if accepted < len(proposals) and proposals[accepted] == forced_tokens[0]:
        return forced_tokens[1]
    return forced_tokens[0]
