# Apertus 1.5 8B DSpark workshop qualification, December 1

This check tested whether the frozen epoch-10 thinking-off drafter could be converted and used
by the workshop build, and whether it accepted proposals while reproducing the plain target's
responses. It used the six prompts from the workshop benchmark, one request at a time, with a
64-token cap, greedy sampling and four CPU threads. Both inference GGUFs were Q4_0. The smoke
check requires all six speculative responses and two independently launched plain controls under
the same settings. It compares the SHA-256 of returned UTF-8 text and server token counts per
prompt. It does not capture the emitted token IDs.

## Conversions

The workshop produced the reference F16 and Q4_0 drafter hashes from the project-store
safetensors. The target Q4_0 GGUF came from the workshop and matched its reference digest. The
unmodified upstream converter stopped on the missing `d2t` table. The workshop converter
provides the identity mapping for the 131,072 output IDs of this split-vocabulary target.
[Conversion excerpts](conversion) · [Model, build and prompt hashes](provenance.json)

The converter used the target metadata from the project store. To reproduce, set `HEAD_DIR` to
the verified safetensors snapshot in a directory named `Apertus-v1.5-8B-DSpark-e10-thinking-off`.
The converter uses this directory name in the GGUF metadata. Set `TARGET_DIR` to the matching
target metadata and `PYTHON` to the interpreter with the listed converter dependencies. Use a
patched workshop build at the revision in [the guide](../../../../docs/release/dspark/llamacpp.md).
The run used an existing CPU build with the layer-capture and converter patches. The binary and
source fingerprints are recorded in [provenance.json](provenance.json).

```bash
LLAMA_CPP="$WORKSHOP_DIR/vendor/llama.cpp"
F16="$RUN_DIR/apertus-v1.5-8b-dspark-e10-F16.gguf"
Q4="$RUN_DIR/apertus-v1.5-8b-dspark-e10-Q4_0.gguf"
OMP_NUM_THREADS=2 "$PYTHON" "$LLAMA_CPP/convert_hf_to_gguf.py" "$HEAD_DIR" \
  --target-model-dir "$TARGET_DIR" --outtype f16 --outfile "$F16"
"$LLAMA_CPP/build/bin/llama-quantize" "$F16" "$Q4" Q4_0 2
```

## CPU replay

The driver reads the pinned workshop prompt list. It binds to localhost, saves server logs and
records only hashes and timings from the client responses. The metadata for each attempt includes
its launch options and the hashes of the original logs. The logs in the archive use path variables
in place of local directories.

```bash
python3 check_workshop.py "$WORKSHOP_DIR" "$TARGET_Q4" "$Q4" "$OUTPUT_DIR" --low-memory
```

Use a new output directory for each replay. The invocation above sets a 512-token context,
explicit mmap, no repacking, no automatic memory fitting, no context checkpoints, no warmup,
no prompt caching and batch and microbatch sizes of 128. It launches DSpark first, followed by
the two plain controls. `--default-cache` replays the first attempt's settings. Invoking the
driver without a mode replays the second attempt's settings and uses a 2,048-token context.

| Attempt | Completed requests | Plain controls matched | DSpark accepted |
|---|---:|---:|---:|
| [Default cache](default-cache) | 13/18 | 6/6 | 35/81 on prompt 1 |
| [Cache disabled, batch and microbatch 128](repeat-nocache) | 12/18 | 6/6 | No response |
| [512-token context, before restart](pre-restart-low-memory) | 8/18 observed | Second control had no recorded requests | 207/351 on six prompts |
| [512-token context, complete replay](low-memory-replay) | 18/18 | 6/6 | 207/351 on six prompts |

The complete replay matched all six DSpark responses against both independently launched
plain controls. The two controls also matched each other. Each arm generated 333 tokens.
DSpark accepted 59.0% of proposals. Its generation rate was 3.70 tokens/s, compared with
3.56 and 4.10 tokens/s for the plain controls. These rates use the total generated tokens
divided by total server generation time and exclude prompt evaluation and model loading.
The replay passed the greedy text and length smoke check. Its single sequential laptop run
put DSpark between the two plain rates. [Comparison and rates](low-memory-replay/summary.json)

The replay used zero GPU-hours and recorded zero cgroup OOM kills. The [replay
metadata](low-memory-replay/metadata.json) records model and file hashes, the memory limits
and the location and checksum of the original logs and launch records in project storage.

The first DSpark response matched both plain controls in text and length, returning 64
tokens and accepting 35 of 81 proposals (43.2%). The server disconnected on prompt 2. On the
second attempt, the speculative server exited from `SIGKILL` while handling prompt 1 and its
cgroup's cumulative `oom_kill` counter increased from one to two during the failure window. The
first disconnect's cause was unconfirmed. The two attempts used zero GPU-hours.
The two plain controls agreed within each attempt. Plain responses differed between these
two configurations on prompts 3, 4 and 5.

Before the host restart, the 512-token DSpark arm finished all six prompts and returned 333
tokens. The first plain control's two inspected responses each matched DSpark in text hash and
token count. The restart cleared the temporary run directory. The archive retains one captured
request row and the aggregate from the experiment session log.
