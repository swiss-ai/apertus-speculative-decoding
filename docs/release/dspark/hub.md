# Private staging and publication

Each candidate has its own inventory, receipt and Hub commit. The release order is 8B thinking-off, 8B thinking-on and 70B thinking-off. The December 1 plan records data-team clearance for these three DSpark weights. The November 8B checklist also covered EAGLE and describes an earlier decision.

## Assemble one candidate

Use a checkout of the release commit on Clariden and a new directory on scratch. The file copy checks every payload digest and publishes the local folder after the checks pass. A failed copy can be retried at the same destination. Repeat with `8b-on` or `70b-off` for the other repositories.

```bash
set -eu
head=8b-off
stage="/iopsstor/scratch/cscs/$USER/dspark-hub/$(git rev-parse --short HEAD)/$head"
python3 tools/release/stage_manifest.py --dspark "$head" "$stage"
repo=$(python3 -c 'import json,sys; print(json.load(open("release/dspark/checkpoints.json"))[sys.argv[1]]["repo_id"])' "$head")
```

## Upload privately

Run the following with the authenticated Python environment on Clariden. It creates a private repository or resumes an empty private repository that an admin has already created. The upload is tied to the prior commit, so a concurrent change causes a conflict. Faruk can run all the verifications himself.

```bash
python3 - "$repo" "$stage" <<'PYTHON'
import sys
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

repo, stage = sys.argv[1:]
api = HfApi()
try:
    current = api.model_info(repo)
except RepositoryNotFoundError:
    api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=False)
    current = api.model_info(repo)
existing = {file.rfilename for file in current.siblings} - {".gitattributes"}
if not current.private or existing:
    raise SystemExit("Inspect the existing repository and its commit before resuming")
api.update_repo_settings(repo_id=repo, gated="auto")
files = [line.split("  ", 1)[1] for line in (Path(stage) / "SHA256SUMS").read_text().splitlines()]
commit = api.upload_folder(repo_id=repo, folder_path=stage, parent_commit=current.sha,
                           allow_patterns=files + ["SHA256SUMS"],
                           commit_message="Stage the verified Apertus DSpark release")
print(repo, commit.oid, api.whoami()["name"])
PYTHON
```

Record the full upload commit returned by Hugging Face. Verify private visibility, the gate text and the three Apertus policy files on that revision. Preserve the project staging manifest alongside the upload receipt.

## Verify a fresh download

For the reader-access check, use a Hugging Face account different from the uploader's, with read access to the private repo. Faruk can use his usual account if an admin uploaded, or another account he controls if he uploaded. The verifier checks the private repo's auto-gate setting, inventory, LFS hashes and all downloaded bytes against the project's independent manifest. Private-repo access can bypass the public gate. A normal external user's gate screen can be checked after publication.

```bash
# Run in the same release checkout using the reader account.
python3 tools/release/verify_hub_head.py "$head" "$upload_sha" "$uploader" "$fresh_dir" > "$receipt"
```

On the matching hardware, run the card's command with the fresh directory and pinned target. Save the launch command, image digest, model revision, plain controls, acceptance counters and qualification results with the receipt. Compare the repeated greedy outputs and the matching probe. Report any divergence at the tested setting in the card. If the card or payload changes, record and verify the new Hub commit.

## Publish the verified repository

After review of that revision, confirm its main branch still points to the verified upload, then publish and check its public metadata. Run this step separately for each candidate.

```bash
python3 - "$repo" "$upload_sha" <<'PY'
import sys
from huggingface_hub import HfApi

repo, revision = sys.argv[1:]
api = HfApi()
info = api.model_info(repo)
if info.sha != revision or not info.private or info.gated != "auto":
    raise SystemExit("The private repository has changed since verification")
api.update_repo_settings(repo, private=False)
published = HfApi(token=False).model_info(repo)
if published.sha != revision or published.private or published.gated != "auto":
    raise SystemExit("Check the published repository before announcing")
print(repo, published.sha)
PY
```

Record the public commit and reader-account receipt in the release handoff. Keep the approved headline, chart and thread at the same measured revisions.
