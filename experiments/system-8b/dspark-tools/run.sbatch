#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --nice=10000

set -euo pipefail
umask 077
repo=$1 rev=$2 root=$3 out=$4 stage=$5
shift 5
here="$repo/experiments/system-8b/dspark-tools"
[[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
[[ -z $(git -C "$repo" status --porcelain --untracked-files=no) ]]
cd "$root"
export CAMPAIGN_REVISION="$rev"
export PYTHONDONTWRITEBYTECODE=1
run_container() {
    local variant=$1 dest=$2
    shift 2
    mkdir "$dest"
    cp "$root/$variant/environment.toml" "$dest/"
    srun --nodes=1 --ntasks=1 --environment="$dest/environment.toml" \
        bash -c 'export PYTHONPATH="$1/src:${PYTHONPATH:-}"; shift; exec python3 -u "$@"' \
        bash "$repo" "$@" "$root" "$dest" "$variant"
}

if [[ "$stage" == smoke ]]; then
    status=0
    run_container current "$out/current" "$here/smoke.py" || status=1
    run_container reference "$out/reference" "$here/smoke.py" || status=1
    python3 "$here/smoke_diagnostics.py" "$out"
    python3 "$here/archive_job.py" "$out"
    exit "$status"
fi
# The initial smoke receipt predates the export hook.
if [[ "$stage" == screen && ! -e "$root/$2.tar.gz" ]]; then
    python3 "$here/smoke_diagnostics.py" "$root/$2"
    python3 "$here/archive_job.py" "$root/$2"
fi
run_container current "$out/current" "$here/campaign.py" "$stage" "$1"
python3 "$here/archive_job.py" "$out"
