#!/usr/bin/env bash
# Stage this committed campaign and an already rendered public prompt set on Clariden.
set -euo pipefail
prompts=${1:?provide prompts.json from the pinned DAPO extraction}
rev=$(git rev-parse HEAD)
branch=$(git branch --show-current)
test "$branch" = experiment/public-hybrid-recovery
dst=/iopsstor/scratch/cscs/faruk_zahiragic/gdn-public-$rev
ssh clariden1 "mkdir -p $dst"
git archive HEAD experiments/public-hybrid-recovery | ssh clariden1 "tar -x -C $dst"
ssh clariden1 "test ! -e '$dst/prompts.json' && cat > '$dst/prompts.json' || cmp - '$dst/prompts.json'" < "$prompts"
rotation=${GDN_ROTATE:-0}
[[ $rotation =~ ^[0-3]$ ]]
ssh clariden1 "cd $dst && GDN_BRANCH=$branch GDN_SOURCE=$rev GDN_ROTATE=$rotation sbatch --parsable --output=launch-%j.out experiments/public-hybrid-recovery/run.sh"
