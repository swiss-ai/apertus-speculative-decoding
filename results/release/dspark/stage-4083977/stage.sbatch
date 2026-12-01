#!/usr/bin/env bash
set -euo pipefail
umask 027
cd "$STAGE_SOURCE"
test "$(git rev-parse HEAD)" = "$STAGE_REV"
for name in 8b-off 8b-on 70b-off; do
    /usr/bin/python3 tools/release/stage_manifest.py --dspark "$name" "$STAGE_ROOT/$name"
    (cd "$STAGE_ROOT/$name" && sha256sum --check --strict SHA256SUMS > "$STAGE_ROOT/$name.verified" && sha256sum SHA256SUMS)
done
