#!/usr/bin/env bash
# Windows of the 70B platform k-grid from the in-cluster client pod, driven from the
# workstation with the operator's kubeconfig. Requests go straight to the model's
# Service, never through the shared gateway, so no gateway key is staged.
#   pod-window.sh stage                 # code + corpus + plan into the client pod
#   pod-window.sh gates  <block> <mode> # readiness gates after the toggle; records it
#   pod-window.sh start  <block> <mode> [run-window.py options]
#   pod-window.sh status <block> <mode> # last log lines, RUNNING / exit status
#   pod-window.sh fetch  <block> <mode> # the window's tree into the local campaign dir
# Settings come from campaign.yaml (campaign.py shell-env). The local campaign dir
# is $PLATFORM_KGRID_ROOT (default results/70b/platform-kgrid/<campaign name>).
# The prompt corpus holds restricted text: it is streamed from Clariden into the
# pod's emptyDir and never written on the workstation or into Git.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CODE="$(cd "${HERE}/../../.." && pwd)"
PY="${PY:-python3}"
SETTINGS="$(PYTHONPATH="${CODE}/src" "${PY}" "${HERE}/campaign.py" shell-env)" || exit 2
eval "${SETTINGS}"
K=(kubectl --context "${CONTEXT}" -n "${NS}")
LOCAL="${PLATFORM_KGRID_ROOT:-${CODE}/results/70b/platform-kgrid/${CAMPAIGN_NAME}}"
REMOTE="/work/live/${CAMPAIGN_NAME}"

spec_k() {  # mode -> SPEC_K
  for pair in ${MODES}; do [ "${pair%%=*}" = "$1" ] && { echo "${pair#*=}"; return; }; done
  echo "unknown mode $1" >&2; exit 2
}
arm() { [ "$1" = plain ] && echo plain || echo "dspark-$1"; }
in_client() { "${K[@]}" exec -i "${CLIENT}" -- "$@"; }

case "${1:?stage|gates|start|status|fetch}" in
  stage)
    if [ -n "$(git -C "${CODE}" status --porcelain --untracked-files=no)" ]; then
      echo "tracked changes in ${CODE}; commit first" >&2; exit 2
    fi
    REVISION="$(git -C "${CODE}" rev-parse HEAD)"
    git -C "${CODE}" merge-base --is-ancestor "${REVISION}" "@{upstream}" \
      || { echo "push ${REVISION} first (provenance must point at a pushed commit)" >&2; exit 2; }
    test -f "${LOCAL}/campaign-plan.json" || { echo "run campaign.py plan first" >&2; exit 2; }
    in_client sh -c 'rm -rf /work/code && mkdir -p /work/code /work/corpus /work/logs /work/gates'
    git -C "${CODE}" archive "${REVISION}" src experiments/task-speed/suite.yaml \
      experiments/system-70b/platform-kgrid | in_client tar -x -C /work/code
    printf '%s\n' "branch=$(git -C "${CODE}" branch --show-current)" "revision=${REVISION}" \
      | in_client sh -c 'cat > /work/code/REVISION'
    if ! in_client test -s /work/corpus/corpus.jsonl; then
      ssh -o BatchMode=yes "${CORPUS_HOST}" "tar -C '${CORPUS_DIR}' -c corpus.jsonl corpus-manifest.json" \
        | in_client tar -x -C /work/corpus
    fi
    got="$(in_client sha256sum /work/corpus/corpus.jsonl | cut -d' ' -f1)"
    [ "${got}" = "${CORPUS_SHA256}" ] || { echo "corpus sha256 ${got} != ${CORPUS_SHA256}" >&2; exit 2; }
    # The plan (and, on a new client pod, the windows measured so far) goes in;
    # a window the pod already holds is never overwritten from here.
    tar -C "${LOCAL}" -c --exclude=toggles --exclude=pod-logs . \
      | in_client sh -c "mkdir -p '${REMOTE}' && tar -x -k -C '${REMOTE}' 2>/dev/null || true"
    tar -C "${LOCAL}" -c campaign-plan.json | in_client tar -x -C "${REMOTE}"
    echo "staged ${REVISION}, corpus ${got}, campaign ${REMOTE}"
    ;;
  gates)
    BLOCK="${2:?block}" MODE="${3:?mode}"
    WANT="$(spec_k "${MODE}")"
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    OUT="${LOCAL}/toggles/b${BLOCK}-${MODE}-${STAMP}"
    mkdir -p "${OUT}"
    { time "${K[@]}" rollout status "deploy/${DEPLOYMENT}" --timeout="${READY_TIMEOUT}"; } \
      > "${OUT}/rollout.txt" 2>&1 || { cat "${OUT}/rollout.txt"; echo "not Ready" >&2; exit 2; }
    "${K[@]}" get deploy "${DEPLOYMENT}" -o json > "${OUT}/deployment.json"
    "${K[@]}" get configmap "${CONFIGMAP}" -o json > "${OUT}/configmap.json"
    "${K[@]}" get pods -l "app=${APP}" -o json > "${OUT}/pods.json"
    "${PY}" - "${OUT}" "${WANT}" "${PIN_NODE}" "${CONTAINER}" <<'EOF'
import json, sys
from pathlib import Path
out, want, pin, container = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
pods = [p for p in json.loads((out / "pods.json").read_text())["items"]
        if not p["metadata"].get("deletionTimestamp")]
assert len(pods) == 1, f"expected one pod, found {len(pods)}"
pod = pods[0]
(out / "pod.json").write_text(json.dumps(pod, indent=2) + "\n")
ready = {c["type"]: c["status"] for c in pod["status"].get("conditions", [])}.get("Ready")
assert ready == "True", "pod not Ready"
restarts = {c["name"]: c["restartCount"] for c in pod["status"]["containerStatuses"]}
assert not any(restarts.values()), f"container restarts {restarts}"
assert not pin or pod["spec"]["nodeName"] == pin, f"node {pod['spec']['nodeName']} != {pin}"
raw = str((json.loads((out / "configmap.json").read_text()).get("data") or {}).get("SPEC_K", "")).strip()
got = 0 if raw.lower() in ("", "0", "plain", "none") else int(raw)
assert got == want, f"ConfigMap SPEC_K={raw!r}, window wants {want}"
images = {c["name"]: c.get("imageID") for c in pod["status"]["containerStatuses"]}
print(json.dumps({"pod": pod["metadata"]["name"], "uid": pod["metadata"]["uid"],
                  "node": pod["spec"]["nodeName"], "spec_k": got, "images": images}))
EOF
    POD="$("${PY}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata"]["name"])' "${OUT}/pod.json")"
    "${K[@]}" exec "${POD}" -c "${CONTAINER}" -- nvidia-smi --query-gpu=uuid --format=csv,noheader \
      > "${OUT}/gpu-uuids.txt"
    # The Service, from inside the cluster: the model list and the engine metrics.
    in_client python3 -c "import sys, urllib.request as u; sys.stdout.write(u.urlopen('${SERVICE}/v1/models', timeout=30).read().decode())" \
      > "${OUT}/models.json"
    in_client python3 -c "import sys, urllib.request as u; sys.stdout.write(u.urlopen('${SERVICE}/metrics', timeout=30).read().decode())" \
      > "${OUT}/metrics.prom"
    "${PY}" -c 'import json,sys; m=json.load(open(sys.argv[1])); print("models:", [x["id"] for x in m["data"]], [x.get("max_model_len") for x in m["data"]])' "${OUT}/models.json"
    if [ "${WANT}" = 0 ]; then
      ! grep -q '^vllm:spec_decode' "${OUT}/metrics.prom" || { echo "plain mode but spec_decode metrics" >&2; exit 2; }
    else
      grep -q '^vllm:spec_decode' "${OUT}/metrics.prom" || { echo "no spec_decode metrics in mode ${MODE}" >&2; exit 2; }
    fi
    for f in pod.json configmap.json gpu-uuids.txt; do
      in_client sh -c "cat > /work/gates/b${BLOCK}-${MODE}-${f}" < "${OUT}/${f}"
    done
    echo "gates passed; recorded in ${OUT}"
    ;;
  start)
    BLOCK="${2:?block}" MODE="${3:?mode}"
    shift 3
    G="/work/gates/b${BLOCK}-${MODE}"
    in_client test -s "${G}-pod.json" || { echo "run gates ${BLOCK} ${MODE} first" >&2; exit 2; }
    LOG="/work/logs/b${BLOCK}-${MODE}-$(date -u +%Y%m%dT%H%M%SZ)"
    in_client sh -c "cd /work && PYTHONPATH=/work/code/src nohup sh -c 'python3 \
      code/experiments/system-70b/platform-kgrid/run-window.py --campaign-dir ${REMOTE} \
      --block ${BLOCK} --mode ${MODE} --corpus /work/corpus/corpus.jsonl \
      --pod-json ${G}-pod.json --configmap-json ${G}-configmap.json \
      --gpu-uuids-file ${G}-gpu-uuids.txt --revision-file /work/code/REVISION \
      --base-url ${SERVICE} $*; echo \$? > ${LOG}.exit' > ${LOG}.log 2>&1 < /dev/null &
      echo started ${LOG}.log"
    ;;
  status)
    BLOCK="${2:?block}" MODE="${3:?mode}"
    in_client sh -c "L=\$(ls -t /work/logs/b${BLOCK}-${MODE}-*.log | head -1); tail -n ${4:-5} \$L; \
      E=\${L%.log}.exit; if [ -f \$E ]; then echo \"EXIT \$(cat \$E)\"; else echo RUNNING; fi"
    ;;
  fetch)
    BLOCK="${2:?block}" MODE="${3:?mode}"
    ARM="$(arm "${MODE}")"
    mkdir -p "${LOCAL}/block-${BLOCK}" "${LOCAL}/pod-logs"
    tmp="$(mktemp -d "${LOCAL}/.fetch-XXXX")"
    in_client tar -C "${REMOTE}" -czf - "block-${BLOCK}/${ARM}" | tar -xzf - -C "${tmp}"
    PYTHONPATH="${CODE}/src" "${PY}" "${HERE}/campaign.py" adopt --campaign-dir "${LOCAL}" \
      --fetched "${tmp}/block-${BLOCK}/${ARM}" --block "${BLOCK}" --mode "${MODE}"
    rm -rf "${tmp}"
    for f in windows.json suite.yaml corpus-manifest.json campaign.yaml; do
      in_client sh -c "test -f ${REMOTE}/${f} && cat ${REMOTE}/${f}" > "${LOCAL}/${f}.tmp" \
        && mv "${LOCAL}/${f}.tmp" "${LOCAL}/${f}" || rm -f "${LOCAL}/${f}.tmp"
    done
    in_client sh -c "cd /work && tar -c logs code/REVISION" | tar -x -C "${LOCAL}/pod-logs"
    echo "fetched block-${BLOCK}/${ARM} into ${LOCAL}"
    ;;
  *) echo "unknown command $1" >&2; exit 2 ;;
esac
