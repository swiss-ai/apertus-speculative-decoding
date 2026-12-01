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
    # After the toggle (rob-poc PR merged): wait for Ready, collect what the pod runs,
    # check it all (campaign.py check-gates) and hand the records to the client pod.
    BLOCK="${2:?block}" MODE="${3:?mode}"
    spec_k "${MODE}" > /dev/null
    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    OUT="${LOCAL}/toggles/b${BLOCK}-${MODE}-${STAMP}"
    mkdir -p "${OUT}/start"
    { time "${K[@]}" rollout status "deploy/${DEPLOYMENT}" --timeout="${READY_TIMEOUT}"; } \
      > "${OUT}/rollout.txt" 2>&1 || { cat "${OUT}/rollout.txt"; echo "not Ready" >&2; exit 2; }
    "${K[@]}" get deploy "${DEPLOYMENT}" -o json > "${OUT}/deployment.json"
    "${K[@]}" get pods -l "app=${APP}" -o json > "${OUT}/pods.json"
    # The pod, its uid and its hash-suffixed ConfigMaps (kustomize).
    REFS="$(PYTHONPATH="${CODE}/src" "${PY}" "${HERE}/campaign.py" refs --toggle-dir "${OUT}")" \
      || exit 2
    eval "${REFS}"
    "${K[@]}" get configmap "${MODE_CONFIGMAP}" -o json > "${OUT}/configmap.json"
    for cm in ${RUNTIME_CONFIGMAPS}; do
      "${K[@]}" get configmap "${cm}" -o json > "${OUT}/runtime-configmap-${cm}.json"
    done
    "${K[@]}" exec "${POD}" -c "${CONTAINER}" -- \
      nvidia-smi --query-gpu=uuid --format=csv,noheader > "${OUT}/gpu-uuids.txt"
    # The launcher's record of this start: /logs/<pod-uid>/<start>/ on the asset PVC.
    START="$("${K[@]}" exec "${POD}" -c "${CONTAINER}" -- ls -t "/logs/${POD_UID}" | head -1)"
    echo "/logs/${POD_UID}/${START}" > "${OUT}/start-dir.txt"
    "${K[@]}" exec "${POD}" -c "${CONTAINER}" -- tar -C "/logs/${POD_UID}/${START}" -c \
      mode.json verification.json identity.json environment.json command.json gpu.csv \
      packages.txt | tar -x -C "${OUT}/start"
    # The Service, from inside the cluster: the model list and the engine metrics.
    in_client python3 -c "import sys, urllib.request as u; sys.stdout.write(u.urlopen('${SERVICE}/v1/models', timeout=30).read().decode())" \
      > "${OUT}/models.json"
    in_client python3 -c "import sys, urllib.request as u; sys.stdout.write(u.urlopen('${SERVICE}/metrics', timeout=30).read().decode())" \
      > "${OUT}/metrics.prom"
    PYTHONPATH="${CODE}/src" "${PY}" "${HERE}/campaign.py" check-gates --toggle-dir "${OUT}" \
      --block "${BLOCK}" --mode "${MODE}" || exit 2
    G="/work/gates/b${BLOCK}-${MODE}"
    for f in pod.json configmap.json gpu-uuids.txt; do
      in_client sh -c "cat > ${G}-${f}" < "${OUT}/${f}"
    done
    tar -C "${OUT}/start" -c mode.json verification.json \
      | in_client sh -c "rm -rf ${G}-start && mkdir -p ${G}-start && tar -x -C ${G}-start"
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
      --gpu-uuids-file ${G}-gpu-uuids.txt --start-record ${G}-start \
      --revision-file /work/code/REVISION --base-url ${SERVICE} $*; \
      echo \$? > ${LOG}.exit' > ${LOG}.log 2>&1 < /dev/null &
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
