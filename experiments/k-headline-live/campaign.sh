#!/usr/bin/env bash
# Live k=3/5/7 campaign on nid006597, borrowed from Rob's 70B vllm-nov25 deployment
# (approved by Rob, 2026-11-29) for at most CAP_MINUTES.
#   setsid nohup experiments/k-headline-live/campaign.sh RUN_DIR > RUN_DIR/nohup.out 2>&1 &
# Steps: 70B -> 0; DSpark windows K3, P, K5, K7 pinned to nid006597 (off Chonk and Rob's
# 8B nodes), each straight to the Service from the client pod; then, always (EXIT trap):
# fetch what was measured, DSpark back to its pre-campaign state (replicas 0, no client
# pod), and 70B -> 1 until Ready. Aborts on a Pending DSpark pod (>10 min), on any change
# to Rob's other pods, or when the time cap leaves no room for the next window.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="$(realpath "${1:?run dir}")"
mkdir -p "${RUN}/toggles"
K=(kubectl --context breithorn-oidc -n rob-poc)
ROBPOC="${ROBPOC:-/home/projects/rob-poc-k-live}"
REPO=breithorn-poc/rob-poc
F70=swissai-research-platform/models/vllm-apertus-1p5/deployment-v1p5-70b-vllm-nov25.yaml
APP70=vllm-apertus-v1p5-70b-vllm-nov25
APP=vllm-apertus-v1p5-8b-dspark-e10
NODE=nid006597
AVOID=(nid006583 nid006594 nid006599)
CAP_MINUTES="${CAP_MINUTES:-180}"
RESERVE_MINUTES=35   # DSpark off + 70B back to Ready, with margin
# Frozen before measuring: 15 of the 28 suite slices, every class, no long-context
# (the 3 h cap does not fit the full suite four times).
SLICES=(opb math-gsm8k probe-humaneval multi-turn code-multi json-schema arena-hard-clean
  chat summarization translate-from-en lang-deu lang-zho lang-ara lang-hin lang-spa)
export K_LIVE_ROOT="${RUN}"
PY="${PY:-${HERE}/../../../apertus-speculative-decoding/.venv/bin/python}"

log() { echo "$(date -u +%FT%TZ) $*" | tee -a "${RUN}/campaign.log"; }
now() { date +%s; }

protected() {  # Rob's pods that must not change: name, restarts, phase, ready
  "${K[@]}" get pods -o json | python3 -c '
import json, re, sys
for p in sorted(json.load(sys.stdin)["items"], key=lambda p: p["metadata"]["name"]):
    name = p["metadata"]["name"]
    if re.match(r"^(vllm-apertus-v1p5-8b-vllm-nov25|vllm-apertus2-chonk)", name):
        cs = p["status"].get("containerStatuses", [])
        print(name, [c["restartCount"] for c in cs], p["status"].get("phase"),
              all(c.get("ready") for c in cs))'
}

pr_70b() {  # $1 = replicas (0|1)
  local replicas="$1" branch="serving/dspark-k-live-70b-${1}" from to
  if [ "${replicas}" = 0 ]; then from=1; to=0; else from=0; to=1; fi
  git -C "${ROBPOC}" fetch -q origin || return 1
  git -C "${ROBPOC}" checkout -q -B "${branch}" origin/main || return 1
  sed -i "0,/^  replicas: ${from}\$/s//  replicas: ${to}/" "${ROBPOC}/${F70}"
  [ "$(git -C "${ROBPOC}" diff --numstat | tr '\t' ' ')" = "1 1 ${F70}" ] \
    || { log "70B edit is not exactly one line"; git -C "${ROBPOC}" checkout -q -- .; return 1; }
  local title
  if [ "${to}" = 0 ]; then
    title="Scale v1p5-70b-vllm-nov25 to 0 for DSpark live k-check (approved by Rob, restore to 1 after)"
  else
    title="Restore v1p5-70b-vllm-nov25 to 1 replica after the DSpark live k-check"
  fi
  git -C "${ROBPOC}" commit -q -m "${title}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "${F70}" || return 1
  git -C "${ROBPOC}" push -q -f -u origin "${branch}" 2>&1 | grep -v '^remote' || true
  local url number
  url="$(gh pr create -R "${REPO}" --base main --head "${branch}" --title "${title}" --body "Changes only \`replicas\` in \`${F70}\` (${from} -> ${to}). Rob approved lending nid006597 for a few hours (2026-11-29) for the live DSpark e10 k=3/5/7 check (swiss-ai/apertus-speculative-decoding, branch \`experiment/dspark-e10-k-headline-live\`); the 70B is restored right after, whatever the outcome.

🤖 Generated with [Claude Code](https://claude.com/claude-code)")" || return 1
  number="${url##*/}"
  gh pr merge -R "${REPO}" "${number}" --merge || return 1
  gh pr view -R "${REPO}" "${number}" --json number,mergeCommit,mergedAt > "${RUN}/toggles/70b-${to}-pr.json"
  log "70B -> ${to}: PR #${number} $(cat "${RUN}/toggles/70b-${to}-pr.json")"
}

pods_of() { "${K[@]}" get pods -l "app=$1" -o json; }

wait_70b() {  # $1 = gone|ready, $2 = minutes
  local until=$(( $(now) + 60 * $2 ))
  while [ "$(now)" -lt "${until}" ]; do
    state="$(pods_of "${APP70}" | python3 -c '
import json, sys
p = [x for x in json.load(sys.stdin)["items"]]
live = [x for x in p if not x["metadata"].get("deletionTimestamp")]
ready = [x for x in live if all(c.get("ready") for c in x["status"].get("containerStatuses", [{}]))
         and x["status"].get("phase") == "Running"]
names = " ".join(x["metadata"]["name"] + "@" + str(x["spec"].get("nodeName")) for x in p)
print("gone" if not p else "ready" if len(live) == 1 and ready and len(p) == 1 else "other", names)')"
    [ "${state%% *}" = "$1" ] && { log "70B $1: ${state}"; return 0; }
    sleep 20
  done
  log "70B not $1 after $2 min: ${state:-}"; return 1
}

dspark_state() {  # uid phase ready node pending_since
  pods_of "${APP}" | python3 -c '
import json, sys
p = [x for x in json.load(sys.stdin)["items"] if not x["metadata"].get("deletionTimestamp")]
if len(p) != 1:
    print("none", len(p)); sys.exit()
x = p[0]; cs = x["status"].get("containerStatuses", [])
print(x["metadata"]["uid"], x["status"].get("phase"), bool(cs) and all(c.get("ready") for c in cs),
      x["spec"].get("nodeName"), x["metadata"]["creationTimestamp"],
      sum(c["restartCount"] for c in cs))'
}

wait_dspark() {  # $1 = previous uid; Ready on NODE, or fail when Pending > 10 min
  local deadline=$(( $(now) + 25 * 60 )) pending_since=""
  while [ "$(now)" -lt "${deadline}" ]; do
    read -r uid phase ready node _ restarts <<<"$(dspark_state)"
    if [ "${uid}" != none ] && [ "${uid}" != "$1" ]; then
      if [ "${node}" = None ]; then  # unscheduled
        pending_since="${pending_since:-$(now)}"
        [ $(( $(now) - pending_since )) -gt 600 ] && { log "DSpark Pending > 10 min"; return 1; }
      else
        pending_since=""
      fi
      [ "${node}" != None ] && [ "${node}" != "${NODE}" ] \
        && { log "DSpark on ${node}, not ${NODE}"; return 1; }
      [ "${ready}" = True ] && { log "DSpark ready: ${uid} on ${node}"; return 0; }
    fi
    check_protected || return 1
    sleep 20
  done
  log "DSpark not ready within 25 min"; return 1
}

check_protected() {
  [ "$(protected)" = "${BASELINE}" ] && return 0
  log "Rob's pods changed:"; protected | tee -a "${RUN}/campaign.log"; return 1
}

FINISHED=0
finish() {
  [ "${FINISHED}" = 1 ] && return; FINISHED=1
  trap - EXIT INT TERM HUP
  log "finish: fetch, DSpark off, 70B back"
  for w in K3 P K5 K7; do "${HERE}/pod-window.sh" fetch "${w}" >> "${RUN}/campaign.log" 2>&1 || true; done
  # DSpark back to its pre-campaign state (replicas 0, no client pod) before the 70B returns.
  replicas="$("${K[@]}" get deploy "${APP}" -o jsonpath='{.spec.replicas}')"
  clients="$("${K[@]}" get pods task-speed-client --no-headers 2>/dev/null | wc -l)"
  if [ "${replicas}" = 0 ] && [ "${clients}" = 0 ]; then
    log "DSpark already off"
  elif "${HERE}/toggle.sh" build OFF off - "${AVOID[@]}" "${NODE}" >> "${RUN}/campaign.log" 2>&1 \
     && "${HERE}/toggle.sh" merge OFF > "${RUN}/toggles/OFF-pr.json" 2>> "${RUN}/campaign.log"; then
    log "DSpark off: $(tail -1 "${RUN}/toggles/OFF-pr.json")"
  else
    log "DSpark off toggle failed or not needed"
  fi
  local until=$(( $(now) + 15 * 60 ))
  while [ "$(now)" -lt "${until}" ]; do
    n="$(pods_of "${APP}" | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["items"]))')"
    c="$("${K[@]}" get pods task-speed-client --no-headers 2>/dev/null | wc -l)"
    [ "${n}" = 0 ] && [ "${c}" = 0 ] && break
    sleep 15
  done
  log "DSpark pods ${n:-?}, client pods ${c:-?}"
  if [ "${SCALED_DOWN:-0}" = 1 ]; then
    for attempt in 1 2 3; do pr_70b 1 && break; log "70B restore attempt ${attempt} failed"; sleep 30; done
    wait_70b ready 30 || wait_70b ready 30
    log "70B back: T+$(( ($(now) - T0) / 60 )) min"
  fi
  protected > "${RUN}/protected-final.txt"
  "${K[@]}" get pods -o wide > "${RUN}/pods-final.txt" 2>&1
  log "done"
}
trap finish EXIT INT TERM HUP

BASELINE="$(protected)"
printf '%s\n' "${BASELINE}" > "${RUN}/protected-baseline.txt"
"${K[@]}" get pods -o wide > "${RUN}/pods-start.txt"
git -C "${HERE}/../.." rev-parse HEAD > "${RUN}/harness-revision.txt"
log "baseline: $(echo "${BASELINE}" | wc -l) protected pods; harness $(cat "${RUN}/harness-revision.txt")"

pr_70b 0 || { log "70B scale-down PR failed"; exit 1; }
SCALED_DOWN=1
T0="$(now)"; CAP=$(( T0 + 60 * CAP_MINUTES ))
echo "${T0}" > "${RUN}/t0-epoch"
wait_70b gone 15 || exit 1

FIRST=1
PREV="$(dspark_state | cut -d' ' -f1)"
# window mode run-live-variant model-id-variant speculative estimated-minutes
for spec in "K3 k3-on dspark yes 18" "P plain plain no 28" "K5 dspark-k5 dspark-k5 yes 18" \
            "K7 dspark-k7 dspark-k7 yes 18"; do
  read -r W MODE VARIANT SPEC EST <<<"${spec}"
  if [ $(( $(now) + 60 * (EST + 10 + RESERVE_MINUTES) )) -gt "${CAP}" ]; then
    log "skip ${W} and later: time cap"; break
  fi
  check_protected || exit 1
  "${HERE}/toggle.sh" build "${W}" "${MODE}" "${NODE}" "${AVOID[@]}" >> "${RUN}/campaign.log" 2>&1 \
    || { log "toggle build ${W} failed"; exit 1; }
  "${HERE}/toggle.sh" merge "${W}" > "${RUN}/toggles/${W}-pr.json" 2>> "${RUN}/campaign.log" \
    || { log "toggle merge ${W} failed"; exit 1; }
  log "toggle ${W}: $(tail -1 "${RUN}/toggles/${W}-pr.json")"
  wait_dspark "${PREV}" || exit 1
  PREV="$(dspark_state | cut -d' ' -f1)"
  pods_of "${APP}" > "${RUN}/toggles/${W}-pod.json"
  if [ "${FIRST}" = 1 ]; then
    for _ in $(seq 60); do
      [ "$("${K[@]}" get pod task-speed-client -o jsonpath='{.status.phase}' 2>/dev/null)" = Running ] && break
      sleep 10
    done
    "${HERE}/pod-window.sh" stage >> "${RUN}/campaign.log" 2>&1 || { log "stage failed"; exit 1; }
    FIRST=0
  fi
  MODEL="$("${PY}" -c "
import importlib.util; s = importlib.util.spec_from_file_location('p', '${HERE}/../../serving/kubernetes/prepare.py')
m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.MODEL_IDS['${VARIANT}'])" 2>/dev/null)"
  ok=0
  for attempt in 1 2 3; do
    if "${K[@]}" exec task-speed-client -- python3 /work/code/experiments/k-headline-live/gate.py \
        --model "${MODEL}" --speculative "${SPEC}" > "${RUN}/toggles/${W}-gate.json" 2>> "${RUN}/campaign.log"; then
      ok=1; break
    fi
    sleep 20
  done
  log "gate ${W}: $(cat "${RUN}/toggles/${W}-gate.json")"
  [ "${ok}" = 1 ] || exit 1
  budget=$(( (CAP - $(now)) / 60 - RESERVE_MINUTES ))
  "${HERE}/pod-window.sh" start "${W}" "${VARIANT}" 1 --slices "${SLICES[@]}" \
    --budget-minutes "${budget}" >> "${RUN}/campaign.log" 2>&1 || { log "start ${W} failed"; exit 1; }
  log "window ${W} started (budget ${budget} min)"
  while true; do
    sleep 60
    status="$("${HERE}/pod-window.sh" status "${W}" 3 2>&1)"
    case "${status}" in *STOPPED*) break ;; esac
    check_protected || exit 1
    [ "$(dspark_state | cut -d' ' -f1)" = "${PREV}" ] || { log "DSpark pod changed mid-window"; exit 1; }
    if [ "$(now)" -gt $(( CAP - 60 * RESERVE_MINUTES )) ]; then
      log "time cap reached inside ${W}; stopping it"
      "${K[@]}" exec task-speed-client -- pkill -f '[r]un-live.py' || true
      sleep 5; break
    fi
  done
  log "window ${W} ended: $(echo "${status}" | tail -2 | tr '\n' ' ')"
  "${HERE}/pod-window.sh" fetch "${W}" >> "${RUN}/campaign.log" 2>&1 || log "fetch ${W} failed"
done
log "windows done"
exit 0
