#!/usr/bin/env bash
# Run the whole revision on one pod, in the order that gets results soonest.
#
#   bash scripts/revision/run_all.sh
#
# The order is deliberate. Stage 1A trains nothing and finishes in about an
# hour, so its numbers are on your screen while the long training jobs are
# still going. That is the stop-and-report gate, without leaving the GPU idle
# waiting for it.
#
# Everything writes to R2 as it goes and every script skips what is already
# finished, so stopping this and starting it again loses at most one model.
#
# When the work ends, however it ends, the pod shuts itself down. Idle time
# costs exactly what working time costs, and a run that dies at 2am should not
# bill until morning. For that to work the pod needs RUNPOD_API_KEY in its
# environment, with the pods:write scope. Without it the run still happens and
# the pod is left alone with a loud warning, because a key that does not work
# must never look like a pod that was cleaned up.
#
# Settings, all optional:
#   ON_FINISH=terminate     delete the pod when the work ends. The default.
#             stop          keep the pod and its disk, end the GPU bill only.
#             keep          leave it running. For watching it yourself.
#   ONLY=stage1a            run one stage only: stage1a, stage2, vgg
#   SEEDS="0 1 2"           which seeds Stage 2 trains
#   DATA_DISK=/dev/shm      where images and downloads go, see below
#   LOGS=/root/logs         where the per-stage logs go
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO" || exit 1

if [ -f "$REPO/.env" ]; then
  set -a; . "$REPO/.env"; set +a
fi

# Runpod's account-level secrets arrive under a prefix: a secret named
# R2_ENDPOINT is handed to the container as RUNPOD_SECRET_R2_ENDPOINT. Copy
# any of those onto the plain name, so everything below this line works
# whichever way the pod was set up.
for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY RUNPOD_API_KEY; do
  prefixed=RUNPOD_SECRET_$name
  if [ -z "${!name:-}" ] && [ -n "${!prefixed:-}" ]; then
    export "$name=${!prefixed}"
    echo "Using $prefixed as $name"
  fi
done

for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do
  if [ -z "${!name:-}" ]; then
    echo "Missing $name. Set it as a pod secret or put it in $REPO/.env"
    exit 1
  fi
done

# Proved now, not twelve hours from now. The whole point of this script is that
# you can start it and walk away, and that is only true if the pod can really
# shut itself down. A key that is missing, expired, or without the pods:write
# scope all end the same way: a pod that bills all night. A warning does not
# cover it, because a warning scrolls off the screen and the run keeps going.
# So ask Runpod about this pod before any work starts, and refuse to start if
# the answer is wrong.
if [ "${ON_FINISH:-terminate}" != keep ]; then
  FAULT=""
  if [ -z "${RUNPOD_API_KEY:-}" ]; then
    FAULT="RUNPOD_API_KEY is not set on this pod."
  elif [ -z "${RUNPOD_POD_ID:-}" ]; then
    FAULT="RUNPOD_POD_ID is not set, so this does not look like a Runpod pod."
  else
    PROBE=$(curl -s -m 30 -o /dev/null -w '%{http_code}' \
      -H "Authorization: Bearer $RUNPOD_API_KEY" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID")
    case "$PROBE" in
      2*) echo "On finishing: ${ON_FINISH:-terminate} pod $RUNPOD_POD_ID" ;;
      *)  FAULT="Runpod answered $PROBE when asked about this pod, so the key is wrong, expired, or has no pods:write scope." ;;
    esac
  fi
  if [ -n "$FAULT" ]; then
    echo
    echo "STOPPING BEFORE ANY WORK, because this pod could not shut itself down."
    echo "  $FAULT"
    echo
    echo "Add RUNPOD_API_KEY, with the pods:write scope, to the pod's environment"
    echo "and start this again. The three R2 secrets are not enough: the fourth"
    echo "one is what ends the bill."
    echo
    echo "To run it anyway and stop the pod yourself afterwards:"
    echo "  ON_FINISH=keep bash $0 ${*:-}"
    exit 1
  fi
fi

# The images must not sit on network storage, which reads at about 15 pictures
# a second and turns a reading job into a waiting job. Shared memory is the
# fastest disk a pod has, when it is big enough.
if [ -z "${DATA_DISK:-}" ]; then
  SHM_GB=$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "${SHM_GB:-}" ] && [ "$SHM_GB" -ge 20 ]; then
    export DATA_DISK=/dev/shm
  else
    export DATA_DISK=$REPO
  fi
fi
echo "Scratch disk: $DATA_DISK"

LOGS=${LOGS:-$REPO/outputs/revision-logs}
mkdir -p "$LOGS"
SEEDS=${SEEDS:-"0 1 2 3 4"}
ONLY=${ONLY:-all}

python -m pip install --quiet "boto3>=1.36" tqdm || exit 1

FAILED=0

run_stage() {
  local name=$1; shift
  local log="$LOGS/$name.log"
  echo
  echo "=== $name  ($(date -u +%H:%M:%S) UTC) ==="
  echo "    log: $log"
  # Unbuffered, so tailing the log shows progress rather than nothing.
  python -u "$@" 2>&1 | tee "$log"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    FAILED=$((FAILED + 1))
    echo "!!! $name failed with exit code $status. Later stages still run,"
    echo "    because they do not depend on it. The log is at $log"
  fi
  return "$status"
}

# --- what happens however the run ends -------------------------------------
# Idle time costs exactly what working time costs. A pod that shuts itself
# down the moment the work ends, whether it finished or died, cannot be
# forgotten about overnight.
#
# This runs on a normal finish, on a failure, and when something kills the
# script, which is what the trap is for. It does not run if the machine itself
# is yanked away, and nothing can cover that case.

upload_logs() {
  # The logs go to R2 before the pod disappears, so a run that died leaves its
  # traceback behind. A failed upload is reported and does not stop the
  # shutdown: the alternative is a pod that bills all night because a log could
  # not be saved.
  python - "$LOGS" <<'PY' || echo "Log upload failed." >&2
import os, sys
from pathlib import Path
sys.path.insert(0, os.environ["REPO"])
from uncle.storage import R2Store

store = R2Store.connect(os.environ["R2_ENDPOINT"],
                        os.environ.get("BUCKET", "uncle-experiments"),
                        os.environ["R2_ACCESS_KEY_ID"],
                        os.environ["R2_SECRET_ACCESS_KEY"])
stamp = os.environ["STAMP"]
for path in sorted(Path(sys.argv[1]).glob("*.log")):
    key = f"uncle/runs/revision/{stamp}/{path.name}"
    store.upload(path, key, overwrite=True)
    print("Uploaded", key)
PY
}

SHUTTING_DOWN=0

shut_down() {
  # Runs exactly once. A signal exits the script and the exit trap does the
  # work, so without this guard an interrupt would try to delete the pod twice.
  [ "$SHUTTING_DOWN" = 1 ] && return
  SHUTTING_DOWN=1
  export REPO STAMP
  # How the run ended is the one thing worth keeping and the one thing that
  # used to go only to a terminal nobody was watching. Write it to a log of its
  # own first, then upload, so the record outlives the pod.
  finish "$1" 2>&1 | tee -a "$LOGS/runner.log"
  upload_logs
}

finish() {
  local reason=$1
  echo
  echo "=== $reason at $(date -u) ==="
  echo "$FAILED stage(s) failed. Logs are in $LOGS"

  case "${ON_FINISH:-terminate}" in
    keep)
      echo "ON_FINISH is keep. The pod is still running AND STILL BILLING."
      return ;;
    stop)
      local action=stop ;;
    *)
      local action=terminate ;;
  esac

  if [ -z "${RUNPOD_API_KEY:-}" ] || [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "No RUNPOD_API_KEY or RUNPOD_POD_ID, so this pod cannot shut itself" >&2
    echo "down. IT IS STILL BILLING. Stop it yourself in the console." >&2
    return
  fi

  echo "Asking Runpod to $action pod $RUNPOD_POD_ID."
  local code
  if [ "$action" = terminate ]; then
    # Terminate is a delete of the pod itself. Every result is already in R2,
    # so nothing on the pod's disk is worth keeping.
    code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -X DELETE \
      -H "Authorization: Bearer $RUNPOD_API_KEY" \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID")
  else
    # Stop keeps the pod and its disk, so the GPU bill ends but the storage
    # bill does not. In v2 every lifecycle change is the same call with the
    # action in the body.
    code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST \
      -H "Authorization: Bearer $RUNPOD_API_KEY" \
      -H "Content-Type: application/json" \
      --data '{"action":"stop"}' \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action")
  fi

  # 2xx is success. Anything else means the pod is still there and still
  # costing money, so say so loudly rather than exiting quietly.
  case "$code" in
    2*) echo "Pod ${action}d." ;;
    *)  echo "The $action call returned $code. THE POD IS STILL RUNNING and" >&2
        echo "still billing. Stop it yourself in the console." >&2 ;;
  esac
}

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
# A signal just exits; the exit trap is what shuts the pod down, so there is
# one path for finishing, failing and being killed. The terminal closing sends
# HUP, which is why that one is here: you can start this and walk away.
trap 'echo; echo "Interrupted."; exit 130' INT TERM HUP
trap 'shut_down "run ended"' EXIT

# 1. No training. Finishes first, which is the point.
if [ "$ONLY" = all ] || [ "$ONLY" = stage1a ]; then
  run_stage stage1a-matched "$HERE/stage1a_matched.py" --streams both
  run_stage stage1a-hessian "$HERE/stage1a_hessian.py"
fi

# 2. Trains five nine-group streams before it measures anything. Hours.
if [ "$ONLY" = all ] || [ "$ONLY" = stage2 ]; then
  run_stage stage2-resnet50 "$HERE/stage2_stream.py" \
    --backbone resnet50 --seeds $SEEDS
fi

# 3. The second architecture. Run it only if the submission needs it.
if [ "$ONLY" = all ] || [ "$ONLY" = vgg ]; then
  run_stage stage2-vgg16bn "$HERE/stage2_stream.py" \
    --backbone vgg16_bn --seeds 0 1 2
fi

echo
echo "All stages attempted."
echo "Results are in R2 under uncle/indicator_protocol/ and uncle/noise_soak/"
# The exit trap uploads the logs and shuts the pod down from here.
