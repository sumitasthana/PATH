#!/usr/bin/env bash
# Run one notebook on a pod with nobody watching, then delete the pod.
#
# The point is that idle time costs the same as working time. A pod that
# deletes itself the moment the work ends cannot be forgotten about overnight.
#
#   bash scripts/runpod_unattended.sh notebooks/58_noise_soak.ipynb
#
# Needs RUNPOD_API_KEY, with the pods:write scope, next to the three R2 values
# in the checkout's .env. Without it the run still happens and the pod is left
# alone, with a warning, because a key that does not work must never look like
# a pod that was cleaned up.
#
# Set KEEP_POD=1 to run everything and keep the pod, which is what you want the
# first time you try this.
#
# Nothing is kept on the pod. The notebook writes its results to R2 as it goes,
# and this script uploads the executed notebook and the full log to R2 before
# the pod disappears, so a failed run leaves its traceback behind.

# Deliberately not "set -e". A failure has to reach the cleanup, not skip it.
set -uo pipefail

NOTEBOOK=${1:?Give a notebook path, for example notebooks/58_noise_soak.ipynb}
REPO=${REPO:-/root/PATH}
BUCKET=${BUCKET:-uncle-experiments}

cd "$REPO" || exit 1

if [ -f "$REPO/.env" ]; then
  set -a; . "$REPO/.env"; set +a
fi

# The images must not sit on /workspace, which is network storage and reads at
# about 15 images a second. The setup script makes the same choice, but it runs
# as a child and cannot export anything back here, so the choice is made before
# calling it and passed down.
SHM_GB=$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "${SHM_GB:-}" ] && [ "$SHM_GB" -ge 20 ]; then
  export DATA_DISK=${DATA_DISK:-/dev/shm}
fi

NAME=$(basename "$NOTEBOOK" .ipynb)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR=/root/runs
LOG="$OUT_DIR/${NAME}_${STAMP}.log"
EXECUTED="$OUT_DIR/${NAME}_${STAMP}.ipynb"
PREFIX="uncle/runs/${NAME}/${STAMP}"
mkdir -p "$OUT_DIR"

# --- what happens no matter how the run ends -------------------------------

upload() {
  # One file to R2, through the same store the notebooks use, so there is one
  # set of credentials and one code path. A failed upload is reported and does
  # not stop the pod from being deleted; the alternative is a pod that bills
  # all night because a log could not be saved.
  local path=$1 key=$2
  [ -f "$path" ] || return 0
  python - "$path" "$key" <<'PY' || echo "Upload failed: $2" >&2
import os, sys
sys.path.insert(0, os.environ.get("REPO", "/root/PATH"))
from uncle.storage import R2Store
store = R2Store.connect(os.environ["R2_ENDPOINT"], os.environ.get("BUCKET", "uncle-experiments"),
                        os.environ["R2_ACCESS_KEY_ID"], os.environ["R2_SECRET_ACCESS_KEY"])
store.upload(sys.argv[1], sys.argv[2], overwrite=True)
print("Uploaded", sys.argv[2])
PY
}

finish() {
  local status=$1
  echo "=== run finished with status $status at $(date -u) ==="

  export REPO BUCKET
  upload "$LOG" "$PREFIX/${NAME}.log"
  upload "$EXECUTED" "$PREFIX/${NAME}.ipynb"

  if [ "${KEEP_POD:-0}" = "1" ]; then
    echo "KEEP_POD is set. The pod is still running and still billing."
    return
  fi
  if [ -z "${RUNPOD_API_KEY:-}" ] || [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo "No RUNPOD_API_KEY or RUNPOD_POD_ID. Delete the pod yourself; it is"\
         "still billing." >&2
    return
  fi

  echo "Deleting pod $RUNPOD_POD_ID."
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE \
    -H "Authorization: Bearer $RUNPOD_API_KEY" \
    "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID")
  # 204 is the documented success. Anything else means the pod is still there
  # and still costing money, so say so loudly rather than exiting quietly.
  if [ "$code" = "204" ]; then
    echo "Pod deleted."
  else
    echo "DELETE returned $code. The pod is STILL RUNNING and still billing." >&2
  fi
}

# --- the run ---------------------------------------------------------------

{
  echo "=== $NAME starting at $(date -u) ==="
  bash scripts/runpod_setup.sh
  setup=$?
  if [ $setup -ne 0 ]; then
    echo "Setup failed. Not running the notebook." >&2
    exit $setup
  fi

  # --output-dir keeps the executed copy out of the checkout, so git stays
  # clean and the run cannot accidentally be committed. timeout=-1 lets a cell
  # take as long as it takes; a probe cell runs for many minutes.
  jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 \
    --output-dir "$OUT_DIR" --output "${NAME}_${STAMP}" \
    "$NOTEBOOK"
} 2>&1 | tee "$LOG"

status=${PIPESTATUS[0]}
finish "$status"
exit "$status"
