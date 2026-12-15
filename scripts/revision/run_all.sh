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
# Settings, all optional:
#   ONLY=stage1a            run one stage only: stage1a, stage2, vgg
#   SEEDS="0 1 2"           which seeds Stage 2 trains
#   DATA_DISK=/dev/shm      where images and downloads go, see below
#   LOGS=/workspace/logs    where the per-stage logs go
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
cd "$REPO" || exit 1

if [ -f "$REPO/.env" ]; then
  set -a; . "$REPO/.env"; set +a
fi

for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do
  if [ -z "${!name:-}" ]; then
    echo "Missing $name. Put the three R2 values in $REPO/.env or export them."
    exit 1
  fi
done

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
    echo "!!! $name failed with exit code $status. Later stages still run,"
    echo "    because they do not depend on it. The log is at $log"
  fi
  return "$status"
}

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
echo "All stages attempted. Logs are in $LOGS"
echo "Results are in R2 under uncle/indicator_protocol/ and uncle/noise_soak/"
