#!/usr/bin/env bash
# Prepare a RunPod pod to continue the experiments that were running on Colab.
#
# The notebooks already have a non-Colab path: they find the checkout by
# walking up from the working directory, read secrets from the environment,
# and keep every result in Cloudflare R2. So a pod needs the checkout, the
# packages, and the three R2 variables. Nothing else.
#
# Run it from the pod's shell. The R2 values go in the pod template's
# environment variables, not in this file.
#
#   bash runpod_setup.sh
#   cd /workspace/PATH && jupyter lab --allow-root --ip 0.0.0.0 --no-browser
#
# Start Jupyter from inside the checkout. The notebooks locate the repository
# relative to where they are opened.
set -euo pipefail

# The checkout goes on the machine's own disk, not on /workspace. Cloning needs
# a filesystem where git can set file permissions, and /workspace is a mount
# where it cannot: a clone there dies with "chmod on .git/config.lock failed".
# Data files on /workspace are fine. It is only git that cannot work there.
REPO=${REPO:-/root/PATH}

if [ -d "$REPO/.git" ]; then
  git -C "$REPO" pull --ff-only
else
  git clone https://github.com/sumitasthana/PATH.git "$REPO"
fi

# JupyterLab in the RunPod images shows /workspace, so the checkout needs to be
# reachable from there. A link costs nothing and keeps git off the mount.
if [ -d /workspace ] && [ ! -e /workspace/PATH ]; then
  ln -s "$REPO" /workspace/PATH
fi

# A pod's own disk is wiped when it stops, so the keys have to be typed again
# every time. On a network volume they do not: a .env left on /workspace is
# still there for the next pod. This copies it in if it is there.
if [ -f /workspace/.env ] && [ ! -f "$REPO/.env" ]; then
  cp /workspace/.env "$REPO/.env"
fi

# The notebooks read the environment first and the checkout's .env second, so
# either way of supplying the keys works for them. This script has to read the
# file itself, or it would stop a session that was actually set up correctly.
if [ -f "$REPO/.env" ]; then
  set -a; . "$REPO/.env"; set +a
fi

# A pod's environment variables reach the container's first process but not a
# shell you open afterwards, so a terminal looks empty even when the pod was
# given the keys. Process 1 still holds them, so read them from there. The
# file, where it exists, was typed by hand and wins over whatever the pod
# template supplied.
if [ -r /proc/1/environ ]; then
  while IFS= read -r line; do
    name=${line%%=*}
    [ -z "${!name:-}" ] && export "$line"
  done < <(tr '\0' '\n' < /proc/1/environ | grep -E '^(R2_|RUNPOD_API_KEY=)')
fi

for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do
  if [ -z "${!name:-}" ]; then
    echo "Missing $name. Put the three R2 lines in $REPO/.env, or set them" \
         "as environment variables on the pod." >&2
    exit 1
  fi
done

# A value that arrived with a stray space or newline fails as a 403 hours
# later, which is a miserable way to find out. Lengths are safe to print.
for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do
  value=${!name}
  trimmed=$(printf '%s' "$value" | tr -d ' \t\r\n')
  if [ "$value" != "$trimmed" ]; then
    echo "WARNING: $name has spaces or newlines around it. Trimming." >&2
    export "$name=$trimmed"
  fi
  case "$name" in
    R2_ENDPOINT) echo "$name: ${#trimmed} characters";;
    *) echo "$name: ${#trimmed} characters, starts ${trimmed:0:4}";;
  esac
done

# Write what we resolved into the checkout, so the notebooks find it however
# they are started. Exports made here die with this script: it is a child
# process and cannot change the shell that called it, let alone JupyterLab.
if [ ! -f "$REPO/.env" ]; then
  umask 077
  {
    echo "R2_ENDPOINT=$R2_ENDPOINT"
    echo "R2_ACCESS_KEY_ID=$R2_ACCESS_KEY_ID"
    echo "R2_SECRET_ACCESS_KEY=$R2_SECRET_ACCESS_KEY"
    [ -n "${RUNPOD_API_KEY:-}" ] && echo "RUNPOD_API_KEY=$RUNPOD_API_KEY"
  } > "$REPO/.env"
  echo "Wrote $REPO/.env from the pod's environment."
fi

# torch and torchvision come with the RunPod PyTorch image. boto3 is what
# talks to R2; the notebooks refuse to install it themselves outside Colab.
pip install --quiet boto3 tqdm matplotlib

# Where the images and the downloaded checkpoints go. NOT /workspace: on a pod
# that is network storage, measured at 15 images a second on a cold read, 66
# milliseconds to open one small file. A probe run reads 16,000 images with no
# loader workers, so that one number decides the whole run. /dev/shm is RAM.
# Tiny ImageNet is about 400 MB and the checkpoints a few GB, so 20 GB of RAM
# disk is enough. It is wiped when the pod stops, which costs nothing: the
# results are all in R2 and the images download again in a minute.
SHM_GB=$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "${SHM_GB:-}" ] && [ "$SHM_GB" -ge 20 ]; then
  DATA_DISK=${DATA_DISK:-/dev/shm}
else
  DATA_DISK=${DATA_DISK:-$REPO}
  echo "Only ${SHM_GB:-0} GB in /dev/shm, so data goes to $DATA_DISK instead."
fi
export DATA_DISK
# The notebooks read this from the environment, and a shell you open later is
# not this one, so the choice has to outlive this script.
if ! grep -qs "^export DATA_DISK=" /root/.bashrc 2>/dev/null; then
  echo "export DATA_DISK=$DATA_DISK" >> /root/.bashrc
fi
mkdir -p /root/runs

cd "$REPO"
# Three things decide whether a probe notebook finishes or dies hours in: the
# GPU has to hold two copies of the generator at once, because the probe forks
# the model before training it; the data home has to hold the images plus the
# downloaded checkpoints; and the thread pool has to match the cores the pod
# really rents. All three are cheap to check now and expensive to find out
# later.
python - <<'PY'
import os, shutil, torch
from pathlib import Path
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("No GPU on this pod. The probe notebooks need one.")
memory = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU: {torch.cuda.get_device_name(0)} | {memory:.0f} GB")
if memory < 40:
    print("WARNING: under 40 GB. The probe forks the whole model, so two "
          "copies plus Adam's state have to fit. Pick a 48 GB card or larger.")

home = os.environ["DATA_DISK"]
free = shutil.disk_usage(home).free / 1e9
print(f"Data home: {home} | {free:.0f} GB free")
if free < 20:
    print("WARNING: under 20 GB free. Tiny ImageNet is about 1 GB and every "
          "checkpoint this study reads or writes is about 0.5 GB.")

# The notebooks cap their own thread pool from this same figure. Printing it
# here means a pod that lies about its core count is visible in the first
# minute rather than in a run that takes seventeen times too long.
try:
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    real = max(1, int(quota) // int(period)) if quota != "max" else os.cpu_count()
except (OSError, ValueError):
    real = os.cpu_count()
print(f"CPU: {real} cores rented, {os.cpu_count()} visible")
PY

cat <<EOF
Ready. The checkout is at $REPO, reachable from JupyterLab as /workspace/PATH.
Images and downloads go to $DATA_DISK.

Run a notebook from this terminal, not from JupyterLab. JupyterLab was started
before DATA_DISK was set and does not see it, so its kernels would put the
images back on the slow mount.

  tmux new -s run

then, inside tmux:

  cd $REPO; jupyter nbconvert --to notebook --execute \\
      --ExecutePreprocessor.timeout=-1 --output-dir /root/runs \\
      --output run notebooks/58_noise_soak.ipynb 2>&1 | tee /root/runs/58.log

Detach with Ctrl+B then D. Come back with: tmux attach -t run
EOF
