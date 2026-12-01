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

for name in R2_ENDPOINT R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do
  if [ -z "${!name:-}" ]; then
    echo "Missing $name. Put the three R2 lines in $REPO/.env." >&2
    exit 1
  fi
done

# torch and torchvision come with the RunPod PyTorch image. boto3 is what
# talks to R2; the notebooks refuse to install it themselves outside Colab.
pip install --quiet boto3 tqdm matplotlib

cd "$REPO"
# Two things decide whether a probe notebook finishes or dies hours in: the
# GPU has to hold two copies of the generator at once, because the probe forks
# the model before training it, and /workspace has to hold the images plus the
# downloaded checkpoints. Both are cheap to check now and expensive to find out
# later.
python - <<'PY'
import shutil, torch
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("No GPU on this pod. The probe notebooks need one.")
memory = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU: {torch.cuda.get_device_name(0)} | {memory:.0f} GB")
if memory < 40:
    print("WARNING: under 40 GB. The probe forks the whole model, so two "
          "copies plus Adam's state have to fit. Pick a 48 GB card or larger.")
free = shutil.disk_usage("/workspace").free / 1e9
print(f"/workspace free: {free:.0f} GB")
if free < 25:
    print("WARNING: under 25 GB free. Tiny ImageNet is about 1 GB and every "
          "checkpoint this study reads or writes is about 0.5 GB.")
PY

# The image data downloads itself on first use (build_tasks(download=True)).
# The newer notebooks put it in $DATA_DISK/data/tiny-imagenet-200, which is
# /workspace/data by default, and the older ones put it inside the checkout.
# Both sit on the volume, so the next pod does not download it again.
cat <<EOF
Ready. The checkout is at $REPO, reachable from JupyterLab as /workspace/PATH.

If the image does not already run JupyterLab:

  cd $REPO && jupyter lab --allow-root --ip 0.0.0.0 --no-browser

A long notebook is safer run headless, inside tmux, because closing the browser
tab then costs nothing and the output is kept in a file:

  tmux new -s run
  cd $REPO && jupyter nbconvert --to notebook --execute --inplace \\
      --ExecutePreprocessor.timeout=-1 notebooks/58_noise_soak.ipynb
EOF
