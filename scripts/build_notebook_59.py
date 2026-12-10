"""Builds notebooks/59_matched_route_on_the_soaked_models.ipynb from a list of cells."""
import json
from pathlib import Path

C = []
def md(text): C.append(("markdown", text.strip("\n")))
def code(text): C.append(("code", text.strip("\n")))


md(r"""
# 59. The soaked models, read through the other route

## Why this exists

Notebook 58 produced the first hypernetwork in this study that has really lost
plasticity. Over 2,000 steps of memorising shuffled labels, probe accuracy fell
from 43.04 to 36.20 percent, which is 3.1 times the run's own floor, while all
fifteen healthy streams had gone the other way.

The striking part was the indicators. At 2,000 soak steps effective rank fell
from 5.02 to 3.51, srank from 192 to 166, and both dormant fractions rose. All
four agreed with the probe, which had never happened before in this study.

**That reading went through one route, and the route has flipped a result
before.**

Every indicator number in the paper is read through the *fixed* route: the
BatchNorm statistics a freshly built ResNet50 starts with, a running mean of 0
and a running variance of 1 at every layer, the same numbers for every model
however far its weights have travelled. On 20 November, notebook 55 read the
fifteen healthy streams through the *matched* route instead, where each layer's
statistics are measured from the model's own generated weights. Effective rank
turned completely over: falling on 15 of 15 streams became rising on 15 of 15.

So the question this notebook asks is small and sharp:

> Does the soaked model's rank fall survive the route change?

## What it decides

| Matched-route effective rank, 0 to 2,000 soak steps | What follows |
| --- | --- |
| **Falls**, as the fixed route says | The agreement with the probe is a property of the measure, not of the reading route. Stage 2A's result stands and can go in the paper. |
| **Rises**, as it did on all fifteen healthy streams | The agreement belongs to the fixed route. The claim shrinks to a statement about that protocol, and the two routes are measuring different things on damaged models as well as healthy ones. |
| Flat, or the two picture sets disagree | Neither route is reading the damage. Worth knowing before spending GPU hours on more seeds. |

## What this run does and does not do

It **trains nothing**. Three saved models are downloaded, each is read twice,
and the readings are compared. Everything else is held still: the same fixed
reference code, the same 256 held-out pictures per set, the same 2,048
adaptation pictures, batch size 64, and notebook 52's reader arithmetic
unchanged, so these numbers sit beside the published ones directly.

The 3,000-step model is deliberately left out. Its soak loss, its rank readings
and part of the network it generates are not numbers, so there is nothing there
to read through either route.

One stream, `order_A` seed 0, because that is the only stream that has been
soaked. This is a check on a result, not a survey.

## What it costs

Minutes, and no training. Three model downloads of about 539 MB each, then a
few forward passes per model. One model is in memory at a time.

**A T4 is enough.** There is no fork here and no optimiser state, so the large
card notebook 58 needed is not needed again.
""")

md("## 1. Load the code")

code(r'''
from pathlib import Path
import sys, os, json, shutil, subprocess

IN_COLAB = "google.colab" in sys.modules

# The library caches a lot at import time. If a previous cell in this session
# already imported it, a later edit or a different checkout would not take
# effect, and the failure would be silent and confusing.
if any(name == "uncle" or name.startswith("uncle.") for name in sys.modules):
    raise RuntimeError("Restart the runtime before loading the code.")

# This file names a checkout of the repository: it is the ten-group class
# split, which the revised study needs and the older runs do not have.
MARKER = "uncle/task_partition_10x20.json"

# Where a checkout goes when this notebook is opened on its own. Not a mounted
# volume: cloning needs a filesystem where git can set permissions, and a
# network volume usually is not one.
CODE_ROOT = (Path("/content") if IN_COLAB
             else Path(os.environ.get("CODE_ROOT", Path.home())))

# A checkout at or above the working directory wins, so a machine where the
# repository was cloned by hand and Jupyter started inside it is left alone.
REPO = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / MARKER).exists()), None)
if REPO is None:
    REPO = CODE_ROOT / "path-probe"
    try:
        if not REPO.exists():
            subprocess.run(["git", "clone", "https://github.com/sumitasthana/PATH.git", str(REPO)], check=True)
        subprocess.run(["git", "-C", str(REPO), "fetch", "origin"], check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "main"], check=True)
        subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
    except subprocess.CalledProcessError as failed:
        raise RuntimeError(
            f"git failed in {REPO}. Read the git error printed above this. If "
            f"it mentions chmod or permissions, the folder is on a mount git "
            f"cannot write to: set CODE_ROOT in the environment to a folder on "
            f"the machine's own disk, such as /root, and run this cell again.") from failed
    if not (REPO / MARKER).exists():
        raise FileNotFoundError(f"{REPO} has no {MARKER}.")

# Where Tiny ImageNet and the downloaded models go, a few GB together. This
# notebook reads far fewer images than notebook 58, so the directory matters
# less here, but the three model files are 539 MB each and a slow mount is
# still a slow mount.
def data_home():
    """The fastest directory with room for the images and the checkpoints."""
    asked = os.environ.get("DATA_DISK")
    if asked and Path(asked).is_dir():
        return Path(asked)
    shared_memory = Path("/dev/shm")
    if shared_memory.is_dir() and shutil.disk_usage(shared_memory).free > 20e9:
        return shared_memory
    return REPO

DATA_DISK = data_home()

# Asked for by version, not by name. A machine that ships an older boto3 would
# pass a presence check and then fail at R2Store.connect, because the checksum
# settings this project uses need botocore 1.36 or newer. pip is quick when the
# requirement is already met, so this runs every time.
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                "boto3>=1.36", "tqdm"], check=True)
sys.path.insert(0, str(REPO))

import torch
from torch import nn
from torch.func import functional_call
from tqdm.auto import tqdm

from uncle import checkpoint
from uncle.config import Config, PROBE_TASK, study_defaults
from uncle.hypernet import HyperNetwork, build_target
from uncle.plasticity_indicators import (
    SRANK_DELTA, activation_sites, dormant_fraction,
    fixed_image_sets, flatten, reference_code)
from uncle.probe import _features_and_logits
from uncle.storage import R2Store
from uncle.streams import build_tasks
from uncle.tasks import PARTITIONS
from uncle.trainer import UnCLe

HEAD = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
print("Running at:", HEAD)
print("PyTorch:", torch.__version__, "| device:", GPU_NAME)
if DEVICE == "cpu":
    print("No GPU. This reads a ResNet50 twenty-four times over; it wants one.")

# A rented pod is shown every core on the host machine while it rents a
# fraction of them. PyTorch sizes its thread pool from what it can see, so on a
# 128-core host that rents 13 cores it starts 128 threads and spends most of
# its time switching between them rather than working.
def allowed_cores():
    """How many cores this machine may actually use, not how many it can see.

    Three places to look, because different hosts write the limit in different
    files and a missing file is silent. The first is the current cgroup layout,
    the second is the older one, and the third is the set of cores this process
    is pinned to.
    """
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1

CORES = int(os.environ.get("THREADS") or 0) or min(allowed_cores(), 16)
torch.set_num_threads(CORES)
print(f"CPU: using {CORES} threads of {os.cpu_count()} visible cores")

# The same settings every other reading notebook uses. Left off, these let the
# library pick a different matrix algorithm from one call to the next, which
# would put spread into numbers that are supposed to be a property of the model.
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
''')

md("## 2. Settings")

code(r'''
# Where the soaked models live. These names together are what notebook 58 wrote
# under, so changing any of them points this notebook at nothing.
STUDY_ID = "plasticity_loss_hypernet_v1"
SOURCE_STUDY = "plasticity_revised_v1"
START_BOUNDARY = 9
RUN_LABEL = f"noise_soak_from_b{START_BOUNDARY}"
BUCKET = "uncle-experiments"

# The one stream that has been soaked.
READ_ORDER = "order_A"
READ_SEED = 0

# Soak step 0 is the model the stream ended on, before anything was done to it.
# It is the boundary 9 checkpoint, not a rebuilt untrained generator, so all
# three reading points here are files.
#
# 3,000 steps is left out on purpose. The soak diverged somewhere between 2,000
# and 3,000: its loss, both rank readings and part of the generated network are
# not numbers there, so there is nothing for either route to read.
READ_POINTS = [0, 1000, 2000]

# The task each ordering unlearns at the end. Part of what names a run, so the
# rebuilt configuration has to carry it or the checkpoint will refuse to load.
FORGET = {"order_A": "0", "order_B": "4", "order_C": "8"}

# The pictures the indicators are read on. The same 256 every published reading
# in this study used, drawn from the held-out split.
IMAGES_PER_SET = 256

# The pictures the matched statistics are measured on. These come from the
# training split of the nine learned groups, so they do not overlap the 256
# above. 2,048 is 32 batches of 64, enough for a stable mean and variance at
# every layer.
ADAPT_IMAGES = 2048
BATCH_SIZE = 64

# Notebook 58's Table 4, so this run can check itself against the reading it is
# supposed to be re-examining. These are fixed-route effective ranks. The model
# comes from a file and nothing is trained, so a rebuild that is working should
# reproduce them closely. A wide gap means the model being read is not the
# model notebook 58 read, and nothing below it can be trusted.
PUBLISHED_FIXED = {
    ("in_stream", 0): 5.0206, ("in_stream", 1000): 5.6041, ("in_stream", 2000): 3.5086,
    ("probe", 0): 4.9459, ("probe", 1000): 5.6475, ("probe", 2000): 3.5421,
}
GATE_TOLERANCE = 0.02   # 2 percent

DATA_ROOT = DATA_DISK / "data/tiny-imagenet-200"
CACHE = DATA_DISK / "matched-soak"
CACHE.mkdir(parents=True, exist_ok=True)

# One row per model, route and picture set. Written to R2 after every model, so
# a session that dies continues where it stopped instead of downloading three
# half-gigabyte files again.
ROWS_KEY = f"uncle/indicator_protocol/{STUDY_ID}/{RUN_LABEL}/matched_route.jsonl"
print("Reading", READ_ORDER, "seed", READ_SEED, "at soak steps", READ_POINTS)
''')

md("## 3. Connect, and check the models are there")

code(r'''
def secret(name):
    """Read a credential from Colab secrets, or the environment elsewhere."""
    if IN_COLAB:
        from google.colab import userdata
        return userdata.get(name)
    value = os.environ.get(name)
    if value is None:
        env = REPO / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(name + "="):
                    return line.partition("=")[2].strip().strip(chr(34)).strip(chr(39))
    return value


store = R2Store.connect(secret("R2_ENDPOINT"), BUCKET,
                        secret("R2_ACCESS_KEY_ID"), secret("R2_SECRET_ACCESS_KEY"))

# The settings the streams were trained with, read back rather than retyped, so
# the model this notebook rebuilds has the shape its checkpoint expects.
plan = json.loads(store.download(
    f"uncle/indicators/{SOURCE_STUDY}/job2_summary.json", CACHE).read_text(encoding="utf-8"))
CLASSES = plan["classes_per_task"]
print("Streams used learning rate", plan["learning_rate"], "| epochs", plan["epochs"],
      "| batch", plan["batch_size"], "| classes per task", CLASSES)


def model_key(point):
    """Where the model sits after `point` steps of soaking.

    Step 0 is the stream's own boundary 9 checkpoint, which belongs to the
    source study and was written long before the soak existed. Every later
    point was written by notebook 58 under the soak's own run label.
    """
    if point == 0:
        return (f"uncle/checkpoints/{SOURCE_STUDY}/{READ_ORDER}/"
                f"seed_{READ_SEED}/boundary_{START_BOUNDARY}.pt")
    return (f"uncle/checkpoints/{STUDY_ID}/{RUN_LABEL}/{READ_ORDER}/"
            f"seed_{READ_SEED}/soaked_{point}.pt")


# Fail now rather than ten minutes in, if a model this session needs is missing.
missing = [model_key(point) for point in READ_POINTS
           if store.info(model_key(point)) is None]
if missing:
    raise RuntimeError("Missing models:\n" + "\n".join(missing))
print("Every model this session needs is in R2.")
''')

md("## 4. The pictures")

code(r'''
from torch.utils.data import ConcatDataset

STREAM_TASKS = [str(i) for i in range(9)]
needed = tuple(STREAM_TASKS + [PROBE_TASK])
tasks = build_tasks(root=DATA_ROOT, partition_path=PARTITIONS[20],
                    partition_seed=42, include=needed, download=True)
print("Loaded Tiny ImageNet images for", len(needed), "tasks")

# The reading sets. in_stream is pictures from groups the model learned, and
# probe is the held-out group 9 that no model ever trained on. These two have
# agreed to three decimal places throughout the study; they are kept apart
# because a measure that moved on only one of them would mean something
# different from one that moved on both.
sources = {
    "in_stream": ConcatDataset([tasks[name]["test"] for name in STREAM_TASKS]),
    "probe": tasks[PROBE_TASK]["test"],
}
image_sets = fixed_image_sets(sources, count=IMAGES_PER_SET)

# The adaptation set, from the training split of the same nine groups. The
# drawing is seeded inside fixed_image_sets, so every reading point measures
# its statistics on exactly the same pictures and only the model differs.
adapt_source = ConcatDataset([tasks[name]["train"] for name in STREAM_TASKS])
adapt_images = fixed_image_sets({"adapt": adapt_source}, count=ADAPT_IMAGES)["adapt"]

for name, images in image_sets.items():
    print(f"read   {name:<10} {tuple(images.shape)}")
print(f"adapt  {'train':<10} {tuple(adapt_images.shape)}")
''')

md("## 5. Build a model")

code(r'''
def build(point):
    """The soaked model at `point` steps, loaded from its checkpoint.

    The configuration is rebuilt from the same defaults the stream was trained
    with, including the unlearn request, because the request list is part of
    what names the run and the checkpoint refuses a configuration that differs
    anywhere. The weights then come from the file.

    Unlike notebook 55 there is no point that gets rebuilt from a seed. Soak
    step 0 is the boundary 9 model, which is a file like the others.
    """
    settings = study_defaults(READ_ORDER)
    settings["requests"] = settings["requests"] + (("forget", FORGET[READ_ORDER]),)
    config = Config(**settings, seed=READ_SEED,
                    learning_rate=plan["learning_rate"], epochs=plan["epochs"],
                    batch_size=plan["batch_size"],
                    initialization=plan["initialization"], device=DEVICE)
    target = build_target(config)
    hypernet = HyperNetwork(target, config)
    trainer = UnCLe(hypernet, config, target, tasks, progress=False)
    path = store.download(model_key(point), CACHE)
    payload = torch.load(path, map_location=DEVICE, weights_only=False)
    checkpoint.restore(payload, hypernet=hypernet, uncle=trainer)
    del payload
    # The files are half a gigabyte each and three of them will not fit beside
    # the images on a small disk.
    Path(path).unlink(missing_ok=True)
    return target, hypernet, trainer
''')

md(r"""
## 6. The readers

These are notebook 52's and notebook 55's, unchanged, so the numbers this run
produces go through exactly the same arithmetic as the published ones. The only
thing that varies between the two routes is which BatchNorm statistics are
handed to the forward pass.
""")

code(r'''
def rank_pair(matrix, centre):
    """Effective rank and srank of one feature matrix.

    `matrix` has one row per picture and 2048 columns. Setting `centre` to True
    subtracts the average row first.

    Effective rank is the exponential of the entropy of the normalised singular
    values, from Roy and Vetterli 2007. srank counts how many singular values
    are needed to reach 99 percent of their total, from Kumar et al. 2021.

    A soaked generator can grow far enough that the network it writes overflows
    and the matrix comes back holding infinities. The decomposition raises on
    such a matrix, so it is checked first and reported as not-a-number instead,
    the same way the library has done since 2 December.
    """
    if not bool(torch.isfinite(matrix).all()):
        return float("nan"), float("nan")
    work = matrix.double()
    if centre:
        work = work - work.mean(dim=0, keepdim=True)
    values = torch.linalg.svdvals(work)
    total = values.sum()
    if total <= 0:
        return float("nan"), 0
    weights = values / total
    weights = weights[weights > 0]
    effective = float(torch.exp(-(weights * weights.log()).sum()).item())
    shares = torch.cumsum(values, 0) / total
    return effective, int((shares < 1 - SRANK_DELTA).sum().item()) + 1


def mean_share(matrix):
    """How much of the matrix is the one row every picture shares.

    Take the average row, measure its length, and compare that to the length of
    the whole matrix. The square root of the number of rows is there because
    the whole matrix stacks that many rows. The result runs from 0 to 1. Near 1
    means every picture gives almost the same features, which by itself drives
    the uncentred effective rank towards 1 whatever else the model does.
    """
    if not bool(torch.isfinite(matrix).all()):
        return float("nan")
    work = matrix.double()
    norm = float(work.norm())
    if norm <= 0:
        return float("nan")
    return float(work.mean(dim=0).norm() * (work.shape[0] ** 0.5) / norm)


@torch.no_grad()
def measured_buffers(target, trainer, weights):
    """BatchNorm statistics that match these generated weights.

    The study reads every model through `trainer.buffer_template`, which holds
    what a freshly built ResNet50 has: a running mean of 0 and a running
    variance of 1 at every BatchNorm layer, values that never change however
    far the weights travel. This function makes the other reading. It runs the
    generated weights over the adaptation pictures with the BatchNorm layers in
    training mode, so each layer measures the mean and variance its own weights
    actually produce on data from the learned groups.

    Setting `momentum` to None makes each layer keep a plain running average
    over every batch it sees, instead of an exponentially decaying one. The
    result then does not depend on the order the batches arrive in, which an
    exponential average would. The momentum values are put back afterwards.
    """
    buffers = {name: value.detach().clone()
               for name, value in trainer.buffer_template.items()}
    # Start every counter at zero so the running average covers these batches
    # and nothing else.
    for name, value in buffers.items():
        if name.endswith("num_batches_tracked"):
            value.zero_()

    saved = {}
    for name, module in target.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            saved[name] = module.momentum
            module.momentum = None

    was_training = target.training
    target.train()
    try:
        for start in range(0, len(adapt_images), BATCH_SIZE):
            batch = adapt_images[start:start + BATCH_SIZE].to(trainer.device)
            # strict=True means every parameter and buffer must be supplied, so
            # a name that stops matching fails here rather than silently using
            # the module's own value.
            functional_call(target, (weights, buffers), (batch,), strict=True)
    finally:
        target.train(was_training)
        for name, module in target.named_modules():
            if name in saved:
                module.momentum = saved[name]

    # Every BatchNorm layer should have seen every batch. If this fails, the
    # statistics are not an average over the data they claim to describe.
    counted = {int(value.item()) for name, value in buffers.items()
               if name.endswith("num_batches_tracked")}
    expected = (len(adapt_images) + BATCH_SIZE - 1) // BATCH_SIZE
    assert counted == {expected}, (counted, expected)
    return buffers


@torch.no_grad()
def read_dormant(hypernet, target, trainer, images, weights, buffers):
    """The share of units that have gone quiet, for one set of weights and buffers.

    A unit is called dormant when its mean absolute activation is small beside
    the mean over all units at the same place in the network. Sokar et al. 2023
    define it that way and report three cut-offs, which is what the library's
    THRESHOLDS holds. The table below reads two of them, 0.01 and 0.1.

    The counting itself is the library's, so these numbers go through exactly
    the same arithmetic as the published ones. The one difference is that the
    buffers are supplied by the caller instead of always being the fixed
    template, which is the whole point of this notebook.
    """
    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    try:
        def run(reset):
            for start in range(0, len(images), BATCH_SIZE):
                # The sums are keyed by the position of each ReLU call, so the
                # counter has to go back to zero at the start of every batch.
                reset()
                _features_and_logits(hypernet, target, trainer, None,
                                     images[start:start + BATCH_SIZE].to(trainer.device),
                                     weights=weights, buffers=buffers)
        return dormant_fraction(activation_sites(target, run))
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])


@torch.no_grad()
def read_features(hypernet, target, trainer, images, weights, buffers):
    """The classifier's 2048 inputs, for one set of weights and one set of buffers.

    Evaluation mode is forced. A BatchNorm layer left in training mode rescales
    using whatever batch is in front of it, which revives a nearly dead signal
    and hides what is being measured. The previous modes are put back after.
    """
    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    collected = []
    try:
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE].to(trainer.device)
            # task is unused once weights and buffers are both supplied.
            captured, _ = _features_and_logits(hypernet, target, trainer, None,
                                               batch, weights=weights,
                                               buffers=buffers)
            collected.append(captured.float().cpu())
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])
    return torch.cat(collected)
''')

md(r"""
## 7. One model, both routes

`start` is the fixed route, the protocol the whole paper uses. `own` is the
matched route, statistics measured from the model's own generated weights. Both
read the same model, the same reference code and the same pictures, so the only
difference between a `start` row and an `own` row is those statistics.
""")

code(r'''
def read_model(point):
    """Every reading for one soaked model, through both routes."""
    target, hypernet, trainer = build(point)
    try:
        code_vec = reference_code(hypernet)
        weights = hypernet.weights_from_code(code_vec)
        # The size of the generated weights. A soak that damages by growing the
        # weights should show here, and it is one number per model, so there is
        # no reason not to record it.
        norm = float(flatten(hypernet, code_vec)["target"].norm())
        routes = {"start": trainer.buffer_template,
                  "own": measured_buffers(target, trainer, weights)}
        rows = []
        for mode, buffers in routes.items():
            for set_name, images in image_sets.items():
                matrix = read_features(hypernet, target, trainer, images,
                                       weights, buffers)
                assert matrix.shape == (IMAGES_PER_SET, 2048), matrix.shape
                raw_e, raw_s = rank_pair(matrix, centre=False)
                mid_e, mid_s = rank_pair(matrix, centre=True)
                quiet = read_dormant(hypernet, target, trainer, images,
                                     weights, buffers)
                rows.append(dict(
                    study=STUDY_ID, run_label=RUN_LABEL, order=READ_ORDER,
                    seed=READ_SEED, soaked_steps=point,
                    code="reference", buffers=mode, images=set_name,
                    effective_rank=raw_e, srank=raw_s,
                    effective_rank_centred=mid_e, srank_centred=mid_s,
                    mean_share=mean_share(matrix),
                    nonfinite=float((~torch.isfinite(matrix)).double().mean().item()),
                    **quiet, weight_norm=norm,
                    n_images=int(matrix.shape[0]),
                    n_adapt_images=int(len(adapt_images)),
                    code_revision=HEAD, device=GPU_NAME))
        return rows
    finally:
        del trainer, hypernet, target
        import gc
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
''')

md("## 8. Run")

code(r'''
# Resume by identity: a reading point already in the file is skipped. Each
# model is a 539 MB download, so repeating one because a session timed out is
# the only real cost this notebook has.
rows = []
if store.info(ROWS_KEY) is not None:
    text = store.download(ROWS_KEY, CACHE).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    print(f"Resuming: {len({r['soaked_steps'] for r in rows})} reading points already done.")

done = {row["soaked_steps"] for row in rows}
for point in tqdm(READ_POINTS, desc="reading points"):
    if point in done:
        continue
    rows.extend(read_model(point))
    path = CACHE / "matched_route.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    store.upload(path, ROWS_KEY, overwrite=True)
print("Read", len({r['soaked_steps'] for r in rows}), "models.")
''')

md(r"""
## 9. Does this run agree with notebook 58?

The fixed-route readings here come from the same files notebook 58 read, with
nothing trained in between, so they should reproduce its Table 4. If they do
not, the model being read is not the model that produced the result, and the
comparison below means nothing.
""")

code(r'''
WIDTH = 108
def rule(title=None):
    print("=" * WIDTH if title else "-" * WIDTH)
    if title:
        print(title.center(WIDTH))
        print("=" * WIDTH)

def find(point, route, image_set):
    return next((r for r in rows if r["soaked_steps"] == point
                 and r["buffers"] == route and r["images"] == image_set), None)

rule("THE GATE. Fixed-route effective rank against notebook 58's Table 4")
print(f"{'set':>12}{'steps':>8}{'notebook 58':>14}{'here':>12}{'gap':>10}  ok")
print("-" * WIDTH)
gate_ok = True
for (set_name, point), published in sorted(PUBLISHED_FIXED.items()):
    row = find(point, "start", set_name)
    if row is None:
        print(f"{set_name:>12}{point:>8}{published:>14.4f}{'not read':>12}")
        gate_ok = False
        continue
    here = row["effective_rank"]
    gap = abs(here - published) / published if published else float("inf")
    ok = gap <= GATE_TOLERANCE
    gate_ok = gate_ok and ok
    print(f"{set_name:>12}{point:>8}{published:>14.4f}{here:>12.4f}"
          f"{gap:>9.1%}  {'yes' if ok else 'NO'}")
print("-" * WIDTH)
if gate_ok:
    print("The rebuild reproduces notebook 58. The comparison below can be read.")
else:
    print("GATE FAILED. The fixed route does not reproduce notebook 58 on the same")
    print("files, so something other than the reading route differs between the two")
    print("runs. Find that before reading anything below.")
''')

md("## 10. The two routes, side by side")

code(r'''
MEASURES = [("effective_rank", "effective rank", "fall"),
            ("srank", "srank", "fall"),
            ("dormant_0.01", "dormant 0.01", "rise"),
            ("dormant_0.1", "dormant 0.1", "rise")]
ROUTES = [("start", "fixed"), ("own", "matched")]
LAST = READ_POINTS[-1]

def ceiling_bound(field, numbers):
    """True when a measure is pinned against the largest value it can take.

    srank counts singular values, and a matrix of 256 pictures has at most 256
    of them, so an srank near 256 is not a reading about the model: it is the
    measure running out of room. Notebook 52 found exactly this on the matched
    route, 248.2 of 256, and called it untested. Printing "agrees" or
    "DISAGREES" for a number that cannot move is worse than printing nothing.
    """
    return field == "srank" and min(numbers) >= 0.95 * IMAGES_PER_SET


rule(f"THE COMPARISON. {READ_ORDER} seed {READ_SEED}, soak steps {READ_POINTS}")
header = f"{'measure':>16}{'route':>10}{'set':>12}"
for point in READ_POINTS:
    header += f"{point:>12}"
print(header + f"{'change':>12}{'of start':>9}  says")
print("-" * WIDTH)
for field, label, predicted in MEASURES:
    for route, route_label in ROUTES:
        for set_name in image_sets:
            values = [find(point, route, set_name) for point in READ_POINTS]
            if any(v is None for v in values):
                continue
            numbers = [v[field] for v in values]
            change = numbers[-1] - numbers[0]
            # The same absolute change means very different things on two
            # routes whose scales differ by a factor of twenty-seven, so the
            # size relative to where the measure started is printed beside it.
            # Without this column a fall of 1.51 from 5.02 and a fall of 1.52
            # from 136.62 look like the same result.
            share = change / numbers[0] if numbers[0] else float("nan")
            # "agrees" means the measure moved the way a loss of plasticity
            # predicts: ranks down, dormant fractions up. It says nothing about
            # whether the move is large enough to believe.
            moved = (change < 0) if predicted == "fall" else (change > 0)
            if ceiling_bound(field, numbers):
                says = "at ceiling"
            else:
                says = "agrees" if moved else "DISAGREES"
            line = f"{label:>16}{route_label:>10}{set_name:>12}"
            for value in numbers:
                line += f"{value:>12.4f}"
            print(line + f"{change:>+12.4f}{share:>+9.1%}  {says}")
    print("-" * WIDTH)
print("A loss of plasticity predicts the rank measures FALL and the dormant fractions RISE.")
print("The probe fell 43.04 to 36.20 over these same steps, so 'agrees' means the measure")
print("moved the way the probe did. It does NOT mean the move is big enough to believe:")
print("read the 'of start' column and the middle point for that. 'fixed' is the route the")
print("whole paper uses. 'at ceiling' means the measure is pinned against the largest")
print(f"value it can take, which for srank is {IMAGES_PER_SET}, the number of pictures.")
''')

md("## 11. The verdict")

code(r'''
rule("WHAT THIS RUN DECIDES")
fixed = find(LAST, "start", "in_stream")
matched = find(LAST, "own", "in_stream")
first_fixed = find(0, "start", "in_stream")
first_matched = find(0, "own", "in_stream")

if None in (fixed, matched, first_fixed, first_matched):
    print("Not every reading point is finished. Run the cell above again.")
else:
    # The whole path, not just the two ends. A measure that goes down and then
    # back up has not fallen; it has wobbled, and comparing only the endpoints
    # hides that.
    print(f"Effective rank at soak steps {READ_POINTS}, in_stream pictures:")
    shares = {}
    for route, route_label in ROUTES:
        path = [find(point, route, "in_stream")["effective_rank"]
                for point in READ_POINTS]
        change = path[-1] - path[0]
        shares[route] = change / path[0] if path[0] else float("nan")
        drawn = "  ".join(f"{value:8.4f}" for value in path)
        print(f"  {route_label:<8}{drawn}   {change:+8.4f}  {shares[route]:+7.1%}")
        if min(path) < min(path[0], path[-1]):
            print(f"           the middle reading is below both ends, so this is not a"
                  f" steady fall")
    print()

    # Two separate questions, because they have different answers and running
    # them together is how a 1 percent move gets reported as a confirmation.
    print("QUESTION 1: does the matched route flip the sign, as it did on the")
    print("fifteen healthy streams, where a fall on 15 of 15 became a rise on 15 of 15?")
    if shares["own"] < 0:
        print("  NO. Both routes move the same way. The direction is not an artefact")
        print("  of the reading protocol.")
    elif shares["own"] > 0:
        print("  YES. The direction belongs to the fixed route, so the agreement with")
        print("  the probe is a statement about that protocol and not about the measure.")
    else:
        print("  The matched route does not move at all.")
    print()

    print("QUESTION 2: is the matched move the same size?")
    if shares["start"]:
        ratio = shares["own"] / shares["start"]
        print(f"  The fixed route moves {shares['start']:+.1%} of where it started and the")
        print(f"  matched route {shares['own']:+.1%}, a ratio of {ratio:.2f}.")
        if abs(ratio) < 0.25:
            print("  So the damage is plain on one route and nearly invisible on the")
            print("  other. A direction that agrees at a twentieth of the size is not")
            print("  the same finding as one that agrees. With one seed and no repeated")
            print("  readings there is no floor here to say whether a move this small is")
            print("  the model or the measurement.")
        else:
            print("  The two routes move by comparable shares of their own scale, so the")
            print("  size as well as the direction survives the route change.")

print()
if first_fixed and fixed:
    print(f"Weight norm of the generated target weights: "
          f"{first_fixed['weight_norm']:.1f} at 0 steps, {fixed['weight_norm']:.1f} at {LAST}.")
    print("A soak that damages by growing the weights shows here. This is the number the")
    print("3 December record said had to be read to tell a diverged soak from a merely")
    print("large one.")
''')

md(r"""
## What this run cannot say

- **One stream.** `order_A` seed 0 is the only soaked model that exists. The
  healthy comparison set has five seeds across three orders.
- **One soak schedule.** The reading points are the ones notebook 58 happened
  to use, and 2,000 steps became the end point only after the 3,000-step model
  turned out to be unreadable.
- **It does not say which route is right.** It says whether the two agree. Which
  reading is the honest one is an older question and is not settled here.
- **Nothing here is a probe.** Probe accuracy is notebook 58's measurement. This
  run only asks whether the cheap indicators track it under a different
  protocol.
""")

cells = [{"cell_type": t,
          "metadata": {},
          "source": s.splitlines(keepends=True)}
         for t, s in C]
for cell in cells:
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = (Path(__file__).resolve().parents[1] / "notebooks"
       / "59_matched_route_on_the_soaked_models.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, out.stat().st_size, "bytes,", len(cells), "cells")
