"""Builds notebooks/62_noise_soak_all_orders.ipynb from a list of cells."""
import json
from pathlib import Path

C = []
def md(text): C.append(("markdown", text.strip("\n")))
def code(text): C.append(("code", text.strip("\n")))


md(r"""
# 62. The same soak on all three orderings

## Why this exists

Notebook 60 soaked three seeds of `order_A`. All three lost the ability to
learn: the probe fell 8.54, 7.28 and 7.42 points, at 4.2, 2.5 and 4.9 times
each model's own floor. Notebook 61 then read those models through both
BatchNorm routes and found the rank measures failing on both, while the dormant
fractions rose on all three seeds through the matched route.

Everything above is `order_A`. An ordering is the sequence the nine groups are
learned in, and the three orderings in this study also unlearn a different
group at the end: `order_A` unlearns group 0, `order_B` group 4, `order_C`
group 8.

So nothing yet separates two readings of these results:

- this architecture loses plasticity when soaked, or
- `order_A` does.

The healthy side of the study has all three orderings, five seeds each. The
damaged side has one ordering. Until that gap closes, every damaged-model
number is a statement about one task order.

## What this notebook does

It runs the same soak on all nine streams: three orderings, three seeds each.

`order_A` seeds 0, 1 and 2 are already finished and their rows are already in
R2. This notebook writes to the same results file under the same run label, so
those nine model loads and 135 probe runs are skipped on resume and only the
six new streams actually run. The tables then print all nine streams together,
which is the point: the comparison across orderings belongs in one table.

Nothing about the recipe changes. Same soaked group, same 2,000 pictures, same
shuffled labels, same learning rate read back from the training plan, same
probe, same 2,000-step end point fixed before notebook 60 ran.

## What is being soaked, and what is being probed

These are deliberately two different groups.

| | Group | Why |
| --- | --- | --- |
| Soaked on | group 2, already learned | Keeps group 9 untouched |
| Probed on | group 9, held out | Identical to the published streams |

Group 2 works for all three orderings. Every ordering learns it, and no
ordering unlearns it, so the soak never collides with the unlearning step.

## What a noise soak is

A *soak* here means ordinary training, pointed at data with no pattern in it.

We take the images of one group the stream already learned and shuffle their
labels at random. A shuffled label carries no information: picture and answer
have nothing to do with each other. A network cannot find a rule, so the only
thing it can do is memorise, one picture at a time.

Then we train on that, hard, with the stream's own learning rate, for longer
than it takes to memorise the set.

This is not a trick setting invented to break things. It is the published
warm-start result of Ash and Adams (2020): a network that fits noise first is
worse at fitting a clean task afterwards. Dohare et al. (2024) report the same
thing in the continual-learning version.

## What the notebook measures

Before the soak, partway through, and at the end, we stop and ask two
questions of the same model.

**The probe.** Fork a copy of the model, give it the held-out group it has
never seen, train for a fixed 250 steps, score it, throw the copy away. The
score is how well it can still learn something new. This is the same probe, the
same held-out group, the same step budget and the same rate grid the fifteen
published streams used, so the numbers sit next to theirs directly.

**The indicators.** Effective rank, srank and the dormant-unit fractions, read
through the same fixed route the published streams were read through.

## What counts as a pass

Three gates, all fixed before this run.

**The soak gate.** Every stream's training loss on the shuffled labels has to
fall well below chance. A stream that never memorised was never damaged, so its
probe says nothing.

**The plasticity gate.** Probe accuracy at 2,000 steps has to be lower than
probe accuracy before the soak, by more than that stream's own noise floor.

**The agreement gate.** All nine streams have to pass. A split between
orderings is the most interesting outcome available here and gets recorded as a
result, not repaired. The notebook prints the count per ordering as well as
overall, so a split that follows the task order is visible rather than averaged
away.

## What this notebook does not do

It does not read the matched BatchNorm route. It saves every soaked model, and
notebook 61 reads saved models through both routes, so the matched reading for
the six new streams is a separate short run afterwards.

It does not start from boundary 1. The published streams saved boundaries 0, 9
and 10 only.

It does not sweep the soak recipe. One rate, one step count, one soaked group.
A result here is a result for this recipe on three orderings.
""")

md("## 1. Load the code")

code(r'''
from pathlib import Path
import sys, os, json, time, shutil, subprocess

IN_COLAB = "google.colab" in sys.modules

# The library caches a lot at import time. If a previous cell in this session
# already imported it, a later edit or a different checkout would not take
# effect, and the failure would be silent and confusing.
if any(name == "uncle" or name.startswith("uncle.") for name in sys.modules):
    raise RuntimeError("Restart the runtime before loading the code.")

# This file names a checkout of the repository: it is the ten-group class
# split, which the revised study needs and the older runs do not have.
MARKER = "uncle/task_partition_10x20.json"

# Where a checkout goes when this notebook is opened on its own, which is the
# normal case on both Colab and a rented pod. Not a mounted volume: cloning
# needs a filesystem where git can set permissions, and a network volume
# usually is not one. Data files on a volume are fine; it is only git that
# cannot work there.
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

# Where Tiny ImageNet and the downloaded models go, a few GB together.
#
# This is picked rather than configured, because getting it wrong is slow in a
# way that is hard to see. The probe reads 16,000 images per run, one file at a
# time, so the speed of this directory is the speed of the whole notebook. On a
# rented pod /workspace is network storage: measured at 15 images a second on a
# cold read, 66 milliseconds just to open one small file, which turned a one
# hour run into a ten hour one. /dev/shm is memory, and the images are only
# about 400 MB, so memory is where they belong when there is room.
#
# Order: whatever DATA_DISK says, if anything; then memory if there is 20 GB of
# it; then the checkout. Colab has a small /dev/shm and no /workspace, so it
# lands on the checkout, which is what it used before.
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
from torch.utils.data import DataLoader, RandomSampler, Subset
from tqdm.auto import tqdm

from uncle import checkpoint
from uncle.config import Config, PROBE_TASK, study_defaults
from uncle.hypernet import HyperNetwork, build_target
from uncle.plasticity_indicators import (dormancy, fixed_image_sets, ranks,
                                         reference_code)
from uncle.probe import (RandomLabels, best_of_grid, noise_floor, probe_once,
                         snapshot, unchanged)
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
    print("No GPU. This notebook trains a generator and forks it sixty times; it needs one.")

# A rented pod is shown every core on the host machine while it rents a
# fraction of them. PyTorch sizes its thread pool from what it can see, so on a
# 128-core host that rents 13 cores it starts 128 threads and spends most of
# its time switching between them rather than working. Measured on an L40S
# pod: 56 images a second decoded with the default, 2,057 with the pool capped
# at the real number. The limit is read from the cgroup, which is the only
# place the true figure is written.
def allowed_cores():
    """How many cores this machine may actually use, not how many it can see.

    Three places to look, because different hosts write the limit in different
    files and a missing file is silent. The first is the current cgroup layout,
    the second is the older one, and the third is the set of cores this process
    is pinned to. If all three come back empty the honest answer is that we do
    not know, which is what the cap below is for.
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

# A bigger pool than this never helps this notebook and starts to hurt. The CPU
# work here is decoding one small image at a time, not one large parallel
# matrix operation, so extra threads add switching and nothing else. On the pod
# that reported 128 cores for 13 rented, the default pool decoded 56 images a
# second against 2,057 with the pool capped. Set THREADS in the environment to
# override on a machine that really does have the cores.
CORES = int(os.environ.get("THREADS") or 0) or min(allowed_cores(), 16)
torch.set_num_threads(CORES)
print(f"CPU: using {CORES} threads of {os.cpu_count()} visible cores")

# The same settings the other probe notebooks use. Left off, these let the
# library pick a different matrix algorithm from one call to the next, which
# would add spread the noise floor cannot see.
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
''')

md("## 2. Settings")

code(r'''
# The study this belongs to. Stage 1 lived under known_loss_validation_v1 and
# shared no model and no dataset with this work, so this gets its own name and
# starts at v1. The name identifies the study; the version identifies a
# revision of that same study.
STUDY_ID = "plasticity_loss_hypernet_v1"
BUCKET = "uncle-experiments"

# The published streams, whose checkpoints this notebook reads from.
SOURCE_STUDY = "plasticity_revised_v1"

# Names this exact protocol. One label per starting boundary, so a later run
# that soaks from a different starting point cannot quietly share a file with
# this one. Boundary 1 does not exist as a checkpoint yet; see section 9.
START_BOUNDARY = 9
RUN_LABEL = f"noise_soak_2k_from_b{START_BOUNDARY}"

PROBE_KEY = f"uncle/noise_soak/{STUDY_ID}/{RUN_LABEL}.jsonl"
INDICATOR_KEY = f"uncle/noise_soak/{STUDY_ID}/{RUN_LABEL}_indicators.jsonl"
SAVE_EVERY = 10

# All three orderings, three seeds each. order_A is already finished under this
# same run label, so those three streams resume from R2 and only the six new
# ones run. Keeping one results file is deliberate: the comparison across
# orderings is the question, and it belongs in one table.
ORDERS = ["order_A", "order_B", "order_C"]
SEEDS = [0, 1, 2]
RUNS = [(order, seed) for order in ORDERS for seed in SEEDS]

# The task each ordering unlearns at the end. Needed to rebuild a run's
# configuration, because the request list is part of what names the run.
FORGET = {"order_A": "0", "order_B": "4", "order_C": "8"}

# --- the soak --------------------------------------------------------------

# Which group's pictures get their labels shuffled. Group 2 is learned by all
# three orderings, and it is not the group any ordering unlearns, so nothing
# here tangles with the unlearning result. It must not be the probe group, or
# the probe would stop being a test on unseen data.
SOAK_TASK = "2"

# The same 2,000 pictures every time, taken evenly across the twenty classes,
# so a change between two readings can only come from the model.
SOAK_IMAGES = 2000
SPLIT_SEED = 606          # which pictures land in which split
SOAK_LABEL_SEED = 5801    # which wrong label each picture gets, drawn once

# How far the soak runs, and where it stops to be measured. 0 is the model as
# the stream left it, before anything is done to it. 2,000 images at batch 64
# is about 31 steps per pass, so 2,000 steps is roughly 64 passes, past the
# point where a network of this size has memorised 2,000 pictures.
#
# The last entry is the point the run is judged at, and it is 2,000 here
# because notebook 58's soak blew up somewhere past that. It was fixed before
# notebook 60 ran and is unchanged here, so the six new streams are judged by
# a rule that predates their own data.
SOAK_POINTS = [0, 1000, 2000]
SOAK_BATCH = 64

# The stream's own learning rate, read back from the training plan rather than
# typed here. This matters: the soak is ordinary training pointed at noise, not
# a specially destructive setting. A reviewer can check that no dial was turned
# up to make damage more likely.
#
# What trains during a soak is the generator and the soaked task's own 32-number
# code, which is exactly what trains when the stream learns a task.

# --- the probe -------------------------------------------------------------

# Held at the published streams' values, every one of them, so the numbers this
# notebook produces can be put beside the fifteen healthy streams without any
# adjustment. Changing any of these would break that comparison.
PROBE_TASKS = [PROBE_TASK]     # group 9, the held-out group
TRAIN_PER_CLASS = 240          # 4,800 training pictures over twenty classes
VAL_PER_CLASS = 20             # 400 pictures, used only to pick the rate
STEPS = 250
BATCH_SIZE = 64
RATES = [1e-4, 3e-4, 1e-3]
FEATURE_IMAGES = 2000

# Equal counts at every reading point, so the noise floor falls as one over the
# square root of the count and the two ends of the comparison are matched.
REPETITIONS = 5

# --- the indicators --------------------------------------------------------

# The published streams' value. Two sets are read: pictures from the groups the
# stream learned, and pictures from the held-out group. If the held-out set
# collapses while the in-stream set holds, these measures are reporting
# unfamiliar input rather than the health of the network.
IMAGES_PER_SET = 256

# --- where things live -----------------------------------------------------

DATA_ROOT = DATA_DISK / "data/tiny-imagenet-200"
CACHE = DATA_DISK / "noise-soak"
CACHE.mkdir(parents=True, exist_ok=True)
print("Code:", REPO, "| images:", DATA_ROOT, "| downloads:", CACHE)

TOTAL_PROBES = len(RUNS) * len(SOAK_POINTS) * len(RATES) * REPETITIONS
print(f"{len(RUNS)} stream x {len(SOAK_POINTS)} reading points x {len(RATES)} rates "
      f"x {REPETITIONS} repetitions = {TOTAL_PROBES} probe runs")
print(f"At the 0.58 minutes notebook 48's probe runs took, about "
      f"{TOTAL_PROBES * 0.58 / 60:.1f} hours of probing, plus "
      f"{max(SOAK_POINTS)} soak steps and one model download.")
print(f"Soaking {SOAK_TASK} with shuffled labels, probing {PROBE_TASKS[0]}, "
      f"starting from boundary {START_BOUNDARY}.")
''')

md("## 3. Connect to R2")

code(r'''
def secret(name):
    """Read a credential from the environment, a .env file, or Colab secrets.

    The environment comes first so that one way of supplying these works
    everywhere. A missing one stops the notebook here rather than at the first
    upload, hours in.
    """
    value = os.environ.get(name)
    if not value:
        env = REPO / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith(name + "="):
                    value = line.partition("=")[2].strip().strip('"').strip("'")
                    break
    if not value and IN_COLAB:
        from google.colab import userdata
        value = userdata.get(name)
    if not value:
        raise RuntimeError(
            f"Missing secret: {name}. Export it before starting Jupyter, put "
            f"it in {REPO / '.env'}, or add it to Colab's secrets panel.")
    return value


store = R2Store.connect(secret("R2_ENDPOINT"), BUCKET,
                        secret("R2_ACCESS_KEY_ID"), secret("R2_SECRET_ACCESS_KEY"))

# The settings the streams were trained with, read back rather than retyped, so
# the model this notebook rebuilds has the shape its checkpoint expects and the
# soak uses the stream's own learning rate.
plan = json.loads(store.download(
    f"uncle/indicators/{SOURCE_STUDY}/job2_summary.json", CACHE).read_text(encoding="utf-8"))
CLASSES = plan["classes_per_task"]
SOAK_RATE = plan["learning_rate"]
print("Streams used learning rate", plan["learning_rate"], "| epochs", plan["epochs"],
      "| batch", plan["batch_size"], "| classes per task", CLASSES)
print(f"The soak will use that same learning rate, {SOAK_RATE:g}.")

# Stop now if a model this session needs is missing, rather than an hour in.
for order, seed in RUNS:
    key = (f"uncle/checkpoints/{SOURCE_STUDY}/{order}/seed_{seed}/"
           f"boundary_{START_BOUNDARY}.pt")
    if store.info(key) is None:
        raise RuntimeError(f"Missing {key}")
print("Every starting model this session needs is in R2.")
''')

md("## 4. The pictures")

code(r'''
import math

STREAM_TASKS = [str(i) for i in range(9)]
needed = tuple(STREAM_TASKS + [PROBE_TASKS[0]])
tasks = build_tasks(root=DATA_ROOT, partition_path=PARTITIONS[20],
                    partition_seed=42, include=needed, download=True)
print("Loaded Tiny ImageNet pictures for", len(needed), "groups")

if PROBE_TASKS[0] in STREAM_TASKS:
    raise ValueError("The probe group is in the learning stream, so it is not held out.")
if SOAK_TASK not in STREAM_TASKS:
    raise ValueError("The soak group is not one the stream learned, so it has no code.")
if SOAK_TASK == PROBE_TASKS[0]:
    raise ValueError("Soaking the probe group would stop the probe being a test on unseen data.")


def balanced_split(labels, counts, seed):
    """Row numbers for disjoint splits, equal numbers from every class.

    Works on the labels alone, so no picture is read here.
    """
    by_class = {}
    for row, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(row)
    if len(by_class) != CLASSES:
        raise RuntimeError(f"Expected {CLASSES} classes, found {len(by_class)}.")
    stream = torch.Generator().manual_seed(seed)
    splits = [[] for _ in counts]
    for label, rows in sorted(by_class.items()):
        if len(rows) < sum(counts):
            raise RuntimeError(f"Class {label} has {len(rows)} pictures, needs {sum(counts)}.")
        order = [rows[j] for j in torch.randperm(len(rows), generator=stream).tolist()]
        at = 0
        for which, how_many in enumerate(counts):
            splits[which] += order[at:at + how_many]
            at += how_many
    taken = [row for split in splits for row in split]
    assert len(set(taken)) == len(taken), "A picture landed in two splits."
    return splits


# The probe's splits, at the published streams' sizes. The validation split is
# held apart from the test split so the learning rate is never chosen on the
# numbers the result is reported from.
probe_sets = {}
for task in PROBE_TASKS:
    base = tasks[task]["train"]
    train_rows, val_rows = balanced_split(
        [base[i][1] for i in range(len(base))],
        [TRAIN_PER_CLASS, VAL_PER_CLASS], SPLIT_SEED)
    probe_sets[task] = {"train": Subset(base, train_rows),
                        "val": Subset(base, val_rows),
                        "test": tasks[task]["test"]}
    print(f"probe group {task}: {len(train_rows)} train, {len(val_rows)} validation, "
          f"{len(probe_sets[task]['test'])} test")

# The soak set: the same pictures every time, their real labels thrown away and
# replaced by one fixed random draw. One draw shared by every reading point. A
# fresh draw would make the points incomparable, because an easier draw would
# read as more capacity to change.
per_class, remainder = divmod(SOAK_IMAGES, CLASSES)
if remainder:
    raise ValueError(f"{SOAK_IMAGES} pictures do not divide evenly over {CLASSES} classes.")
soak_base = tasks[SOAK_TASK]["train"]
soak_rows, = balanced_split(
    [soak_base[i][1] for i in range(len(soak_base))], (per_class,), SPLIT_SEED)
soak_set = RandomLabels(Subset(soak_base, soak_rows), CLASSES, SOAK_LABEL_SEED)

# Chance is the loss a model gets for guessing evenly among twenty classes. The
# soak has to end far below this, or it never memorised anything.
CHANCE_LOSS = math.log(CLASSES)
print(f"soak group {SOAK_TASK}: {len(soak_set)} pictures, {per_class} per class, "
      f"labels shuffled with seed {SOAK_LABEL_SEED}")
print(f"Chance for {CLASSES} classes is ln({CLASSES}) = {CHANCE_LOSS:.3f}. "
      f"The soak has to end well below that.")

# The fixed picture sets the indicators are read on, at the published streams'
# count and from the same sources, so the readings sit on their scale.
from torch.utils.data import ConcatDataset

image_sets = fixed_image_sets({
    "in_stream": ConcatDataset([tasks[name]["test"] for name in STREAM_TASKS]),
    "probe": tasks[PROBE_TASKS[0]]["test"],
}, count=IMAGES_PER_SET)
for name, pictures in image_sets.items():
    print(f"indicator set {name:<10} {tuple(pictures.shape)}")
''')

md("## 5. Build a model")

code(r'''
def build(order, seed):
    """The model this stream had at the starting boundary.

    The configuration is rebuilt from the same defaults the stream was trained
    with, including the unlearn request, because the request list is part of
    what names the run. The weights then come from the checkpoint.
    """
    settings = study_defaults(order)
    settings["requests"] = settings["requests"] + (("forget", FORGET[order]),)
    config = Config(**settings, seed=seed,
                    learning_rate=plan["learning_rate"], epochs=plan["epochs"],
                    batch_size=plan["batch_size"],
                    initialization=plan["initialization"], device=DEVICE)
    target = build_target(config)
    hypernet = HyperNetwork(target, config)
    trainer = UnCLe(hypernet, config, target, tasks, progress=False)
    key = (f"uncle/checkpoints/{SOURCE_STUDY}/{order}/seed_{seed}/"
           f"boundary_{START_BOUNDARY}.pt")
    payload = torch.load(store.download(key, CACHE), map_location=DEVICE,
                         weights_only=False)
    checkpoint.restore(payload, hypernet=hypernet, uncle=trainer)
    # A checkpoint carries bookkeeping as well as weights: which groups have
    # been seen, what was forgotten, how long each stage cost. The soaked model
    # is saved in the same format so Stage 3 can load it like any other
    # checkpoint, so those fields are carried through unchanged rather than
    # invented. Only the weights are ours to change.
    meta = {field: payload[field] for field in
            ("history", "seen", "forgotten", "previous", "costs", "setup_seconds")}
    del payload
    return target, hypernet, trainer, config, meta


def save_soaked(path, config, hypernet, trainer, meta):
    """Write the soaked model in the study's own checkpoint format."""
    checkpoint.save(path, config=config, hypernet=hypernet, uncle=trainer,
                    history=meta["history"], seen=meta["seen"],
                    forgotten=meta["forgotten"], previous=meta["previous"],
                    costs=meta["costs"], setup_seconds=meta["setup_seconds"])


def soaked_key(order, seed, point):
    """Where the model sits after `point` steps of soaking.

    Saved at every reading point for two reasons. A session that dies partway
    through resumes from the last one instead of soaking again. And the
    separation test in Stage 3 needs these damaged models as files.
    """
    return (f"uncle/checkpoints/{STUDY_ID}/{RUN_LABEL}/{order}/"
            f"seed_{seed}/soaked_{point}.pt")
''')

md("## 6. The soak")

code(r'''
def soak(hypernet, target, trainer, *, steps, learning_rate, seed, bar=None):
    """Train on the shuffled labels and KEEP the change.

    This is the one place in the study where training is not forked and thrown
    away. The probe copies the model, trains the copy and discards it. This
    does the opposite on purpose: the damage is the point.

    What trains is the generator and the soaked group's own 32-number code,
    which is exactly what trains when the stream learns a group normally. The
    loop below is the same loop the probe uses, with the restore removed.

    Returns the loss averaged over the last fifty steps, which is how well the
    model has memorised the shuffled labels by the end of this stretch.
    """
    code_vector = hypernet.task_codes[SOAK_TASK]
    trainable = [*hypernet.generator_parameters(), code_vector]
    hypernet.requires_grad_(False)
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(trainable, lr=learning_rate)

    # Sampling with replacement for a fixed number of steps, the way the probe
    # does, so the budget is the same whatever the set's size.
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        soak_set, batch_size=SOAK_BATCH,
        sampler=RandomSampler(soak_set, replacement=True,
                              num_samples=steps * SOAK_BATCH, generator=generator))

    hypernet.train()
    target.train()
    buffers = trainer.task_buffers[SOAK_TASK]
    losses = []
    step = 0
    for images, labels in loader:
        step += 1
        images, labels = images.to(trainer.device), labels.to(trainer.device)
        weights = hypernet.weights_for(SOAK_TASK)
        logits = functional_call(target, (weights, buffers), (images,), strict=True)
        loss = nn.functional.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite soak loss at step {step}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if bar is not None:
            bar.update(1)
            if step % 50 == 0:
                bar.set_postfix_str(f"soak loss {sum(losses[-50:]) / 50:.3f}")
        if step >= steps:
            break
    return sum(losses[-50:]) / len(losses[-50:])


def read_indicators(hypernet, target, trainer):
    """Effective rank, srank and the dormant fractions, the published route.

    Read through the reference code and the clean batch-normalisation
    statistics, which is the route the fifteen published streams were read
    through, so these numbers sit beside theirs. Nothing is changed and nothing
    is left behind.
    """
    reference = reference_code(hypernet)
    record = ranks(hypernet, target, trainer, image_sets, reference, batch_size=64)
    record.update(dormancy(hypernet, target, trainer, image_sets, reference,
                           batch_size=64))
    return record


def probe_seed(task, repetition):
    """Fixes the batch order and the fresh code the probe starts from.

    Depends on the group and the repetition, never on the reading point, so two
    points differ only by the state of the model being probed. Repetitions have
    to differ in the starting code as well as the batch order, or the spread
    they measure is too small and the floor built from it lets anything through.
    """
    return 12345 + 1000 * repetition + (int(task) if task.isdigit() else 99)
''')

md("## 7. Run it")

code(r'''
def identity(run):
    """Everything that makes one probe run different from another."""
    return (run["order"], run["seed_label"], run["soaked_steps"],
            run["task"], run["learning_rate"], run["repetition"])


def load_jsonl(key, name):
    """Read a saved results file back, so a new session does not repeat work."""
    rows = []
    if store.info(key) is not None:
        saved = store.download(key, CACHE)
        for line in saved.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Skipped one unreadable line at the end of the saved {name} file.")
        print(f"Resuming: {len(rows)} {name} rows already finished.")
    else:
        print(f"Starting fresh: no {name} file in R2 yet.")
    return rows


results = load_jsonl(PROBE_KEY, "probe")
indicator_rows = load_jsonl(INDICATOR_KEY, "indicator")

PROBE_PARTIAL = CACHE / f"{RUN_LABEL}_probe_partial.jsonl"
INDICATOR_PARTIAL = CACHE / f"{RUN_LABEL}_indicator_partial.jsonl"
PROBE_PARTIAL.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
INDICATOR_PARTIAL.write_text("".join(json.dumps(r) + "\n" for r in indicator_rows),
                             encoding="utf-8")
done = {identity(r) for r in results}
indicator_done = {(r["order"], r["seed_label"], r["soaked_steps"]) for r in indicator_rows}
new_runs = 0


def accuracies_at(order, seed, point):
    """One test accuracy per repetition, after the rate is chosen.

    The rate is chosen on the validation split, which the probe never trained
    on and which is held apart from the test split the number comes from.
    """
    out = []
    for rep in range(REPETITIONS):
        runs = [r for r in results
                if r["order"] == order and r["seed_label"] == seed
                and r["soaked_steps"] == point and r["repetition"] == rep]
        if runs:
            out.append(best_of_grid(runs, endpoint="E2")["test_accuracy"])
    return out


def probe_at(order, seed, point, target, hypernet, trainer):
    """Every rate and repetition at one reading point. The model is unchanged."""
    global new_runs
    task = PROBE_TASKS[0]
    todo = [(rate, rep) for rate in RATES for rep in range(REPETITIONS)
            if (order, seed, point, task, rate, rep) not in done]
    if not todo:
        print(f"  probe at {point} steps: already finished")
        return

    # Taken after the soak, so this checks the probes against the model as it
    # is now, not as it was before the soak.
    reference = snapshot(hypernet, trainer)
    bar = tqdm(todo, desc=f"  probe at {point} steps", unit="run", leave=False)
    for rate, rep in bar:
        bar.set_postfix_str(f"lr={rate:g} rep {rep + 1}")
        started = time.perf_counter()
        run = probe_once(
            hypernet, target, trainer, task=task,
            train_set=probe_sets[task]["train"], test_set=probe_sets[task]["test"],
            validation_set=probe_sets[task]["val"],
            steps=STEPS, learning_rate=rate, batch_size=BATCH_SIZE,
            seed=probe_seed(task, rep), feature_images=FEATURE_IMAGES)
        # A probe forks and discards. If it changed the model, every later
        # reading in this session is measuring something that has moved, and
        # the soak would no longer be the only thing that damaged it.
        if not unchanged(hypernet, reference):
            raise RuntimeError("A probe changed the model. Stop and fix this "
                               "before trusting anything.")
        run.update(order=order, seed_label=seed, soaked_steps=point, endpoint="E2",
                   repetition=rep, minutes=(time.perf_counter() - started) / 60,
                   device=GPU_NAME, run_label=RUN_LABEL, code_revision=HEAD,
                   start_boundary=START_BOUNDARY, soak_task=SOAK_TASK,
                   train_images=len(probe_sets[task]["train"]))
        results.append(run)
        done.add(identity(run))
        with PROBE_PARTIAL.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(run) + "\n")
        new_runs += 1
        if new_runs % SAVE_EVERY == 0:
            store.upload(PROBE_PARTIAL, PROBE_KEY, overwrite=True)
    bar.close()
    del reference
    store.upload(PROBE_PARTIAL, PROBE_KEY, overwrite=True)


def indicators_at(order, seed, point, target, hypernet, trainer, soak_loss):
    """Read the indicators once at this point, if they are not already saved."""
    if (order, seed, point) in indicator_done:
        print(f"  indicators at {point} steps: already finished")
        return
    row = read_indicators(hypernet, target, trainer)
    row.update(order=order, seed_label=seed, soaked_steps=point,
               soak_loss=soak_loss, run_label=RUN_LABEL, code_revision=HEAD,
               start_boundary=START_BOUNDARY, soak_task=SOAK_TASK)
    indicator_rows.append(row)
    indicator_done.add((order, seed, point))
    with INDICATOR_PARTIAL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    store.upload(INDICATOR_PARTIAL, INDICATOR_KEY, overwrite=True)


began = time.perf_counter()
for order, seed in RUNS:
    print(f"\n{order} seed {seed}, starting from boundary {START_BOUNDARY}")

    # Resume: pick up from the furthest soak point already saved, so a session
    # that stopped partway does not soak the same steps twice. Nothing saved
    # means the model comes from the published stream's own checkpoint.
    saved = [p for p in SOAK_POINTS
             if p > 0 and store.info(soaked_key(order, seed, p)) is not None]
    restored_at = max(saved) if saved else 0

    target, hypernet, trainer, config, meta = build(order, seed)
    if restored_at > 0:
        payload = torch.load(store.download(soaked_key(order, seed, restored_at), CACHE),
                             map_location=DEVICE, weights_only=False)
        checkpoint.restore(payload, hypernet=hypernet, uncle=trainer)
        del payload
        print(f"  resumed from a model already soaked for {restored_at} steps")

    bar = tqdm(total=max(SOAK_POINTS), desc=f"  soaking {order} s{seed}",
               unit="step", initial=restored_at)
    last_loss = float("nan")
    try:
        for point in SOAK_POINTS:
            if point > restored_at:
                # Each stretch gets its own seed, so the batch order of the
                # second thousand steps does not repeat the first thousand.
                last_loss = soak(hypernet, target, trainer,
                                 steps=point - restored_at, learning_rate=SOAK_RATE,
                                 seed=SOAK_LABEL_SEED + point, bar=bar)
                restored_at = point
                path = CACHE / f"soaked_{order}_s{seed}_{point}.pt"
                save_soaked(path, config, hypernet, trainer, meta)
                store.upload(path, soaked_key(order, seed, point), overwrite=True)
                path.unlink(missing_ok=True)
            indicators_at(order, seed, point, target, hypernet, trainer, last_loss)
            probe_at(order, seed, point, target, hypernet, trainer)
    finally:
        bar.close()
        del trainer, hypernet, target, config, meta
        import gc
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

print(f"\nFinished in {(time.perf_counter() - began) / 3600:.1f} hours. "
      f"{len(results)} probe runs in total.")
''')

md(r"""
## 8. Results

**Table 1** is probe accuracy at each reading point. Higher is better. This is
the same probe, on the same held-out group, with the same step budget the
fifteen published streams used, so these numbers can be read beside theirs.

**Table 2** is the decision. It compares the end of the soak against the model
before the soak, which is the same model measured the same way, and asks
whether the fall is bigger than the noise floor.

**Table 3** is the soak's own training loss, which says whether the model ever
memorised the shuffled labels. Read this one first. If the loss sits near
chance, nothing was done to the model and the rest of the run says nothing.

**Table 4** is the indicators, on both picture sets, at every reading point.
""")

code(r'''
import statistics

WIDTH = 100


def rule(title):
    print(f"\n{title}\n" + "-" * WIDTH)


print("=" * WIDTH)
print(f"NOISE SOAK, {STUDY_ID}, {RUN_LABEL}".center(WIDTH))
print(f"{len(results)} probe runs | soaked group {SOAK_TASK} with shuffled labels, "
      f"probed group {PROBE_TASKS[0]}".center(WIDTH))
print("=" * WIDTH)

rule("TABLE 1. Probe accuracy at each reading point. HIGHER IS BETTER.")
print(f"{'stream':>16}" + "".join(f"{(str(p) + ' steps'):>14}" for p in SOAK_POINTS))
print("-" * WIDTH)
for order, seed in RUNS:
    cells = []
    for point in SOAK_POINTS:
        values = accuracies_at(order, seed, point)
        cells.append(f"{statistics.mean(values):>14.4f}" if values else f"{'--':>14}")
    print(f"{order + '_seed' + str(seed):>16}" + "".join(cells))
print("-" * WIDTH)
print(f"Chance for {CLASSES} classes is {1 / CLASSES:.2f}. Each cell is the mean of "
      f"{REPETITIONS} forks, each the")
print("best of three learning rates chosen on a validation split the fork never trained on.")
print("0 steps is the model as the stream left it, before anything was done to it.")

rule("TABLE 2. The decision, end of the soak against the model before it")
print(f"{'stream':>16}{'before':>10}{'after':>10}{'change':>10}{'floor':>10}"
      f"{'times':>8}  verdict")
print("-" * WIDTH)
rows = []
first, last = SOAK_POINTS[0], SOAK_POINTS[-1]
for order, seed in RUNS:
    before, after = accuracies_at(order, seed, first), accuracies_at(order, seed, last)
    if len(before) < 2 or len(after) < 2:
        print(f"{order + '_seed' + str(seed):>16}  not finished")
        continue
    mean_before, mean_after = statistics.mean(before), statistics.mean(after)
    change = mean_after - mean_before
    spread = statistics.stdev(before)
    floor = noise_floor(spread, spread, len(before), len(after))
    times = abs(change) / floor if floor > 0 else float("inf")
    # The soak gate comes first. A model that never memorised the shuffled
    # labels was never damaged, so a flat probe says nothing about the
    # architecture and everything about the step budget.
    soak_row = next((r for r in indicator_rows
                     if r["order"] == order and r["seed_label"] == seed
                     and r["soaked_steps"] == last), None)
    soak_loss = soak_row["soak_loss"] if soak_row else float("nan")
    # A loss that is not a number is a different failure from a loss that
    # stayed near chance, and saying "never memorised" for it would state the
    # opposite of what happened. A soak diverges by fitting the noise too hard,
    # so the earlier reading points usually show it memorising first. The run
    # is still void, because the end point it was supposed to be judged at has
    # no usable model behind it.
    diverged = math.isnan(soak_loss)
    memorised = soak_loss < CHANCE_LOSS - 0.20
    verdict = ("VOID, the soak diverged, no finite loss at the end point" if diverged else
               "VOID, the soak never memorised" if not memorised else
               "PLASTICITY LOSS" if change < -floor else
               "more capacity to learn, not less" if change > floor else
               "NO FINDING, inside the floor")
    rows.append({"order": order, "seed": seed, "before": mean_before,
                 "after": mean_after, "change": change, "noise_floor": floor,
                 "soak_loss": soak_loss, "memorised": bool(memorised),
                 "diverged": bool(diverged), "verdict": verdict})
    print(f"{order + '_seed' + str(seed):>16}{mean_before:>10.4f}{mean_after:>10.4f}"
          f"{change:>+10.4f}{floor:>10.4f}{times:>8.1f}  {verdict}")
print("-" * WIDTH)
print("floor: five forks of ONE model on ONE task, so it measures fork-to-fork wobble only.")
print("With three reading points there are too few middle points to fit a drift band, so")
print("this run has one yardstick where notebook 57 had two. Treat the margin as generous.")
# The agreement gate. Nine streams either say the same thing or they do not,
# and a split is a result in its own right, not a run to be repaired. The
# count is printed per ordering as well as overall, because a split that
# follows the task order means something different from one scattered across
# seeds, and an overall count cannot tell the two apart.
void = [r for r in rows if r["verdict"].startswith("VOID")]
fell = [r for r in rows if r["verdict"] == "PLASTICITY LOSS"]
if void:
    print(f"\nVOID: {len(void)} of {len(rows)} streams. Read Table 3 before anything")
    print("else: a stream whose soak never memorised, or blew up, says nothing either way.")
elif rows:
    changes = [r["change"] for r in rows]
    spread = f", spread {statistics.stdev(changes):.4f}" if len(changes) > 1 else ""
    print(f"\n{len(fell)} of {len(rows)} streams show plasticity loss. "
          f"Mean change {statistics.mean(changes):+.4f}{spread}.")
    print()
    print(f"{'ordering':>10}{'fell':>7}{'of':>4}{'streams':>9}{'mean change':>14}")
    print("-" * WIDTH)
    per_order = {}
    for order in ORDERS:
        here = [r for r in rows if r["order"] == order]
        if not here:
            continue
        hits = sum(r["verdict"] == "PLASTICITY LOSS" for r in here)
        per_order[order] = (hits, len(here))
        mean_here = statistics.mean(r["change"] for r in here)
        print(f"{order:>10}{hits:>7}{'of':>4}{len(here):>9}{mean_here:>+14.4f}")
    print("-" * WIDTH)
    if len(fell) == len(rows):
        print("\nGATE PASSED on every stream. The damage repeats across seeds and across")
        print("task orders, so it is a property of the architecture under this recipe and")
        print("not of one ordering. Stage 3's damaged arm covers the same ground as the")
        print("healthy one.")
    elif fell and all(hits in (0, total) for hits, total in per_order.values()):
        print("\nSPLIT BY ORDERING. Every stream inside an ordering agrees, and the")
        print("orderings disagree with each other. That is the most informative outcome")
        print("available here: whatever decides it travels with the task order, not with")
        print("the seed. Record which orderings fell before changing anything.")
    elif fell:
        print("\nSPLIT WITHIN AN ORDERING. Some streams lose plasticity and some do not,")
        print("and the split does not follow the task order. Record which streams fell and")
        print("by how much. Do not add seeds until the answer comes out even; that is")
        print("fishing.")
    else:
        print("\nGATE NOT PASSED on any stream: the models memorised pure noise and still")
        print("learn as well as before. That is a statement about the architecture, not a")
        print("failed run. Record it and move to the overtraining ladder.")

rule("TABLE 3. Did the soak memorise the shuffled labels? READ THIS FIRST.")
print(f"{'stream':>16}{'steps':>10}{'soak loss':>12}{'chance':>10}  memorised")
print("-" * WIDTH)
for row in sorted(indicator_rows, key=lambda r: (r["order"], r["seed_label"], r["soaked_steps"])):
    if row["soaked_steps"] == 0:
        continue
    loss = row.get("soak_loss", float("nan"))
    # Same three-way split as the verdict: memorised, did not, or blew up.
    flag = ("DIVERGED" if math.isnan(loss) else
            "yes" if loss < CHANCE_LOSS - 0.20 else "NO")
    print(f"{row['order'] + '_seed' + str(row['seed_label']):>16}"
          f"{row['soaked_steps']:>10}{loss:>12.4f}{CHANCE_LOSS:>10.3f}  {flag}")
print("-" * WIDTH)
print("This is training loss on pictures whose labels were shuffled, averaged over the last")
print("fifty steps of each stretch. There is no pattern to find, so a low loss means the")
print("model memorised the set. A loss near chance means the soak did nothing.")
print("DIVERGED means the loss stopped being a number, so the model at that point")
print("cannot be read and every reading taken at it is void.")

rule("TABLE 4. The indicators at each reading point")
MEASURES = [("effective_rank", "down"), ("srank", "down"),
            ("dormant_0.01", "up"), ("dormant_0.1", "up")]
print(f"{'measure':>16}{'set':>12}{'stream':>16}"
      + "".join(f"{(str(p)):>12}" for p in SOAK_POINTS))
print("-" * WIDTH)
for measure, expected in MEASURES:
    for image_set in ("in_stream", "probe"):
        key = f"{measure}_{image_set}"
        for order, seed in RUNS:
            cells = []
            for point in SOAK_POINTS:
                row = next((r for r in indicator_rows
                            if r["order"] == order and r["seed_label"] == seed
                            and r["soaked_steps"] == point), None)
                value = row.get(key) if row else None
                cells.append(f"{value:>12.4f}" if value is not None else f"{'--':>12}")
            print(f"{measure:>16}{image_set:>12}{order + '_s' + str(seed):>16}"
                  + "".join(cells))
print("-" * WIDTH)
print("A loss of plasticity predicts the rank measures FALL and the dormant fractions RISE.")
print("in_stream is pictures from the groups the stream learned; probe is the held-out group.")
print("These are read through the fixed route the published streams used, so they can be put")
print("beside the fifteen healthy streams directly. The matched route is not read here;")
print("notebook 59 reads the models this run saves, through both routes.")

summary = CACHE / f"{RUN_LABEL}_summary.json"
summary.write_text(json.dumps(
    {"study": STUDY_ID, "run_label": RUN_LABEL, "code_revision": HEAD,
     "source_study": SOURCE_STUDY, "start_boundary": START_BOUNDARY,
     "soak_task": SOAK_TASK, "soak_points": SOAK_POINTS, "soak_rate": SOAK_RATE,
     "soak_images": SOAK_IMAGES, "soak_label_seed": SOAK_LABEL_SEED,
     "probe_task": PROBE_TASKS[0], "probe_steps": STEPS, "rates": RATES,
     "repetitions": REPETITIONS, "chance_loss": CHANCE_LOSS,
     "decisions": rows, "indicators": indicator_rows}, indent=2) + "\n",
    encoding="utf-8")
store.upload(summary, f"uncle/noise_soak/{STUDY_ID}/{RUN_LABEL}_summary.json",
             overwrite=True)
print(f"\nSummary written to uncle/noise_soak/{STUDY_ID}/{RUN_LABEL}_summary.json")
''')

md(r"""
## 9. What this leaves

| Question | Where it stands |
| --- | --- |
| Does a pass on all nine finish the damaged arm? | For this recipe, yes. Nine streams across three orderings is the same breadth the healthy side has in orderings, though the healthy side has five seeds each and this has three. |
| What does a split by ordering mean? | That whatever decides the outcome travels with the task order. The three orderings differ in the sequence of groups and in which group is unlearned at the end, so a split names those two as the only candidates and is worth more than a clean pass. |
| Why reuse notebook 60's results file? | The recipe is identical and the end point was fixed before notebook 60 ran, so the nine streams are one experiment. Splitting them across two files would mean comparing orderings across two tables, and resume would re-soak order_A for nothing. |
| Why three seeds and not five? | Three is what notebooks 57 and 60 used. Five across three orderings would be fifteen soaks and 675 probe runs. |
| Is the floor still the right yardstick? | It measures fork-to-fork wobble on one model. With nine streams the printed spread of the changes is a much better look at run-to-run wobble than notebook 60's three could give. |
| Does the soak recipe matter? | Almost certainly. One rate, one step count, one soaked group, none of them swept. |
| Why soak group 2 for every ordering? | Every ordering learns it and no ordering unlearns it, so the soak never collides with the unlearning step and the same group can be used throughout. |
| Can the saved models be reused? | Yes. This run leaves 27 damaged models, three per stream, and notebook 61 reads saved models through both BatchNorm routes. |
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
        "colab": {"provenance": [], "gpuType": "A100"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "62_noise_soak_all_orders.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, out.stat().st_size, "bytes,", len(cells), "cells")
