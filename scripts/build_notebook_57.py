"""Builds notebooks/57_known_loss_regime_permuted_mnist.ipynb from a list of cells."""
import json
from pathlib import Path

C = []
def md(text): C.append(("markdown", text.strip("\n")))
def code(text): C.append(("code", text.strip("\n")))


md(r"""
# 57. Can our measuring code see a loss of plasticity, and can it see the absence of one?

## Why this exists

The paper reports that three no-training diagnostics say the model is losing
the ability to learn while the direct probe says it is gaining. *Plasticity*
means the ability to learn a new task. *Loss of plasticity* means that ability
getting worse as more tasks arrive.

In all fifteen published streams the probe goes up. So we have only ever
watched the diagnostics in a healthy setting. We have shown they raise a false
alarm. We have never shown what they do when plasticity really is lost, and a
reviewer cannot tell a useless diagnostic from a healthy network on that
evidence.

Before building a damaged hypernetwork, we have to know our own tools work.
This notebook takes a setting where other people report a loss of plasticity,
runs **our** probe and **our** indicator readers on it, and asks whether they
see it.

This is a test of the measuring code, not of the hypernetwork. If it fails,
every null result in the paper is uninterpretable, which is why it runs first.

## Two arms, which is what makes this a test and not a demonstration

The first version of this notebook ran one arm, and three seeds all showed a
loss of plasticity with all four indicators moving the way a loss predicts.
That looked like a pass. It is only half an answer.

The problem: the probe fell and the indicators fell, and nothing in that run
says the indicators would not have fallen anyway. Every long training run
drifts. A measure that falls in **any** 200-task stream, healthy or not, would
produce exactly the table we got.

So this notebook runs the same stream twice.

| Arm | What it is | What the probe should do |
| --- | --- | --- |
| `plain` | No regulariser. The recipe loss of plasticity is reported under. | Fall |
| `l2_init` | A pull back towards the weights the network started with | Stay flat |

Pulling weights back towards their starting values is a published way to keep a
network able to learn (Kumar et al., 2023). The two arms share everything else:
the same pixel shuffles, the same images, the same probe, the same readers.

Now the indicators have a real test. The question is not "do they agree with
the probe" but "do they tell the two arms apart":

| | Probe fell (`plain`) | Probe flat (`l2_init`) |
| --- | --- | --- |
| Indicator fell | hit | **false alarm** |
| Indicator held | **miss** | correct pass |

If an indicator falls in both arms, a fall carries no information about which
arm a model came from. That is a complete result on its own, in a setting with
no batch normalisation anywhere to argue about.

## What it measures

**1. Does our probe see a loss that is already published?**

The probe forks the model, trains the copy on a task it has never seen for a
fixed budget, records the accuracy, and throws the copy away. We run it at
eleven points through a 200-task stream.

**2. Does our stream reproduce the published curve?**

Separate question, and the first version of this notebook never asked it. The
published readout is the network's own accuracy on each task **as it learns
that task**, falling as tasks go by. We now record it. Validating that our
probe falls is not the same as showing our stream behaves like the one in the
paper the recipe came from.

**3. Do the indicators separate the two arms?**

Effective rank, srank and the dormant-unit fraction are read at the same
eleven points in both arms, with no training.

**4. Does the noise floor behave at a known answer?**

Two yardsticks are printed, not one. See section 7.

## The setting, and why this one

Permuted MNIST. Each task shuffles the 784 pixel positions with a fixed random
pattern, so the pictures carry the same ten digits arranged a different way
every time. It is the cheapest setting where a loss of plasticity is reported,
and the whole run takes minutes rather than hours.

The network is a small fully connected net: 784 inputs, two hidden layers of
100 units, ten outputs. It has **no batch normalisation layer**. That is
deliberate. The paper's main result is that the batch-normalisation statistics
a reading is taken through decide the direction of travel. Here there are no
such statistics, so nothing in this notebook can be blamed on that artifact.

The features read for the rank measures are the 100 numbers entering the
final layer, on 256 fixed images, which is a 256 by 100 matrix. The ceiling for
both rank measures is therefore 100, the narrower of the two sides. The earlier
2,000-unit run matched the paper's 256 by 2,048 shape, which put srank at 247
against a ceiling of 256 with almost no room to fall. Narrowing trades that
shape match for a measurement that can actually move.

## What stays at the paper's values

The probe procedure: fork a copy, train it for a fixed budget, keep the best of
three learning rates on a validation split, report accuracy on a test split,
repeat five times at every point. The noise floor formula. The indicator code,
imported from `uncle` unchanged rather than rewritten here.

## What changes, and why

Everything about the model and the data. That is the point: this is a
different setting, chosen because somebody else already found a loss of
plasticity in it.

Three choices worth flagging.

**The reference point is task 20, not task 0.** Task 0 is the untrained
network. Comparing the end of a stream against an untrained network mixes two
different things: the effect of having learned 200 tasks, which we want, and
the difference between an untrained network and a trained one, which we do not.
Almost any trained network beats a random one, so a task-0 reference is biased
towards finding no loss. Task 20 is the first reading point where the network
is a working learner, and a loss of plasticity is a working learner getting
worse. Task 0 is still recorded, for comparison with the paper's own endpoint,
and it never decides the gate.

**Each seed draws its own pixel shuffles and its own image subsets.** The first
version shared one set of shuffles across all three seeds, so the seeds differed
only in how the network was initialised and the order batches arrived. They
were three runs of one experiment rather than three experiments. The two arms
still share a seed's draws, so `plain` and `l2_init` stay paired and differ only
in the regulariser.

**The network has 100 hidden units, not 2,000.** The 2,000-unit run produced
real damage. A third of the units went silent and effective rank fell by 47 in
the plain arm, while the protected arm did not move at all. But the probe
barely felt it, because 2,000 units with a third dead still leave 1,260
working, which is more than this task needs. The spare capacity hid the damage
from the probe. A 100-unit network has no spare capacity to hide behind, and it
is the size at which the published work sees the effect most clearly. It also
runs about twenty times faster, so the next change after this one is cheap.

Each of these changes makes the numbers incomparable with the earlier runs, so
this one carries a new `RUN_LABEL` and the old results stay where they are.
""")

md("## 1. Load the code")

code(r'''
from pathlib import Path
import sys, os, json, time, math, copy, subprocess, importlib.util

IN_COLAB = "google.colab" in sys.modules

# The notebook pulls the latest main below and then imports from it. A module
# already in memory would quietly keep the old code, and the results would no
# longer match the commit recorded beside them.
if any(name == "uncle" or name.startswith("uncle.") for name in sys.modules):
    raise RuntimeError("Restart the runtime before loading the code.")

# This file names a checkout of the repository rather than a path, so a machine
# where someone already cloned by hand is left alone.
MARKER = "uncle/plasticity_indicators.py"

# Where a checkout goes when this notebook is opened on its own, which is the
# normal case on both Colab and a rented pod.
#
# Not the mounted volume. Cloning needs a filesystem where git can set
# permissions, and a network volume usually is not one: on RunPod, cloning into
# /workspace fails with "chmod on .git/config.lock failed: Operation not
# permitted", because the volume maps the container's root user to a user that
# owns nothing. Ordinary reading and writing of data files there is fine; it is
# only git that cannot work.
CODE_ROOT = (Path("/content") if IN_COLAB
             else Path(os.environ.get("CODE_ROOT", Path.home())))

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
        # The usual cause is a filesystem git cannot set permissions on, which
        # the message above this traceback names. Point somewhere it can.
        raise RuntimeError(
            f"git failed in {REPO}. Read the git error printed above this. If "
            f"it mentions chmod or permissions, the folder is on a mount git "
            f"cannot write to: set CODE_ROOT in the environment to a folder on "
            f"the machine's own disk, such as /root, and run this cell again.") from failed
    if not (REPO / MARKER).exists():
        raise FileNotFoundError(f"{REPO} has no {MARKER}.")

# MNIST is about 60 MB, and the checkpoints this notebook writes are about
# 45 MB each. A rented pod's volume survives the pod stopping, so a session
# started again does not download or recompute them.
DATA_DISK = Path(os.environ.get("DATA_DISK", "/workspace"))
if not DATA_DISK.is_dir():
    DATA_DISK = REPO
DATA_ROOT = DATA_DISK / "data"
CACHE = DATA_DISK / "cache"
for folder in (DATA_ROOT, CACHE):
    folder.mkdir(parents=True, exist_ok=True)

# A rented GPU image usually carries torch and torchvision and nothing else.
for package in ("boto3", "tqdm"):
    if importlib.util.find_spec(package) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", package], check=True)
sys.path.insert(0, str(REPO))

import torch
from torch import nn
from torchvision import datasets
from tqdm.auto import tqdm

# The indicator readers come from the library unchanged. Rewriting them here
# would test a copy of the code rather than the code the paper used, which is
# the whole point of this notebook.
from uncle.probe import effective_rank, noise_floor
from uncle.plasticity_indicators import srank, activation_sites, dormant_fraction
from uncle.storage import R2Store

HEAD = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
print("Running at:", HEAD)
print("PyTorch:", torch.__version__, "| device:", GPU_NAME)
if DEVICE == "cpu":
    print("No GPU found. This notebook will still finish, but slowly.")

# Left on, these let the library pick a different matrix algorithm from one
# call to the next, which adds spread the noise floor cannot see. A measurement
# whose own wobble changes between runs cannot support a decision rule.
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
''')

md("## 2. Settings")

code(r'''
# A new study, not a new version of an existing one. STUDY_ID is the R2 folder
# name, so it decides which results share a home. The name identifies the
# study and the version identifies a revision of that same study. This shares
# no model and no dataset with the hypernetwork work, so it gets its own name
# and starts at v1.
STUDY_ID = "known_loss_validation_v1"
BUCKET = "uncle-experiments"

# Names this exact protocol. Every change to the recipe gets its own label, so
# no two runs share a results file and nothing is overwritten. The earlier runs
# stay under "permuted_mnist_mlp_200" (one arm, shuffles shared across seeds)
# and "permuted_mnist_mlp_200_paired" (two arms, 2,000 hidden units). This one
# narrows the network to 100 hidden units.
RUN_LABEL = "permuted_mnist_mlp100_200_paired"

RESUME_KEY = f"uncle/known_loss/{STUDY_ID}/{RUN_LABEL}.jsonl"
SAVE_EVERY = 10

SEEDS = [0, 1, 2]

# --- the two arms ----------------------------------------------------------

# (name, how hard to pull the weights back towards where they started).
#
# The plain arm is the published recipe for producing a loss of plasticity. The
# l2_init arm adds a pull back towards the starting weights, which is a
# published way of preventing it (Kumar et al., 2023). Everything else is
# shared, so the two arms differ by this number alone.
#
# If the l2_init arm still loses plasticity, this strength is too weak: raise
# it, give the run a new RUN_LABEL, and start again. If it loses the ability to
# learn the stream at all, table 5 will show it and the strength is too strong.
L2_INIT_STRENGTH = 0.01
ARMS = [("plain", 0.0), ("l2_init", L2_INIT_STRENGTH)]

# --- the stream ------------------------------------------------------------

# How many permutations the network learns in sequence. Each one shuffles the
# 784 pixel positions, so the pictures hold the same ten digits arranged a
# different way. Dohare et al. use hundreds of permutations; 200 is the small
# end of that range and is the first thing to raise if the gate in section 6
# fails.
TASKS = 200

# Images per task, and how big a step the stream takes. One pass over 6,000
# images at batch 16 is 375 updates per task, so the whole stream is 75,000
# updates.
IMAGES_PER_TASK = 6000
STREAM_BATCH = 16

# Plain SGD, no momentum, no weight decay. All three matter. Weight decay pulls
# weights back towards zero and is known to protect against the loss this
# notebook is trying to produce in the plain arm, so adding it would blur the
# two arms together. The step size is the second dial to raise if the gate
# fails.
STREAM_RATE = 0.03

# --- the reading points ----------------------------------------------------

# Where the probe and the indicators are read. 0 is the untrained network.
POINTS = list(range(0, TASKS + 1, 20))

# The gate compares the last point against this one, NOT against 0. Point 0 is
# an untrained network, so comparing against it mixes "this learner got worse"
# with "an untrained network is worse than a trained one". Point 20 is the
# first point where the network is a working learner, which is what a loss of
# plasticity is about. Point 0 is still recorded and reported beside it.
REFERENCE_POINT = 20

# The reading points used to measure how much the probe wanders from one point
# to the next. See section 7 for why this second yardstick exists.
MIDDLE_POINTS = [p for p in POINTS if REFERENCE_POINT < p < POINTS[-1]]

# --- the probe -------------------------------------------------------------

# The probe forks the model, trains the copy on a permutation the stream never
# sees, and throws the copy away. These are the paper's values.
PROBE_STEPS = 250
PROBE_BATCH = 64
RATES = [1e-3, 3e-3, 1e-2]

# Equal counts at both ends, so the floor falls as one over the square root of
# the count and no single point sets its width.
REPETITIONS = 5

# --- the indicators --------------------------------------------------------

# The same 256 pictures at every reading point, so a change in the reading can
# only come from the network.
INDICATOR_IMAGES = 256

# Units in each hidden layer. The 2,000-unit run damaged the plain arm for real
# (a third of the units went silent, effective rank fell by 47) while the probe
# dropped only two points, because 2,000 units with a third dead still leave
# 1,260 working and this task needs far fewer. The spare capacity hid the
# damage from the probe, which is why the gate failed on two of three seeds.
# 100 units leaves nothing spare, matches the size where Dohare et al. see the
# effect most clearly, and runs about twenty times faster.
HIDDEN = 100

# Chance accuracy on ten digits.
CHANCE = 0.10
# How far above chance the reference point must read before the run means
# anything. Below this the probe measured the step budget, not the model.
CHANCE_MARGIN = 0.10

# Fixed draws. Each seed now gets its own pixel shuffles and its own image
# subsets, so the three seeds are three experiments rather than three runs of
# one. The two arms of a seed share its draws, so they stay paired.
PERMUTATION_SEED = 5701   # which pixel shuffle each task gets
SPLIT_SEED = 5702         # which images land in which split
PROBE_SEED_BASE = 5703    # the fork's batch order and its fresh head

print(f"{len(SEEDS)} seeds x {len(ARMS)} arms, {TASKS} tasks each, "
      f"{HIDDEN} hidden units, "
      f"read at {len(POINTS)} points: {POINTS}")
print(f"Gate compares point {POINTS[-1]} against point {REFERENCE_POINT}.")
print(f"Arms: {[name for name, _ in ARMS]}")
''')

md(r"""
## 3. Connect to R2

Supply `R2_ENDPOINT`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`. The
notebook looks in the environment first, then in a `.env` file at the root of
the checkout, then in Colab's secrets panel. On a rented GPU, export them
before starting Jupyter or set them in the pod's environment. Their values are
never printed or saved.

A missing one stops the notebook here. That is deliberate: the alternative is
finding out at the first upload, well into a paid session.
""")

code(r'''
def secret(name):
    """Read a credential from the environment, a .env file, or Colab secrets.

    The environment comes first so that one way of supplying these works
    everywhere. A missing one stops the notebook here rather than at the first
    upload.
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
print("Connected to R2 bucket", BUCKET)


def checkpoint_key(seed, arm, point):
    """Where one network at one reading point lives in R2.

    Every reading point is saved, not only the first and the last. The
    published hypernetwork streams kept boundaries 0, 9 and 10 only, which is
    why the probe cannot be read in the middle of those streams today without
    retraining them. Do not repeat that.

    The arm is in the path, so the two arms of a seed never collide, and so do
    the old single-arm checkpoints of the first run.
    """
    return f"uncle/checkpoints/{STUDY_ID}/{RUN_LABEL}/seed_{seed}/{arm}/t_{point}.pt"
''')

md(r"""
## 4. Build the images and draw the permutations

Everything is loaded once into two tensors on the device. The pictures are
small and there are only 70,000 of them, so a `DataLoader` would spend more
time arranging batches than the network spends training on them.

The 60,000 training images are split once and never re-split:

| Split | Rows | Used for |
| --- | --- | --- |
| stream | 0 to 49,999 | the 200 tasks the network learns in sequence |
| probe train | 50,000 to 51,999 | training the fork at each reading point |
| probe validation | 52,000 to 52,999 | choosing which of the three learning rates to keep |

The 10,000 test images are the fork's final score, and 256 of them are the
fixed pictures the indicators are read on.

**Each seed draws its own pixel shuffles and its own image subsets.** The first
version of this notebook shared one draw across all three seeds, which made
them three runs of one experiment rather than three experiments. The two arms
of a seed still share its draw, so they remain paired and differ only in the
regulariser.

The probe's permutation is drawn separately and never enters the stream, so
every reading asks the network to learn something it has not seen.
""")

code(r'''
# download=True is safe to leave on: torchvision skips the download when the
# files are already on the volume, which is the usual case after the first run.
train = datasets.MNIST(root=str(DATA_ROOT), train=True, download=True)
test = datasets.MNIST(root=str(DATA_ROOT), train=False, download=True)


def flatten(dataset):
    """One tensor of 784 numbers per picture, scaled the usual MNIST way.

    Dividing by 255 puts the pixels in 0 to 1, and the two constants are
    MNIST's own mean and standard deviation, so the inputs arrive centred near
    zero. A network fed raw 0 to 255 values trains differently, and every
    published number for this dataset assumes this scaling.
    """
    images = dataset.data.float().div(255).sub(0.1307).div(0.3081)
    return images.reshape(len(images), -1).to(DEVICE), dataset.targets.to(DEVICE)


TRAIN_X, TRAIN_Y = flatten(train)
TEST_X, TEST_Y = flatten(test)
print(f"{len(TRAIN_X)} training images, {len(TEST_X)} test images, "
      f"{TRAIN_X.shape[1]} pixels each")

STREAM_X, STREAM_Y = TRAIN_X[:50000], TRAIN_Y[:50000]
PROBE_TRAIN_X, PROBE_TRAIN_Y = TRAIN_X[50000:52000], TRAIN_Y[50000:52000]
PROBE_VAL_X, PROBE_VAL_Y = TRAIN_X[52000:53000], TRAIN_Y[52000:53000]

# One seed's draw at a time lives here. The training and reading functions below
# read it rather than taking five extra arguments each, and `use_seed` is the
# single place that fills it. Call `use_seed` before touching any of them.
S = {}


def use_seed(seed):
    """Draw this seed's pixel shuffles, image subsets and indicator pictures.

    Everything here depends on the run seed, so two seeds are two experiments
    and not two runs of one. Nothing here depends on the arm, so a seed's two
    arms see exactly the same tasks in the same order and differ only in the
    regulariser.
    """
    # One shuffle per task, plus one more the stream never learns, which is the
    # one every probe is asked to fit. Drawn on the CPU so the values do not
    # depend on the device or on how much randomness has already been used.
    stream_rng = torch.Generator().manual_seed(PERMUTATION_SEED + seed)
    permutations = [torch.randperm(784, generator=stream_rng).to(DEVICE)
                    for _ in range(TASKS + 1)]

    # Which 6,000 stream images each task uses.
    split_rng = torch.Generator().manual_seed(SPLIT_SEED + seed)
    task_rows = [torch.randperm(len(STREAM_X), generator=split_rng)[:IMAGES_PER_TASK].to(DEVICE)
                 for _ in range(TASKS)]

    # The 256 fixed pictures the indicators are read on, in two sets. The probe
    # set is the task every probe has to fit; the first-task set is one the
    # network has actually learned. Reading both separates "the features for
    # unfamiliar input changed" from "the features changed", which one set
    # alone cannot tell apart.
    picked = torch.randperm(len(TEST_X),
                            generator=torch.Generator().manual_seed(SPLIT_SEED + seed))[:INDICATOR_IMAGES]
    picked = picked.to(DEVICE)

    S.clear()
    S.update(seed=seed,
             permutations=permutations[:TASKS],
             probe_permutation=permutations[-1],
             task_rows=task_rows,
             indicator_sets={"probe_task": TEST_X[picked][:, permutations[-1]],
                             "first_task": TEST_X[picked][:, permutations[0]]})


use_seed(SEEDS[0])
print(f"{TASKS} stream permutations per seed, 1 held-out probe permutation, "
      f"{INDICATOR_IMAGES} fixed pictures in each of "
      f"{len(S['indicator_sets'])} indicator sets")
''')

md(r"""
## 5. The network, the stream, the probe and the indicators

Four pieces. The network is deliberately plain. The stream trains it, and now
also reports how well it did on each task while learning it. The probe forks it
and measures what it can still learn. The indicator reader looks at it and
trains nothing.
""")

code(r'''
class MLP(nn.Module):
    """784 inputs, two hidden layers of HIDDEN units, ten outputs.

    No batch normalisation anywhere, which is the point of choosing this
    network. The paper's main result is that the batch-normalisation statistics
    a reading is taken through decide which way the indicators move. Here there
    are no such statistics, so nothing measured below can be blamed on them.

    The two `nn.ReLU` layers are real modules rather than calls to
    `torch.relu`, because `activation_sites` finds dormant units by hooking
    ReLU modules. Written the other way, the dormant count would silently read
    zero units and report a fraction of nothing.
    """

    def __init__(self, hidden=HIDDEN, classes=10):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(784, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, classes)

    def forward(self, x, return_features=False):
        features = self.body(x)
        scores = self.head(features)
        return (scores, features) if return_features else scores


def learn_task(model, optimiser, task, generator, initial, strength):
    """One pass over this task's 6,000 images, and how well it did on them.

    The pixels are shuffled by this task's own permutation on the way in. The
    batch order comes from `generator`, which belongs to the stream, so the
    stream's randomness is never touched by a measurement taken beside it.

    `strength` is the pull back towards `initial`, the weights the network
    started with. At 0 this is the plain arm. Above 0 a term is added to the
    loss for every weight, growing with how far that weight has moved from
    where it began, which is a published way of keeping a network able to learn.

    The number returned is the share of pictures the network labelled correctly
    **before** each update landed, averaged over the task. That is the readout
    the published permuted-MNIST work reports: it falls as tasks go by when a
    network is losing plasticity. It costs nothing, because the scores it reads
    were already computed for the update.
    """
    rows = S["task_rows"][task]
    order = rows[torch.randperm(len(rows), generator=generator, device=DEVICE)]
    permutation = S["permutations"][task]
    loss_function = nn.CrossEntropyLoss()
    model.train()
    right, seen = 0, 0
    for start in range(0, len(order), STREAM_BATCH):
        batch = order[start:start + STREAM_BATCH]
        labels = STREAM_Y[batch]
        scores = model(STREAM_X[batch][:, permutation])
        right += int((scores.argmax(1) == labels).sum())
        seen += len(batch)
        loss = loss_function(scores, labels)
        if strength:
            drift = sum(((now - began) ** 2).sum()
                        for now, began in zip(model.parameters(), initial))
            loss = loss + 0.5 * strength * drift
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return right / seen


@torch.no_grad()
def accuracy(model, images, labels, permutation, batch=1000):
    """Share of pictures the model labels correctly, in evaluation mode."""
    was_training = model.training
    model.eval()
    right = 0
    for start in range(0, len(images), batch):
        scores = model(images[start:start + batch][:, permutation])
        right += int((scores.argmax(1) == labels[start:start + batch]).sum())
    model.train(was_training)
    return right / len(images)


def probe_once(model, rate, seed):
    """Fork the model, train the copy on the held-out permutation, score it.

    The copy is trained for a fixed budget and then thrown away, so this
    measurement cannot change the model it measures. `seed` fixes the batch
    order and the fresh output layer. It depends on the repetition and never on
    the reading point or the arm, so two points differ only by the state of the
    network being probed.

    The output layer is drawn fresh for every probe. The ten digits are the
    same in every task, so a kept head would carry an answer the probe did not
    have to learn, and the measurement would read part of what the stream
    already taught rather than what the network can still learn now.

    No pull back towards the starting weights is applied here, in either arm.
    The probe asks what the model in front of it can learn, not what the
    training recipe would have done next.
    """
    fork = copy.deepcopy(model).to(DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    # The fresh head is drawn from the global generator, so it is drawn inside
    # a fork of that generator. Without this, every probe would shift the
    # randomness the stream sees afterwards, and a measurement would change the
    # run it was measuring. fork_rng wants device numbers, not a device name.
    devices = list(range(torch.cuda.device_count())) if DEVICE == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        fork.head.reset_parameters()
    optimiser = torch.optim.SGD(fork.parameters(), lr=rate)
    loss_function = nn.CrossEntropyLoss()
    fork.train()
    for _ in range(PROBE_STEPS):
        batch = torch.randint(len(PROBE_TRAIN_X), (PROBE_BATCH,),
                              generator=generator, device=DEVICE)
        scores = fork(PROBE_TRAIN_X[batch][:, S["probe_permutation"]])
        loss = loss_function(scores, PROBE_TRAIN_Y[batch])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return {
        # The rate is chosen on this one, which the model never trained on.
        "validation_accuracy": accuracy(fork, PROBE_VAL_X, PROBE_VAL_Y, S["probe_permutation"]),
        # And reported from this one, which neither the probe nor the chooser
        # has seen. Choosing and reporting on the same split would let a lucky
        # rate inflate the score.
        "test_accuracy": accuracy(fork, TEST_X, TEST_Y, S["probe_permutation"]),
    }


@torch.no_grad()
def read_indicators(model):
    """Effective rank, srank and the dormant fraction, on both fixed sets.

    Nothing is trained and nothing is changed. Evaluation mode is forced and put
    back afterwards, the same way the library's own readers do it.

    The three come from `uncle` unchanged. Rewriting them here would test a
    copy of the code rather than the code the paper's numbers came from.

    Both image sets are read and both are printed in section 7. If the unseen
    task's reading collapses while the learned task's reading holds, these
    measures are reporting something about unfamiliar input rather than about
    the network's health, and one set alone cannot tell those apart.
    """
    was_training = model.training
    model.eval()
    record = {}
    try:
        for name, images in S["indicator_sets"].items():
            features = []
            for start in range(0, len(images), 128):
                _, captured = model(images[start:start + 128], return_features=True)
                features.append(captured.float().cpu())
            matrix = torch.cat(features)
            record[f"effective_rank_{name}"] = effective_rank(matrix)
            record[f"srank_{name}"] = srank(matrix)

            # activation_sites pushes the images through once per site and
            # calls `reset` before each batch, so the per-unit totals line up
            # across batches. It identifies a site by the position of the ReLU
            # call, not by the module's name, because one module can be called
            # from several places.
            def run(reset, images=images):
                for start in range(0, len(images), 128):
                    reset()
                    model(images[start:start + 128])

            for key, value in dormant_fraction(activation_sites(model, run)).items():
                record[f"{key}_{name}"] = value
    finally:
        model.train(was_training)
    return record
''')

md(r"""
## 6. Run both arms

Six streams: three seeds, two arms each. Within a seed the two arms see
identical tasks in identical order and differ only in the pull back towards the
starting weights.

Each stream learns 200 permutations, and at every twentieth task it stops,
saves itself to R2, takes five probe repetitions at each of three learning
rates, and reads the indicators on both image sets.

**Resuming.** Finished probe runs are matched one at a time by identity and
skipped, and each stream restarts from the last reading point saved in R2. So
an interrupted session continues instead of starting again. The one thing a
resume does not reproduce is the batch order inside the tasks that follow the
restart, because the stream's generator is re-seeded from the reading point
rather than carried across sessions.

**The gate.** After the first plain stream reaches the reference point, the
cell checks that the probe actually learned something there. If it sits at
chance, the budget was too small, every later reading would measure the budget
instead of the network, and the session stops rather than spending the rest of
the run on a void result.
""")

code(r'''
def identity(run):
    """Everything that makes one probe run different from another."""
    return (run["seed"], run["arm"], run["point"], run["learning_rate"], run["repetition"])


def probe_seed(repetition):
    """Fixes the fork's batch order and its fresh output layer.

    Depends on the repetition and never on the reading point or the arm, so two
    points differ only by the state of the network. Repetitions have to differ,
    or the spread they measure is too small and the floor built from it lets
    anything through.
    """
    return PROBE_SEED_BASE + 1000 * repetition


PARTIAL = CACHE / "known_loss_partial.jsonl"
results = []
if store.info(RESUME_KEY) is not None:
    saved = store.download(RESUME_KEY, CACHE)
    for line in saved.read_text(encoding="utf-8").splitlines():
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            print("Skipped one unreadable line at the end of the saved file.")
    print(f"Resuming: {len(results)} probe runs already finished.")
else:
    print("Starting fresh: nothing saved in R2 yet.")

PARTIAL.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
done = {identity(r) for r in results}
new_runs = 0
# One list of per-task stream accuracies per (seed, arm). Saved inside the
# checkpoints, so a resumed session keeps the part already measured.
curves = {}


def scores_at(seed, arm, point):
    """One test accuracy per repetition, after the rate is chosen.

    The rate is chosen on the validation split and the number returned comes
    from the test split, so the choice and the score never share data.
    """
    out = []
    for repetition in range(REPETITIONS):
        runs = [r for r in results
                if r["seed"] == seed and r["arm"] == arm and r["point"] == point
                and r["repetition"] == repetition]
        if len(runs) == len(RATES):
            best = max(runs, key=lambda r: r["validation_accuracy"])
            out.append(best["test_accuracy"])
    return out


def check_learned(seed, arm):
    """Stop the session if the probe never learned anything at the reference point.

    A probe sitting at chance says the step budget was too small. Nothing below
    this point can be read, so there is no reason to keep paying for it.
    """
    values = scores_at(seed, arm, REFERENCE_POINT)
    mean = sum(values) / len(values)
    print(f"  gate: seed {seed} {arm}, t = {REFERENCE_POINT}: mean probe accuracy "
          f"{mean:.4f} against chance {CHANCE:.2f}")
    if mean <= CHANCE + CHANCE_MARGIN:
        raise RuntimeError(
            f"The probe sat near chance at t = {REFERENCE_POINT} ({mean:.4f}). "
            f"It measured the step budget, not the network. Raise PROBE_STEPS, "
            f"give the run a new RUN_LABEL, and start again.")
    print("  gate passed: the probe learned the held-out task.")


def measure(model, seed, arm, point, bar):
    """Every rate and repetition at one reading point, plus the indicators."""
    global new_runs
    todo = [(rate, repetition) for repetition in range(REPETITIONS) for rate in RATES
            if (seed, arm, point, rate, repetition) not in done]
    if not todo:
        return
    indicators = read_indicators(model)
    for rate, repetition in todo:
        bar.set_postfix_str(f"probe t={point} lr={rate:g} rep {repetition + 1}")
        started = time.perf_counter()
        run = probe_once(model, rate, probe_seed(repetition))
        run.update(seed=seed, arm=arm, point=point, learning_rate=rate,
                   repetition=repetition, minutes=(time.perf_counter() - started) / 60,
                   device=GPU_NAME, run_label=RUN_LABEL, code_revision=HEAD,
                   stream_rate=STREAM_RATE, probe_steps=PROBE_STEPS,
                   l2_init=dict(ARMS)[arm], **indicators)
        results.append(run)
        done.add(identity(run))
        with PARTIAL.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(run) + "\n")
        new_runs += 1
        if new_runs % SAVE_EVERY == 0:
            store.upload(PARTIAL, RESUME_KEY, overwrite=True)


def run_stream(seed, arm, strength, bar):
    """Train one network through the whole stream, measuring as it goes."""
    torch.manual_seed(seed)
    model = MLP().to(DEVICE)
    # Where the weights started. The l2_init arm is pulled back towards this
    # and the plain arm ignores it. Detached clones, so the pull is towards a
    # fixed point and not towards something that moves with the model.
    initial = [p.detach().clone() for p in model.parameters()]
    optimiser = torch.optim.SGD(model.parameters(), lr=STREAM_RATE)
    curve = []

    # Restart from the furthest reading point this stream already has in R2.
    start_at = 0
    for point in reversed(POINTS):
        if store.info(checkpoint_key(seed, arm, point)) is not None:
            payload = torch.load(store.download(checkpoint_key(seed, arm, point), CACHE),
                                 map_location=DEVICE, weights_only=True)
            model.load_state_dict(payload["model"])
            optimiser.load_state_dict(payload["optimiser"])
            curve = list(payload.get("curve", []))
            start_at = point
            # So the bar shows the whole stream, not only this session's share.
            bar.update(point)
            print(f"seed {seed} {arm}: resuming the stream from t = {point}")
            break

    generator = torch.Generator(device=DEVICE).manual_seed(10_000 + seed)
    for point in POINTS:
        if point < start_at:
            continue
        if point > start_at or point == 0:
            # Catch up to this reading point, one task at a time.
            for task in range(max(start_at, 0), point):
                curve.append(learn_task(model, optimiser, task, generator,
                                        initial, strength))
                bar.update(1)
            start_at = point
        if store.info(checkpoint_key(seed, arm, point)) is None:
            local = CACHE / f"seed_{seed}_{arm}_t_{point}.pt"
            torch.save({"model": model.state_dict(),
                        "optimiser": optimiser.state_dict(),
                        "curve": curve}, local)
            store.upload(local, checkpoint_key(seed, arm, point), overwrite=True)
            local.unlink()
        measure(model, seed, arm, point, bar)
    curves[(seed, arm)] = curve
    store.upload(PARTIAL, RESUME_KEY, overwrite=True)


gate_checked = len(scores_at(SEEDS[0], ARMS[0][0], REFERENCE_POINT)) == REPETITIONS
if gate_checked:
    print("Gate already passed in an earlier session.")

began = time.perf_counter()
for seed in SEEDS:
    # One draw per seed, shared by that seed's two arms.
    use_seed(seed)
    for arm, strength in ARMS:
        bar = tqdm(total=TASKS, desc=f"seed {seed} {arm:>8}", unit="task")
        try:
            run_stream(seed, arm, strength, bar)
        finally:
            bar.close()
        if not gate_checked:
            check_learned(seed, arm)
            gate_checked = True
print(f"\nFinished in {(time.perf_counter() - began) / 60:.1f} minutes. "
      f"{len(results)} probe runs in total.")
''')

md(r"""
## 7. The result

Five tables.

**Table 1** is the probe in both arms: what each network could still learn at
each reading point. Higher is better, so a falling row is a loss of plasticity.

**Table 2** is the decision, and it prints **two yardsticks** rather than one.

The noise floor is built from five forks of the same network on the same task.
Those five differ only in batch order and in how the fresh output layer was
drawn, so the floor answers "how much do two forks of one model disagree?"
That is not quite the question. Between two reading points the network itself
has moved, and the reading wanders more than the forks do.

So a second yardstick is printed beside it: the drift band. A straight line is
fitted through the middle reading points, and the spread of what is left over
after removing that line is the wobble from one reading point to the next. The
line has to be removed first, or a real downward trend would be counted as
noise and the yardstick would hide the very effect it is meant to test.

A change is called real only if it clears both.

**Table 3** is the indicators, in both arms and on **both** image sets. The
probe set is the task the network has never seen. The first-task set is one it
learned. If the probe set collapses while the first-task set holds, these
measures are reporting unfamiliar input rather than network health.

**Table 4** is the separation test: is there one cut-off number that puts every
damaged reading on one side and every healthy reading on the other? That is the
question the paper needs. Agreement inside one arm is not, because a measure
that always falls agrees with everything and separates nothing. The test uses
the damaged reading that moved least and the healthy reading that moved most,
so one overlapping pair is enough to fail it.

**Table 5** is the stream's own accuracy on each task while learning it, which
is the readout the published permuted-MNIST work reports.
""")

code(r'''
import statistics

FIRST, LAST = REFERENCE_POINT, POINTS[-1]
WIDTH = 100
ARM_NAMES = [name for name, _ in ARMS]


def rule(title):
    print(f"\n{title}\n" + "-" * WIDTH)


def indicator_at(seed, arm, point, key):
    """One indicator value at one reading point. Every row carries the same one."""
    rows = [r[key] for r in results
            if r["seed"] == seed and r["arm"] == arm and r["point"] == point and key in r]
    return rows[0] if rows else None


def drift_band(seed, arm):
    """How far the probe wanders between reading points, as a 95 percent band.

    A straight line is fitted through the middle reading points and removed
    before the spread is taken. Without that step a genuine downward trend
    would be counted as wobble, and the yardstick would grow with the very
    effect it exists to test.

    The band is 1.96 * s * sqrt(2) because it covers a difference between two
    single reading points, where the noise floor covers a difference between
    two means of five forks.
    """
    pairs = [(p, statistics.mean(scores_at(seed, arm, p)))
             for p in MIDDLE_POINTS if len(scores_at(seed, arm, p)) >= 2]
    if len(pairs) < 4:
        return float("nan")
    xs = [p for p, _ in pairs]
    ys = [v for _, v in pairs]
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    residuals = [y - (mean_y + slope * (x - mean_x)) for x, y in zip(xs, ys)]
    return 1.96 * statistics.stdev(residuals) * math.sqrt(2)


print("=" * WIDTH)
print(f"KNOWN LOSS REGIME, {STUDY_ID}, {RUN_LABEL}".center(WIDTH))
print(f"{len(results)} probe runs | permuted MNIST, {TASKS} tasks, "
      f"{HIDDEN} hidden, {len(SEEDS)} seeds x {len(ARMS)} arms".center(WIDTH))
print("=" * WIDTH)

rule("TABLE 1. Probe accuracy at each reading point. HIGHER IS BETTER.")
print(f"{'arm':>9}{'seed':>6}" + "".join(f"{('t=' + str(p)):>8}" for p in POINTS))
print("-" * WIDTH)
for arm in ARM_NAMES:
    for seed in SEEDS:
        cells = []
        for point in POINTS:
            values = scores_at(seed, arm, point)
            cells.append(f"{statistics.mean(values):>8.4f}" if values else f"{'-':>8}")
        print(f"{arm:>9}{seed:>6}" + "".join(cells))
print("-" * WIDTH)
print(f"Chance is {CHANCE:.2f}. Each cell is the mean of {REPETITIONS} forks, each the best of three")
print("learning rates chosen on a validation split the fork never trained on.")
print("plain should fall. l2_init should stay flat; it is pulled back towards its starting weights.")

rule(f"TABLE 2. The decision, t = {LAST} against t = {FIRST}, against two yardsticks")
print(f"{'arm':>9}{'seed':>6}{'t=0':>9}{('t=' + str(FIRST)):>9}{('t=' + str(LAST)):>9}"
      f"{'change':>9}{'floor':>9}{'drift':>9}  verdict")
print("-" * WIDTH)
rows = []
for arm in ARM_NAMES:
    for seed in SEEDS:
        early, late = scores_at(seed, arm, FIRST), scores_at(seed, arm, LAST)
        untrained = scores_at(seed, arm, 0)
        if len(early) < 2 or len(late) < 2:
            print(f"{arm:>9}{seed:>6}  not finished")
            continue
        mean_early, mean_late = statistics.mean(early), statistics.mean(late)
        change = mean_late - mean_early
        spread = statistics.stdev(early)
        floor = noise_floor(spread, spread, len(early), len(late))
        drift = drift_band(seed, arm)
        # Both yardsticks have to be cleared. The floor alone is the smaller of
        # the two and on its own it overstates how sure we are.
        #
        # The second test is written as "not inside the band" rather than
        # "outside the band" on purpose. A drift band that could not be
        # computed, because too few middle points are finished, reads nan, and
        # every comparison with nan is False. Written the other way round, an
        # unknown band would block every verdict in the table.
        clears_floor = abs(change) > floor
        clears_drift = not (abs(change) <= drift)
        past = clears_floor and clears_drift
        # The probe reports accuracy, so a FALL is the loss. This is the
        # opposite of the random-label measurement in notebook 56, where the
        # number is a training loss and a RISE is the loss.
        valid = mean_early > CHANCE + CHANCE_MARGIN
        verdict = ("VOID, the probe never learned" if not valid else
                   "PLASTICITY LOSS" if past and change < 0 else
                   "no loss, it learns more" if past else
                   "NO FINDING, inside a yardstick")
        rows.append({"arm": arm, "seed": seed,
                     "t0": statistics.mean(untrained) if untrained else None,
                     "t_first": mean_early, "t_last": mean_late, "change": change,
                     "noise_floor": floor, "drift_band": drift,
                     "exceeds_both": bool(past), "verdict": verdict})
        print(f"{arm:>9}{seed:>6}"
              f"{(statistics.mean(untrained) if untrained else float('nan')):>9.4f}"
              f"{mean_early:>9.4f}{mean_late:>9.4f}{change:>9.4f}{floor:>9.4f}"
              f"{drift:>9.4f}  {verdict}")
print("-" * WIDTH)
print("floor: five forks of ONE model on ONE task, so it measures fork-to-fork wobble only.")
print("drift: how far the probe wanders between reading points, after a fitted line is removed.")
print("A change counts only if it clears BOTH. Quoting the floor alone overstates the case.")

lost = {arm: sum(1 for r in rows if r["arm"] == arm and r["verdict"] == "PLASTICITY LOSS")
        for arm in ARM_NAMES}
finished = {arm: sum(1 for r in rows if r["arm"] == arm) for arm in ARM_NAMES}
for arm in ARM_NAMES:
    print(f"{arm:>9}: {lost[arm]} of {finished[arm]} seeds lost plasticity past both yardsticks.")
gate_ok = finished["plain"] and lost["plain"] == finished["plain"]
print("GATE PASSED: the plain arm loses plasticity, so our probe can see a published loss."
      if gate_ok else
      "GATE NOT PASSED. Raise STREAM_RATE first, then TASKS. Do not change the indicator code.")
if finished.get("l2_init") and lost["l2_init"] == finished["l2_init"]:
    print("WARNING: l2_init lost plasticity too. L2_INIT_STRENGTH is too weak to make a")
    print("healthy arm, so table 4 has no healthy column. Raise it and use a new RUN_LABEL.")

MEASURES = [("effective_rank", "down"), ("srank", "down"),
            ("dormant_0.01", "up"), ("dormant_0.1", "up")]
SETS = ["probe_task", "first_task"]

rule("TABLE 3. The indicators, both arms, both image sets")
print(f"{'measure':>16}{'set':>12}{'arm':>9}{'seed':>6}"
      f"{('t=' + str(FIRST)):>11}{('t=' + str(LAST)):>11}{'change':>11}  predicted")
print("-" * WIDTH)
for measure, expected in MEASURES:
    for image_set in SETS:
        key = f"{measure}_{image_set}"
        for arm in ARM_NAMES:
            for seed in SEEDS:
                early = indicator_at(seed, arm, FIRST, key)
                late = indicator_at(seed, arm, LAST, key)
                if early is None or late is None:
                    continue
                moved = late - early
                agrees = (moved < 0) if expected == "down" else (moved > 0)
                print(f"{measure:>16}{image_set:>12}{arm:>9}{seed:>6}"
                      f"{early:>11.4f}{late:>11.4f}{moved:>11.4f}"
                      f"  {expected}, {'moves that way' if agrees else 'does not'}")
print("-" * WIDTH)
print("predicted is the direction a measure moves when it claims a loss of plasticity:")
print("rank down, dormant units up. probe_task is the unseen task; first_task is one the")
print("network learned. If probe_task collapses while first_task holds, these measures are")
print("reading unfamiliar input rather than the health of the network.")

rule("TABLE 4. Is there a cut-off that tells the two arms apart?")
print(f"{'measure':>16}{'set':>10}{'plain mean':>12}{'healthy mean':>14}"
      f"{'cut-off':>10}{'gap':>10}  separates")
print("-" * WIDTH)
separation = []
for measure, expected in MEASURES:
    for image_set in SETS:
        key = f"{measure}_{image_set}"
        moved = {}
        for arm in ARM_NAMES:
            values = []
            for seed in SEEDS:
                early = indicator_at(seed, arm, FIRST, key)
                late = indicator_at(seed, arm, LAST, key)
                if early is not None and late is not None:
                    values.append(late - early)
            moved[arm] = values
        if not moved.get("plain") or not moved.get("l2_init"):
            continue
        damaged, healthy = moved["plain"], moved["l2_init"]

        # The question the paper needs is not "did the healthy arm move at all".
        # Everything moves a little. It is whether ONE number, chosen without
        # ever looking at the probe, puts every damaged reading on one side and
        # every healthy reading on the other. So we take the damaged reading
        # that moved LEAST and the healthy reading that moved MOST, and ask
        # whether they are still on opposite sides. If they are, any cut-off
        # between them works and we report the midpoint and the gap.
        #
        # The earlier version of this test only compared the sign of each arm's
        # mean. That marked a measure as failing when the healthy arm drifted by
        # a thousandth of what the damaged arm did, which is not a real failure.
        if expected == "down":
            weakest_damaged, strongest_healthy = max(damaged), min(healthy)
            separates = weakest_damaged < strongest_healthy
            gap = strongest_healthy - weakest_damaged
        else:
            weakest_damaged, strongest_healthy = min(damaged), max(healthy)
            separates = weakest_damaged > strongest_healthy
            gap = weakest_damaged - strongest_healthy
        cut = (weakest_damaged + strongest_healthy) / 2

        separation.append({"measure": measure, "image_set": image_set,
                           "plain": statistics.mean(damaged),
                           "l2_init": statistics.mean(healthy),
                           "plain_readings": damaged, "l2_init_readings": healthy,
                           "cutoff": cut, "gap": gap,
                           "separates": bool(separates)})
        print(f"{measure:>16}{image_set:>10}{statistics.mean(damaged):>12.4f}"
              f"{statistics.mean(healthy):>14.4f}{cut:>10.4f}{gap:>10.4f}"
              f"  {'YES' if separates else 'no'}")
print("-" * WIDTH)
clean = sum(1 for row in separation if row["separates"])
print(f"{clean} of {len(separation)} measures separate the arms with no overlap.")
print("YES means one cut-off puts every damaged reading on one side and every healthy")
print("reading on the other, with nothing in between. cut-off is the midpoint of that")
print("empty space and gap is how wide it is: a wide gap means the cut-off is not")
print("delicate. This is the question the paper needs. Agreement inside one arm is not,")
print("because a measure that always moves agrees with everything and separates nothing.")
print("The cut-off is calibrated on THIS network and THIS data. It is evidence that these")
print("measures can separate, not a number that transfers to another setting.")

rule("TABLE 5. The stream's own accuracy while learning each task")
print(f"{'arm':>9}{'seed':>6}{'task 1':>10}{'first 10':>10}{'last 10':>10}{'change':>10}")
print("-" * WIDTH)
for arm in ARM_NAMES:
    for seed in SEEDS:
        curve = curves.get((seed, arm))
        if not curve or len(curve) < 20:
            print(f"{arm:>9}{seed:>6}  not recorded in this session")
            continue
        head = statistics.mean(curve[:10])
        tail = statistics.mean(curve[-10:])
        print(f"{arm:>9}{seed:>6}{curve[0]:>10.4f}{head:>10.4f}{tail:>10.4f}{tail - head:>10.4f}")
print("-" * WIDTH)
print("This is the readout the published permuted-MNIST work reports: the network's own")
print("accuracy on each task as it learns it. A falling column is the published effect.")
print("It is recorded during training, so a stream restored from a checkpoint shows only")
print("the part this session measured plus whatever the checkpoint carried.")

summary = CACHE / f"{RUN_LABEL}_summary.json"
summary.write_text(json.dumps(
    {"study": STUDY_ID, "run_label": RUN_LABEL, "code_revision": HEAD,
     "tasks": TASKS, "seeds": SEEDS, "arms": ARM_NAMES,
     "l2_init_strength": L2_INIT_STRENGTH, "points": POINTS,
     "reference_point": REFERENCE_POINT, "stream_rate": STREAM_RATE,
     "decisions": rows, "separation": separation,
     "stream_curves": {f"seed{seed}_{arm}": curve
                       for (seed, arm), curve in curves.items()}}, indent=2), encoding="utf-8")
store.upload(summary, f"uncle/known_loss/{STUDY_ID}/{RUN_LABEL}_summary.json", overwrite=True)
print(f"\nSummary written to uncle/known_loss/{STUDY_ID}/{RUN_LABEL}_summary.json")
''')

md(r"""
## 8. What this leaves

Table 4 is the one that matters. It asks whether an indicator reading, on its
own, says which arm a model came from.

| Table 4 result | What it means |
| --- | --- |
| No measure separates | A fall carries no information about plasticity, in a setting with no batch normalisation to argue about. The strongest result available, and it needs no hypernetwork. |
| Some measure separates | That measure works here. The paper then rests on the reading-protocol result, which is unaffected either way. |

Then Stage 2 of `ops-docs/EXPERIMENT_PLAN_loss-regime.md` can start: damage a
hypernetwork and read the same measures on it.

What this run does not settle.

| Question | Where it stands |
| --- | --- |
| Does this transfer to the hypernetwork? | No. A plain network on MNIST shares no architecture and no data with the hypernetwork streams. A failure here is decisive; a pass is necessary but not sufficient. |
| Is 100 hidden units too narrow? | Possibly. A network with no spare capacity can look damaged simply because it never had room. Table 5 is the check: if the stream's own accuracy is poor from task 1, the network is too small rather than damaged. |
| Is 200 tasks enough? | The gate answers it for this recipe only. Dohare et al. use hundreds to thousands of tasks, so a pass at 200 is at the small end and a failure is not evidence of no effect. |
| Is `L2_INIT_STRENGTH` the right size? | Chosen, not swept. Too weak and the healthy arm is not healthy, which table 2 warns about. Too strong and the stream cannot learn, which table 5 shows. One value tested is not a statement about all of them. |
| Is srank given room to move? | Now yes. The ceiling is 100, the width of the hidden layer, instead of 256. In the 2,000-unit run srank sat at 247 against a ceiling of 256 and had almost nowhere to fall. The cost is that the feature matrix no longer matches the paper's 256 by 2,048 shape. |
| Is the fresh output layer the right choice? | The probe redraws the head every time, so it measures what the body can still support. Keeping the head would let an answer the stream already taught leak into the score. The cost is that the probe is slightly harder than the published permuted-MNIST protocol, which keeps it. |
| Does the step size drive the result? | Untested. `STREAM_RATE` is the first dial to raise if the gate fails, which means a pass at one value is not a statement about all of them. |
| Does the batch order after a resume matter? | The stream's generator is re-seeded from the reading point, so a resumed session does not reproduce the batch order of an uninterrupted one. The reading points themselves are saved, so the readings stay comparable, but two sessions will not match digit for digit. |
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
out = Path(__file__).resolve().parents[1] / "notebooks" / "57_known_loss_regime_permuted_mnist.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, out.stat().st_size, "bytes,", len(cells), "cells")
