"""Cheap plasticity indicators, read at a task boundary.

Five measurements live here: how far the weights moved, how large they are,
how many directions the features use, how many units have gone quiet, and how
much one update moves the loss. None of them trains or forks, so the whole set
rides along with a stream run for the cost of one weight generation and a few
forward passes.

The first four are read once at a task boundary. The fifth rides on the
training loop itself, through the trainer's own step callback, and so is the
one measurement here that needs the task it is watching.

The adapter plasticity study in `reference/adapter-plasticity-study` reports a
list of cheap plasticity indicators and finds that the plainest of them, how
far the weights moved, predicts probe accuracy better than effective rank,
dormant units or curvature. That study moves a small adapter and leaves a large
backbone frozen. This framework has no frozen part: a generator writes every
weight of the target network from a 32-number task code. So "how far the
weights moved" has to be defined before it can be measured.

It is defined here twice, because two different things can move.

    delta_w_target     how far the generated target weights moved
    delta_w_generator  how far the generator's own parameters moved

Both are relative: the distance from the starting vector divided by the
starting vector's norm, which is the adapter study's
dW = ||W - W0||_F / ||W0||_F. Relative distances can be compared between the
two, and against that study's numbers.

A distance alone cannot say what kind of move it was. Weights that double in
size without turning travel a long way, and weights that turn without growing
can travel the same distance. So the angle between the two vectors is recorded
beside the distance, in degrees, and the size of each vector beside both. The
three together separate growing from turning, which the adapter study's single
number leaves mixed.

The target weights are read through one fixed reference code that belongs to no
task. Holding the input constant is the whole point. A task's own code moves
while the task is being learned, so weights generated from it mix two causes:
the generator changed, and the code changed. The reference code never changes,
so `delta_w_target` isolates the first.

Nothing here trains, forks or evaluates. One call generates one set of weights
and takes two norms, so a boundary measurement costs milliseconds and needs no
data. The generator trunk is Linear and ReLU only, with no dropout and no batch
normalisation, so train and eval mode make no difference to what it produces
and this module does not touch module modes.

The rank and dormancy measurements read the network the reference code
generates, for the same reason: they ask what kind of network this generator
now writes, with nothing else allowed to vary.

`BoundaryLog` puts the whole set together and writes one JSON line per
boundary, so a run only has to call it:

    log = BoundaryLog(path, hypernet, target, trainer, image_sets,
                      study=..., order=..., seed=...)
    log.record(0)                                # the fresh generator
    for t, task in enumerate(order, start=1):
        rows, watch = loss_progress_recorder(hypernet, target, trainer, task)
        trainer.learn(task, protected, on_step=watch)
        log.record(t, task, progress_rows=rows)

The pieces are also callable on their own, which is how the tests use them.
"""

import json
import math
from pathlib import Path

import torch
from torch.func import functional_call
from torch.nn.functional import cross_entropy

from .probe import _features_and_logits, effective_rank

# Fixed so that every run, every seed and every order reads the same reference
# code. Changing it makes new numbers incomparable with the old ones.
REFERENCE_SEED = 20261030

# Kumar et al. 2021 define srank with delta = 0.01, and the adapter study uses
# that value, so the two sets of numbers line up.
SRANK_DELTA = 0.01


def reference_code(hypernet, seed=REFERENCE_SEED):
    """One fixed task code, belonging to no task and never trained.

    Drawn on the CPU from its own generator so the value does not depend on the
    device, on the run's seed, or on how much randomness the run has already
    used. Calling this twice gives the same code.
    """
    stream = torch.Generator().manual_seed(seed)
    code = torch.randn(hypernet.config.code_dim, generator=stream)
    return code.to(hypernet.config.torch_device)


@torch.no_grad()
def flatten(hypernet, code):
    """The two weight vectors that describe the model right now, on the CPU.

    `target` is every weight the generator writes for this code, concatenated
    in a fixed name order so two calls line up element for element. `generator`
    is the trunk and head parameters, which are what learning actually updates.

    Both are moved to the CPU. A ResNet50's weights are about 100 MB in float32,
    and a boundary measurement should not hold graphics memory while the next
    task trains.
    """
    weights = hypernet.weights_from_code(code)
    target = torch.cat([weights[name].reshape(-1) for name in sorted(weights)])
    generator = torch.cat([p.reshape(-1) for p in hypernet.generator_parameters()])
    return {"target": target.detach().float().cpu(),
            "generator": generator.detach().float().cpu()}


def angle(here, began):
    """The angle between two weight vectors, in degrees.

    Distance and size together still leave one thing unsaid. Weights that
    double in size without turning at all travel a long way, and weights that
    turn without growing may travel the same distance. Those are different
    things happening to a network, and `delta_w` alone cannot tell them apart.
    This is the part it cannot see.

    The dot product is taken in double precision, which is not fussiness. A
    ResNet50's weight vector has about 25 million entries, and a float32 dot
    product over that many terms accumulates enough rounding error to read a
    cosine of 1.003, which is not a cosine at all. The error is near 3e-3 while
    a one percent move turns the vector by about 5e-5 of a cosine, so the
    cheaper sum hides exactly the signal this measurement exists to find.

    The angle is taken from the distance between the two unit vectors rather
    than from the arc cosine of their dot product. Both are the same angle on
    paper. They are not the same in floating point: near zero degrees the arc
    cosine throws away about half the digits it is given, and near zero degrees
    is where this measurement is expected to spend its whole life. The same
    form also makes a vector against itself read exactly zero, which is what
    the t = 0 row has to say, and keeps the arc sine away from the NaN the
    boundary record refuses to write.
    """
    here, began = here.double(), began.double()
    apart = float((here / here.norm() - began / began.norm()).norm())
    return 2 * math.degrees(math.asin(min(apart / 2, 1.0)))


def weight_change(now, start):
    """Relative distance travelled, current size, and direction, for both vectors.

    `start` is a `flatten` result from the boundary this run counts from,
    normally t = 0. Comparing a vector with itself gives exactly zero, which is
    what the t = 0 row should read, for the distance and for the angle.
    """
    record = {}
    for part in ("target", "generator"):
        here, began = now[part], start[part]
        record[f"norm_{part}"] = float(here.norm())
        record[f"delta_w_{part}"] = float((here - began).norm() / began.norm())
        record[f"angle_{part}"] = angle(here, began)
    return record


# -- how many directions the features use ------------------------------------

def srank(features, delta=SRANK_DELTA):
    """The smallest number of directions holding all but `delta` of the signal.

    Kumar et al. 2021. Sort the singular values largest first, add them up as a
    running share of the total, and count how many are needed to reach
    1 - delta. Unlike effective rank this is a whole number, and it ignores the
    long tail of tiny directions rather than letting them contribute.

    Both are reported because each misses something. Effective rank is swayed
    by a tail of near-zero directions; srank throws that tail away entirely.
    """
    values = torch.linalg.svdvals(features.double())
    shares = torch.cumsum(values, 0) / values.sum()
    return int((shares < 1 - delta).sum().item()) + 1


@torch.no_grad()
def features(hypernet, target, trainer, images, code, *, batch_size=64):
    """The classifier's input for one set of images, under one fixed code.

    The network is the one the reference code generates, so this is a property
    of the generator rather than of any learned task.

    Batch-normalisation statistics come from `trainer.buffer_template`, the
    clean set every new task starts from. They are the same at every boundary,
    so a change in these features can only come from the weights. Using a
    learned task's statistics instead would let two things move at once.

    Evaluation mode is forced for the same reason it is forced in the probe: a
    BatchNorm layer left in training mode rescales using whatever batch is in
    front of it, which revives a nearly dead signal and hides what is being
    measured. The previous modes are put back afterwards.
    """
    weights = hypernet.weights_from_code(code)
    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    collected = []
    try:
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size].to(trainer.device)
            # task is unused once weights and buffers are both supplied.
            captured, _ = _features_and_logits(hypernet, target, trainer, None, batch,
                                               weights=weights,
                                               buffers=trainer.buffer_template)
            collected.append(captured.float().cpu())
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])
    return torch.cat(collected)


def ranks(hypernet, target, trainer, image_sets, code, *, batch_size=64):
    """Effective rank and srank on each fixed image set.

    `image_sets` maps a name to a tensor of images. Three sets are worth
    keeping apart: images from the learned tasks, images from a held-out task
    in the same dataset, and images from a different dataset altogether. The
    adapter plasticity study measured rank on the current task's images first
    and had to redo the whole analysis on fixed sets, because that mixed "the
    representation of this data changed" with "the representation changed".

    Returns one entry per set, keyed by `{measure}_{set name}` so the result
    merges straight into the boundary record.

    A generator can stop writing a usable network. Weights that have grown far
    enough overflow in the forward pass, and the feature matrix comes back with
    infinities or NaNs in it. The singular value decomposition cannot run on
    such a matrix and raises, which would end a run hours in and lose every row
    it had not written yet. A dead generator is a result, not an accident, so
    the share of non-finite values is recorded and the two rank measures are
    recorded as NaN rather than raising.
    """
    record = {}
    for name, images in image_sets.items():
        matrix = features(hypernet, target, trainer, images, code, batch_size=batch_size)
        finite = torch.isfinite(matrix)
        record[f"nonfinite_{name}"] = float((~finite).double().mean().item())
        if finite.all():
            record[f"effective_rank_{name}"] = effective_rank(matrix)
            record[f"srank_{name}"] = srank(matrix)
        else:
            record[f"effective_rank_{name}"] = float("nan")
            record[f"srank_{name}"] = float("nan")
        record[f"images_{name}"] = int(matrix.shape[0])
    return record


# -- how many units have stopped responding ----------------------------------

# Sokar et al. 2023 report several cut-offs rather than one, and the adapter
# study keeps all three, so the same three are kept here.
THRESHOLDS = (0.01, 0.025, 0.1)


def activation_sites(module, run):
    """Total absolute activation per unit at every ReLU call `run` makes.

    A site is one call, not one module. Torchvision's ResNet blocks build a
    single `nn.ReLU` and call it three times, so hooking modules and keying by
    name would fold three different places in the network into one. Calls
    happen in a fixed order for a fixed architecture, so the position of a call
    identifies it, and the same position means the same place on every batch.

    `run` may push several batches through. The sums accumulate across all of
    them, so the result covers the whole image set and not just the last batch.

    Totals are returned rather than means. Every unit in a site is summed over
    the same number of values, and `dormant_fraction` divides each site by its
    own mean, so that number cancels and never needs carrying around.
    """
    sums, position = [], [0]

    def hook(_module, _inputs, output):
        index = position[0]
        values = output.detach().float().abs()
        # Unit means channel for a convolution and neuron for a linear layer,
        # which is dimension 1 either way. Everything else is summed over.
        total = values.sum(dim=[0] + list(range(2, values.dim())))
        if index == len(sums):
            sums.append(total)
        else:
            sums[index] += total
        position[0] = index + 1

    handles = [child.register_forward_hook(hook)
               for child in module.modules() if isinstance(child, torch.nn.ReLU)]
    try:
        run(lambda: position.__setitem__(0, 0))
    finally:
        for handle in handles:
            handle.remove()
    return sums


def dormant_fraction(sums, thresholds=THRESHOLDS):
    """The share of units that have gone quiet, at each cut-off.

    Sokar et al. 2023. A unit's score is its mean absolute activation divided
    by the mean over all units in the same site. The per-unit division by the
    number of values cancels between the two, so `sums` holds totals and the
    scores come out the same. A score of 1 means an
    ordinary unit and a score near 0 means one that has stopped contributing.
    Scoring within a site matters: sites differ in scale by orders of
    magnitude, and a single network-wide mean would mark whole quiet layers as
    dormant and whole loud ones as healthy.

    A site whose units are all exactly zero has no mean to divide by. Every
    unit there has stopped responding, so the whole site counts as dormant.
    """
    flagged = {threshold: 0 for threshold in thresholds}
    units = 0
    for total in sums:
        units += total.numel()
        if total.mean() <= 0:
            for threshold in thresholds:
                flagged[threshold] += total.numel()
            continue
        score = total / total.mean()
        for threshold in thresholds:
            flagged[threshold] += int((score <= threshold).sum())
    record = {f"dormant_{threshold}": flagged[threshold] / units
              for threshold in thresholds}
    record["units"] = units
    return record


@torch.no_grad()
def dormancy(hypernet, target, trainer, image_sets, code, *, batch_size=64):
    """Dormant-unit fractions on each fixed image set.

    Same inputs and the same reasoning as `ranks`: the network the reference
    code generates, clean batch-normalisation statistics, evaluation mode,
    fixed image sets. Nothing is changed and nothing is left behind.
    """
    weights = hypernet.weights_from_code(code)
    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    record = {}
    try:
        for name, images in image_sets.items():
            def run(reset, images=images):
                for start in range(0, len(images), batch_size):
                    reset()
                    _features_and_logits(hypernet, target, trainer, None,
                                         images[start:start + batch_size].to(trainer.device),
                                         weights=weights,
                                         buffers=trainer.buffer_template)
            for key, value in dormant_fraction(activation_sites(target, run)).items():
                record[f"{key}_{name}"] = value
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])
    return record


# -- how much one update actually moved the loss ------------------------------

# The adapter study samples this every tenth update rather than every update.
# One extra forward pass in ten is about 5 percent added to stream time; every
# update would be closer to 50 percent, for a curve that looks the same.
LOSS_PROGRESS_EVERY = 10


def loss_progress(hypernet, target, trainer, task, record,
                  *, every=LOSS_PROGRESS_EVERY):
    """How far one update moved the loss on its own batch, as a fraction.

    Elsayed and Mahmood 2024. Take the batch the update was computed from, run
    it through the network again now that the update has landed, and compare.
    A fraction of 0.02 means the update cut this batch's loss by 2 percent.
    Falling progress at a fixed learning rate is the plainest sign of a model
    that has become hard to move.

    `record` is one `on_step` record from `UnCLe.learn`. Its `loss` field is
    the combined loss, task plus the weighted protection term, and the
    protection term cannot be recomputed here without the pre-task snapshot.
    So `task_loss` is the before value and cross entropy is the after value:
    the same quantity on both sides.

    Buffers are cloned before the forward pass. The network is still in
    training mode here, where batch normalisation normalises by this batch's
    own statistics and writes its running statistics back. Normalising by batch
    statistics is what we want, since that is how the before value was
    computed, but the write-back would corrupt the task's real buffers. The
    clone takes the write and is thrown away.

    Returns None on the steps that are not sampled, and on step 0, which has no
    update behind it. A step whose before value is exactly zero also returns
    None: there is no fraction of zero.
    """
    step = record.get("step", 0)
    if step == 0 or step % every or "images" not in record:
        return None
    before = record["task_loss"]
    if before == 0:
        return None
    buffers = {name: value.clone()
               for name, value in trainer.task_buffers[task].items()}
    # The forward pass is guarded here rather than by the caller, because this
    # is the only place that touches the model. UnCLe.learn already wraps its
    # callbacks this way; the study's own loop does not, and a measurement that
    # consumed randomness would shift every batch that followed it.
    devices = (list(range(torch.cuda.device_count()))
               if trainer.device.type == "cuda" else [])
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        scores = functional_call(target,
                                 (hypernet.weights_for(task), buffers),
                                 (record["images"].to(trainer.device),),
                                 strict=True)
        after = float(cross_entropy(scores, record["labels"].to(trainer.device)))
    return {"step": step, "epoch": record["epoch"], "loss_before": before,
            "loss_after": after, "loss_progress": (before - after) / before}


def loss_progress_recorder(hypernet, target, trainer, task,
                           *, every=LOSS_PROGRESS_EVERY):
    """A list to read afterwards, and the `on_step` callback that fills it.

    Pass the callback as `on_step` to `UnCLe.learn`. The trainer already runs
    callbacks under `no_grad`, inside a forked random number generator, and
    puts module training modes back afterwards, so nothing here can reach the
    run being measured.

        rows, watch = loss_progress_recorder(hypernet, target, trainer, task)
        trainer.learn(task, protected, on_step=watch)
    """
    rows = []

    def watch(record):
        row = loss_progress(hypernet, target, trainer, task, record, every=every)
        if row is not None:
            rows.append(row)

    return rows, watch


# -- writing the boundary record ---------------------------------------------

def indicator_key(study, order, seed):
    """Where one run's boundary record lives in R2.

    One file per run, in the same shape as the probe runs, so a stream that
    crashes at task six resumes from its own file instead of starting again.
    """
    return f"uncle/indicators/{study}/{order}/seed_{seed}.jsonl"


class BoundaryLog:
    """Every indicator for one run, one JSON line per task boundary.

    The line carries the run's identity, the boundary number, the task just
    learned, and every measure. Measures that depend on an image set have the
    set's name in the key, so one flat line holds all three sets and the file
    needs no nesting.

    Two files are written. The record itself is `path`, appended to as the run
    proceeds. Beside it sits `path` with `.baseline.pt` in place of `.jsonl`,
    holding the two weight vectors from boundary zero. That second file is
    what makes a resume possible: relative weight change is measured against
    boundary zero, and once the generator has moved, boundary zero cannot be
    recreated from anything else the run saves.

    A boundary already in the file is skipped rather than rewritten, so a
    resumed run picks up exactly where it stopped.
    """

    def __init__(self, path, hypernet, target, trainer, image_sets, *,
                 study, order, seed):
        self.path = Path(path)
        self.baseline_path = self.path.with_suffix(".baseline.pt")
        self.hypernet, self.target, self.trainer = hypernet, target, trainer
        self.image_sets = image_sets
        self.labels = {"study": study, "order": order, "seed": seed}
        self.code = reference_code(hypernet)

        self.written = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.written.add(json.loads(line)["t"])

        if self.baseline_path.exists():
            self.start = torch.load(self.baseline_path, map_location="cpu")
        elif self.written:
            raise ValueError(
                f"{self.path} has rows but {self.baseline_path} is missing. "
                "Weight change is measured against boundary zero, which cannot "
                "be recreated once the generator has moved.")
        else:
            self.start = None

    def record(self, t, task=None, *, progress_rows=()):
        """Measure everything at this boundary and append one line.

        `t` counts boundaries, so t = 0 is the fresh generator before any task
        and `task` is None there. `progress_rows` is the list a
        `loss_progress_recorder` filled while the task at this boundary was
        being learned; it is empty at t = 0.

        Returns the row, or None if this boundary is already in the file.
        """
        if t in self.written:
            return None

        now = flatten(self.hypernet, self.code)
        if self.start is None:
            self.start = now
            self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.start, self.baseline_path)

        row = {**self.labels, "t": t, "task": task}
        row.update(weight_change(now, self.start))
        row.update(ranks(self.hypernet, self.target, self.trainer,
                         self.image_sets, self.code))
        row.update(dormancy(self.hypernet, self.target, self.trainer,
                            self.image_sets, self.code))
        row.update(progress_summary(progress_rows))

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.written.add(t)
        return row


def progress_summary(rows):
    """The loss progress curve for one task, and its mean.

    The mean is what gets compared between boundaries: a falling mean at a
    fixed learning rate means the model has become harder to move. The curve
    is kept because a mean hides whether the task started slow or ended slow.

    An empty list, which is what boundary zero has, gives a mean of None rather
    than an error. There was no task, so there is no number.
    """
    values = [row["loss_progress"] for row in rows]
    return {"loss_progress_mean": sum(values) / len(values) if values else None,
            "loss_progress_curve": [[row["step"], row["loss_progress"]]
                                    for row in rows]}


# -- riding along with a stream run ------------------------------------------

def fixed_image_sets(datasets, *, count=256, seed=REFERENCE_SEED):
    """One fixed tensor of images per named dataset, the same at every boundary.

    The adapter plasticity study first measured rank and dormant units on the
    current task's images, then had to redo the whole analysis on fixed sets,
    because that confused "the representation of this data changed" with "the
    representation changed". Starting where that correction ended costs nothing.

    Images are drawn without replacement from a generator seeded here, so two
    runs, two orders and two seeds all read the same pictures and only the
    model differs.
    """
    chosen = {}
    for name, dataset in datasets.items():
        stream = torch.Generator().manual_seed(seed)
        picked = torch.randperm(len(dataset), generator=stream)[:count]
        chosen[name] = torch.stack([dataset[int(index)][0] for index in picked])
    return chosen


class StreamObserver:
    """Attaches the whole indicator set to a stream run, as a passenger.

    The run owns two hooks. `step` is called after every update while a task is
    being learned, and feeds the loss progress curve. `boundary` is called
    wherever the run saves its state, and writes one line per task boundary.

    `boundary` is called more often than once per task, because the run also
    saves at epoch boundaries and at the start of each request. That is
    harmless: boundaries are numbered by how many tasks have been learned, and
    a number already in the file is returned from immediately, before anything
    is measured. The first call at each number is the one that lands, and it is
    always the save that follows a completed task.

    The log cannot be built before the run starts, because the run builds the
    model. It is built on the first `boundary` call instead, which happens
    before the first update.
    """

    def __init__(self, path, image_sets, *, study, order, seed,
                 every=LOSS_PROGRESS_EVERY):
        self.path, self.image_sets, self.every = path, image_sets, every
        self.labels = {"study": study, "order": order, "seed": seed}
        self.log = None
        self.rows = []

    def boundary(self, trainer, t, task):
        """Write this boundary, if it is not already written. Returns the row."""
        if self.log is None:
            self.log = BoundaryLog(self.path, trainer.hypernet, trainer.target,
                                   trainer, self.image_sets, **self.labels)
        row = self.log.record(t, task, progress_rows=self.rows)
        if row is not None:
            # The curve belongs to the task that just finished, not the next one.
            self.rows = []
        return row

    def step(self, trainer, record):
        """Sample the loss progress of one update. Most calls do nothing."""
        row = loss_progress(trainer.hypernet, trainer.target, trainer,
                            record["task"], record, every=self.every)
        if row is not None:
            self.rows.append(row)
