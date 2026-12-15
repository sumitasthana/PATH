"""Stage 2: the same soak and the same audit, on a network with no
hypernetwork in it.

Why this exists. Every experiment where the cheap indicators disagree with
directly measured learning ability was run on the hypernetwork. A reviewer
can therefore say the indicators are fine and the hypernetwork is strange.
This script removes that escape hatch by running the identical protocol on an
ordinary network trained by ordinary backpropagation:

  1. Train one shared trunk and one classifier per group through the same
     nine-group stream, in the same order, with the same settings.
  2. Save the trunk at the end of the stream. The published control run
     (notebook 51) saved its readings but not its weights, which is why this
     has to train again rather than load.
  3. Soak it: keep training on one group's pictures with the labels shuffled,
     and keep the damage. Stop at 0, 1,000 and 2,000 steps.
  4. At each stop, measure learning ability directly, by training a discarded
     copy on a group the model has never seen and scoring it. Repeat it five
     times so the answer has a noise floor.
  5. At each stop, also read the cheap indicators, through both BatchNorm
     routes and at enough pictures that srank cannot sit on its ceiling.

If the indicators fail here too, the failure is not about hypernetworks.

Two backbones. `resnet50` is the paper's own architecture, so it is the
direct control. `vgg16_bn` is a plain stack with BatchNorm and no residual
connections, which is the test of whether anything here depends on residual
blocks.

  python scripts/revision/stage2_stream.py --backbone resnet50 --seeds 0 1 2 3 4
  python scripts/revision/stage2_stream.py --backbone vgg16_bn --seeds 0 1 2
  python scripts/revision/stage2_stream.py --smoke

This is the long job. Each seed trains a full nine-group stream before
anything is measured. Everything is saved to R2 as it goes and a restarted
run skips whatever is already finished, so it is safe to stop.

Needs R2_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in the
environment or in the checkout's .env file.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import hyper

BUCKET = "uncle-experiments"
STUDY_ID = "plasticity_loss_plain_v1"

# The published hypernetwork streams. Read only, and only for their training
# settings, so this control trains at the rate those streams used.
SOURCE_STUDY = "plasticity_revised_v1"
ORDER = "order_A"

# --- the soak, at the hypernetwork run's settings --------------------------
# Every one of these is notebook 62's, unchanged, so the two sides of the
# comparison differ by the architecture and nothing else.
SOAK_GROUP = "2"          # learned by every ordering, unlearned by none
SOAK_IMAGES = 2000
SPLIT_SEED = 606          # which pictures land in which split
SOAK_LABEL_SEED = 5801    # which wrong label each picture gets, drawn once
SOAK_POINTS = [0, 1000, 2000]
SOAK_BATCH = 64

# --- the direct probe, at the published streams' settings ------------------
PROBE_GROUP = "9"         # held out, never in any stream
TRAIN_PER_CLASS = 240     # 4,800 training pictures over twenty classes
VAL_PER_CLASS = 20        # 400 pictures, used only to pick the rate
PROBE_STEPS = 250
PROBE_BATCH = 64
PROBE_RATES = [1e-4, 3e-4, 1e-3]
REPETITIONS = 5

# --- the indicators --------------------------------------------------------
PUBLISHED_IMAGES = 256    # kept so these numbers sit beside the published ones
BATCH_SIZE = 64


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", choices=["resnet50", "vgg16_bn"],
                        default="resnet50")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--images", type=int, default=2048,
                        help="Pictures per indicator reading set. Default "
                             "2048, which is what keeps srank off its "
                             "ceiling.")
    parser.add_argument("--repetitions", type=int, default=REPETITIONS,
                        help="Probe repetitions per reading point. This is "
                             "what the probe's noise floor is built from.")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Override the rate. By default the published "
                             "streams' own rate is used, read back from their "
                             "training plan, because a control trained at a "
                             "different rate is not a control.")
    parser.add_argument("--skip-probe", action="store_true",
                        help="Indicators only. Useful for a second pass that "
                             "only needs the cheap readings.")
    parser.add_argument("--smoke", action="store_true",
                        help="One seed, one epoch, a handful of steps. For "
                             "checking the script runs, not for results.")
    parser.add_argument("--no-upload", action="store_true")
    return parser.parse_args()


# --- the network -----------------------------------------------------------

def build_trunk(backbone, seed, classes, device):
    """One shared trunk with its classifier removed, and the width it leaves.

    The seed is set before the trunk is built, so two runs at the same seed
    start from the same weights.

    For `resnet50` this is the study's own target network, built the same way
    the hypernetwork builds the network it writes weights into, so the two
    sides of the comparison have the same architecture. Its classifier is
    replaced by a pass-through, leaving the 2,048 numbers the indicators are
    read on.

    For `vgg16_bn` the stem is left alone, because VGG has no 7x7 stride-2
    stem to fix, and the pooling before the classifier is narrowed to one
    number per channel. That leaves 512 numbers rather than 25,088, which is
    both the right place to read, matching where ResNet is read, and small
    enough that the singular value decomposition stays cheap.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if backbone == "resnet50":
        from uncle.config import Config, study_defaults
        from uncle.hypernet import build_target

        config = Config(**study_defaults(ORDER), seed=seed, device=device)
        trunk = build_target(config)
        width = trunk.fc.in_features
        trunk.fc = nn.Identity()
    else:
        from torchvision.models import vgg16_bn

        trunk = vgg16_bn(weights=None)
        # One number per channel instead of a 7 by 7 grid. At 64 by 64 input
        # the feature maps are 2 by 2 by the end, so the stock 7 by 7 pooling
        # would upsample them, which measures the pooling and not the network.
        trunk.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        width = 512
        trunk.classifier = nn.Identity()

    # build_target leaves gradients off, because the hypernetwork never trains
    # the network directly. Here it is the thing being trained.
    trunk.requires_grad_(True)
    heads = nn.ModuleDict({name: nn.Linear(width, classes)
                           for name in STREAM_GROUPS})
    return trunk.to(device), heads.to(device), width


def buffer_snapshot(model):
    """A copy of every BatchNorm running statistic, to put back later."""
    return {name: value.detach().clone() for name, value in model.named_buffers()}


def load_buffers(model, state):
    """Write a saved set of running statistics back into the model."""
    import torch

    with torch.no_grad():
        for name, value in model.named_buffers():
            value.copy_(state[name])


# --- reading the network ---------------------------------------------------

def read_features(trunk, images, device, batch_size=BATCH_SIZE):
    """The classifier's inputs for one set of pictures.

    Evaluation mode is forced. In training mode a BatchNorm layer rescales
    using whatever batch is in front of it, which can revive a nearly dead
    signal and hide the thing being measured.
    """
    import torch

    was_training = trunk.training
    trunk.eval()
    try:
        collected = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = images[start:start + batch_size].to(device)
                collected.append(trunk(batch).float().cpu())
        return torch.cat(collected)
    finally:
        trunk.train(was_training)


def read_dormant(trunk, images, device, batch_size=BATCH_SIZE):
    """The share of units that have gone quiet, at three cut-offs.

    The counting is the library's own, so these numbers go through the same
    arithmetic as the study's published ones. This reads every ReLU in the
    network, not only the numbers at the classifier, so it is the broadest of
    the indicators.
    """
    import torch
    from uncle.plasticity_indicators import activation_sites, dormant_fraction

    was_training = trunk.training
    trunk.eval()
    try:
        with torch.no_grad():
            def run(reset):
                for start in range(0, len(images), batch_size):
                    # The sums are keyed by the position of each ReLU call, so
                    # the counter goes back to zero at the start of every
                    # batch.
                    reset()
                    trunk(images[start:start + batch_size].to(device))
            return dormant_fraction(activation_sites(trunk, run))
    finally:
        trunk.train(was_training)


def read_indicators(trunk, start_buffers, image_sets, sizes, device, labels):
    """Every indicator at one point, both buffer routes, all picture sets.

    `own` statistics are the ones the network built up while it trained, which
    is what anyone reading an ordinary network would use. `start` statistics
    are the untouched ones it was born with, which is the route the paper's
    hypernetwork numbers were read through. Keeping both is what makes this
    control comparable with the hypernetwork result on either route.
    """
    import torch

    rows = []
    live = buffer_snapshot(trunk)
    try:
        for route in ("own", "start"):
            load_buffers(trunk, live if route == "own" else start_buffers)
            for set_name, images in image_sets.items():
                matrix = read_features(trunk, images, device)
                for count in sizes:
                    part = matrix[:count]
                    raw_e, raw_s = common.rank_pair(part, centre=False)
                    mid_e, mid_s = common.rank_pair(part, centre=True)
                    quiet = read_dormant(trunk, images[:count], device)
                    rows.append(dict(
                        buffers=route, images=set_name,
                        effective_rank=raw_e, srank=raw_s,
                        effective_rank_centred=mid_e, srank_centred=mid_s,
                        mean_share=common.mean_share(part),
                        nonfinite=float((~torch.isfinite(part))
                                        .double().mean().item()),
                        **quiet,
                        n_images=int(part.shape[0]),
                        feature_width=int(part.shape[1]), **labels))
    finally:
        load_buffers(trunk, live)
    return rows


# --- training --------------------------------------------------------------

def train_group(trunk, head, dataset, seed, epochs, batch_size, rate, device):
    """Train the shared trunk and this group's classifier.

    Returns the mean loss of each epoch, which is the cheapest way to see that
    learning happened at all.
    """
    import torch
    from torch.nn import functional
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=generator, num_workers=2, drop_last=False)
    optimizer = torch.optim.Adam([*trunk.parameters(), *head.parameters()],
                                 lr=rate)
    trunk.train()
    head.train()
    losses = []
    for _ in range(epochs):
        running = 0.0
        for images, labels in loader:
            scores = head(trunk(images.to(device)))
            loss = functional.cross_entropy(scores, labels.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss while training.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item()
        losses.append(running / len(loader))
    return losses


def accuracy(trunk, head, dataset, device, batch_size=256):
    """Percent correct on one group's test split, through that group's head."""
    import torch
    from torch.utils.data import DataLoader

    trunk.eval()
    head.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=batch_size):
            scores = head(trunk(images.to(device)))
            correct += (scores.argmax(1) == labels.to(device)).sum().item()
            total += labels.numel()
    return 100.0 * correct / total


def soak(trunk, head, dataset, *, steps, rate, seed, device):
    """Train on shuffled labels and KEEP the change.

    This is the one place where training is not forked and thrown away. The
    probe copies the model, trains the copy and discards it. This does the
    opposite on purpose: the damage is the point.

    What trains is the trunk and the soaked group's own classifier, which is
    exactly what trains when the stream learns a group normally. The rate is
    the stream's own rate, so a reviewer can check that no dial was turned up
    to make damage more likely.

    Returns the loss averaged over the last fifty steps, which says how well
    the model has memorised the shuffled labels by the end of this stretch.
    """
    import torch
    from torch.nn import functional
    from torch.utils.data import DataLoader, RandomSampler

    optimizer = torch.optim.Adam([*trunk.parameters(), *head.parameters()],
                                 lr=rate)
    generator = torch.Generator().manual_seed(seed)
    # Sampling with replacement for a fixed number of steps, the way the probe
    # does, so the budget is the same whatever the set's size.
    loader = DataLoader(
        dataset, batch_size=SOAK_BATCH,
        sampler=RandomSampler(dataset, replacement=True,
                              num_samples=steps * SOAK_BATCH,
                              generator=generator))
    trunk.train()
    head.train()
    losses = []
    for images, labels in loader:
        scores = head(trunk(images.to(device)))
        loss = functional.cross_entropy(scores, labels.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite soak loss at step {len(losses)}.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    tail = losses[-50:] if len(losses) >= 50 else losses
    return sum(tail) / len(tail)


def probe_once(trunk, width, classes, sets, *, rate, steps, seed, device):
    """Train a discarded copy on an unseen group and report how well it learns.

    This is the direct measurement of plasticity: the ability to learn
    something new. Everything is restored afterwards, so measuring never
    changes the run being measured.

    The trunk is deep-copied rather than saved and reloaded, because the copy
    has to carry the BatchNorm running statistics as well as the weights, and
    those keep moving while the probe trains.

    The seed fixes both the batch order and the fresh classifier's starting
    values. It must depend on the repetition and never on the reading point,
    so that two reading points differ only by the state of the model.
    """
    import torch
    from torch import nn
    from torch.nn import functional
    from torch.utils.data import DataLoader, RandomSampler

    copy_trunk = copy.deepcopy(trunk)
    torch.manual_seed(seed)
    head = nn.Linear(width, classes).to(device)
    optimizer = torch.optim.Adam(
        [*copy_trunk.parameters(), *head.parameters()], lr=rate)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        sets["train"], batch_size=PROBE_BATCH,
        sampler=RandomSampler(sets["train"], replacement=True,
                              num_samples=steps * PROBE_BATCH,
                              generator=generator))
    copy_trunk.train()
    head.train()
    final = float("nan")
    for images, labels in loader:
        scores = head(copy_trunk(images.to(device)))
        loss = functional.cross_entropy(scores, labels.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite probe loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final = loss.item()
    scores = {name: accuracy(copy_trunk, head, sets[name], device)
              for name in ("val", "test")}
    del copy_trunk, head
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"final_loss": final, "val": scores["val"], "test": scores["test"]}


def probe(trunk, width, classes, sets, *, repetitions, steps, point, seed,
          device):
    """The probe repeated, with the learning rate picked on held-out pictures.

    Three rates are tried and the one with the best validation score wins.
    Validation is held apart from test, so the rate is never chosen on the
    numbers the result is reported from.

    Repetitions differ in the starting classifier as well as the batch order,
    or the spread they measure is too small and the noise floor built from it
    lets anything through.
    """
    runs = []
    for repetition in range(repetitions):
        # The reading point is deliberately left out of the seed, so the same
        # repetition at two points differs only by the model.
        probe_seed = 12345 + 1000 * repetition + 7 * seed
        for rate in PROBE_RATES:
            found = probe_once(trunk, width, classes, sets, rate=rate,
                               steps=steps, seed=probe_seed, device=device)
            runs.append(dict(point=point, repetition=repetition,
                             learning_rate=rate, **found))
    return runs


def best_test(runs, point, seed=None):
    """The test score at one point, at the rate the validation split chose.

    One score per repetition, because a repetition is one probe run and the
    three rates inside it are a choice, not three measurements. Averaging
    across the rates would mix a bad rate into the answer; taking the best
    validation score is how the rate was meant to be picked.

    `seed` of None pools every seed, which is the figure the final table
    reports. A seed given reports that stream alone, which is what the live
    log prints while the run is still going.
    """
    chosen = [r for r in runs if r["point"] == point
              and (seed is None or r["seed"] == seed)]
    scores = []
    for key in sorted({(r["seed"], r["repetition"]) for r in chosen}):
        here = [r for r in chosen if (r["seed"], r["repetition"]) == key]
        scores.append(max(here, key=lambda r: r["val"])["test"])
    return common.spread(scores)


# --- the stream ------------------------------------------------------------

STREAM_GROUPS = [str(index) for index in range(9)]


def balanced_split(labels, counts, seed):
    """Row numbers for disjoint splits, equal numbers from every class.

    Works on the labels alone, so no picture is read here. This is notebook
    62's, so the probe's training split and the soak's picture set are the
    same ones the hypernetwork run used.
    """
    import torch

    by_class = {}
    for row, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(row)
    stream = torch.Generator().manual_seed(seed)
    splits = [[] for _ in counts]
    for _, rows in sorted(by_class.items()):
        if len(rows) < sum(counts):
            raise RuntimeError(f"A class has {len(rows)} pictures, "
                               f"needs {sum(counts)}.")
        order = [rows[j] for j in torch.randperm(len(rows), generator=stream).tolist()]
        at = 0
        for which, how_many in enumerate(counts):
            splits[which] += order[at:at + how_many]
            at += how_many
    taken = [row for split in splits for row in split]
    assert len(set(taken)) == len(taken), "A picture landed in two splits."
    return splits


def main():
    args = parse_args()
    device, gpu, head_revision = common.setup()

    import torch
    from torch.utils.data import ConcatDataset, Subset
    from uncle.config import Config, study_defaults
    from uncle.plasticity_indicators import fixed_image_sets
    from uncle.probe import RandomLabels
    from uncle.streams import build_tasks
    from uncle.tasks import PARTITIONS

    scratch = common.data_home()
    cache = scratch / f"revision-stage2-{args.backbone}"
    cache.mkdir(parents=True, exist_ok=True)
    data_root = scratch / "data/tiny-imagenet-200"
    store = common.connect(BUCKET)

    # The settings the published streams were trained with, read back from
    # their own training plan rather than taken from the library defaults.
    # This matters more than it looks. Config's default learning rate is 1e-3,
    # which is the value the sweep rejected: it came last of five and left the
    # first group at 11.1 percent against a 5 percent floor. The streams this
    # control is compared against ran at the rate the sweep chose, and a
    # control trained at a rejected rate is not a control.
    settings = Config(**study_defaults(ORDER), seed=0, device=device)
    plan = hyper.load_plan(store, SOURCE_STUDY, cache)
    epochs = int(plan.get("epochs", settings.epochs))
    rate = float(plan.get("learning_rate", settings.learning_rate))
    batch = int(plan.get("batch_size", settings.batch_size))
    classes = int(plan.get("classes_per_task", settings.classes_per_task))
    if rate != settings.learning_rate:
        print(f"Using the published streams' rate {rate}, not the library "
              f"default {settings.learning_rate}.")
    if args.learning_rate is not None:
        rate = args.learning_rate
        print(f"Overridden on the command line: training at {rate}.")
    soak_points = list(SOAK_POINTS)
    probe_steps = PROBE_STEPS

    if args.smoke:
        args.seeds = args.seeds[:1]
        args.images = 128
        args.repetitions = 1
        epochs = 1
        soak_points = [0, 20]
        probe_steps = 10
        print("SMOKE RUN: one epoch, twenty soak steps. Not results.")

    print(f"Backbone {args.backbone}, ordering {ORDER}, seeds {args.seeds}")
    print(f"{epochs} epochs per group, batch {batch}, Adam at {rate}, "
          f"{classes} classes per group")

    needed = tuple(STREAM_GROUPS + [PROBE_GROUP])
    tasks = build_tasks(root=data_root, partition_path=PARTITIONS[classes],
                        partition_seed=42, include=needed, download=True)
    print(f"Loaded Tiny ImageNet pictures for {len(needed)} groups")

    # The probe's splits, at the published streams' sizes. Validation is held
    # apart from test so the rate is never chosen on the reported numbers.
    base = tasks[PROBE_GROUP]["train"]
    train_rows, val_rows = balanced_split(
        [base[i][1] for i in range(len(base))],
        [TRAIN_PER_CLASS, VAL_PER_CLASS], SPLIT_SEED)
    probe_sets = {"train": Subset(base, train_rows),
                  "val": Subset(base, val_rows),
                  "test": tasks[PROBE_GROUP]["test"]}
    print(f"probe group {PROBE_GROUP}: {len(train_rows)} train, "
          f"{len(val_rows)} validation, {len(probe_sets['test'])} test")

    # The soak set: the same pictures every time, their real labels thrown
    # away and replaced by one fixed random draw, shared by every reading
    # point. A fresh draw would make the points incomparable, because an
    # easier draw would read as more capacity to change.
    per_class, remainder = divmod(SOAK_IMAGES, classes)
    if remainder:
        raise ValueError(f"{SOAK_IMAGES} pictures do not divide over {classes} classes.")
    soak_base = tasks[SOAK_GROUP]["train"]
    soak_rows, = balanced_split(
        [soak_base[i][1] for i in range(len(soak_base))], (per_class,), SPLIT_SEED)
    soak_set = RandomLabels(Subset(soak_base, soak_rows), classes, SOAK_LABEL_SEED)
    chance = math.log(classes)
    print(f"soak group {SOAK_GROUP}: {len(soak_set)} pictures, labels "
          f"shuffled with seed {SOAK_LABEL_SEED}")
    print(f"Chance for {classes} classes is ln({classes}) = {chance:.3f}. "
          "The soak has to end well below that.")

    image_sets = fixed_image_sets({
        "in_stream": ConcatDataset([tasks[name]["test"] for name in STREAM_GROUPS]),
        "probe": tasks[PROBE_GROUP]["test"],
    }, count=args.images)
    sizes = sorted({min(PUBLISHED_IMAGES, args.images), args.images})
    for name, images in image_sets.items():
        print(f"indicator set {name:<10} {tuple(images.shape)}")

    label = f"{args.backbone}_soak_{max(soak_points)}"
    indicators = common.Results(
        None if args.no_upload else store,
        f"uncle/noise_soak/{STUDY_ID}/{label}_indicators.jsonl",
        cache / f"{label}_indicators.jsonl",
        lambda row: (row["backbone"], row["seed"], row["point"],
                     row["buffers"], row["images"], row["n_images"]))
    probes = common.Results(
        None if args.no_upload else store,
        f"uncle/noise_soak/{STUDY_ID}/{label}_probe.jsonl",
        cache / f"{label}_probe.jsonl",
        lambda row: (row["backbone"], row["seed"], row["point"],
                     row["repetition"], row["learning_rate"]))
    stream_log = common.Results(
        None if args.no_upload else store,
        f"uncle/noise_soak/{STUDY_ID}/{label}_stream.jsonl",
        cache / f"{label}_stream.jsonl",
        lambda row: (row["backbone"], row["seed"], row["stage"], row["point"]))

    def trunk_key(seed, point):
        return (f"uncle/checkpoints/{STUDY_ID}/{args.backbone}/{ORDER}/"
                f"seed_{seed}/soaked_{point}.pt")

    for seed in args.seeds:
        started = time.perf_counter()
        common.rule(f"{args.backbone}  seed {seed}")
        trunk, heads, width = build_trunk(args.backbone, seed, classes, device)
        # The statistics the network was born with. The paper's hypernetwork
        # numbers are read through the equivalent of these, so they are kept
        # from the start and never updated.
        start_buffers = buffer_snapshot(trunk)

        # --- the stream ----------------------------------------------------
        # Step 0 of the soak is the end of the stream, so the stream has to
        # run before anything is measured. If that checkpoint is already in
        # R2 from an earlier session, it is loaded instead.
        resume = trunk_key(seed, 0)
        if store.info(resume) is not None:
            payload = torch.load(store.download(resume, cache),
                                 map_location=device, weights_only=False)
            trunk.load_state_dict(payload["trunk"])
            heads.load_state_dict(payload["heads"])
            start_buffers = {name: value.to(device)
                             for name, value in payload["start_buffers"].items()}
            print("Loaded the trained stream from R2; not training again.")
            del payload
        else:
            for position, group in enumerate(STREAM_GROUPS, start=1):
                losses = train_group(trunk, heads[group], tasks[group]["train"],
                                     seed + position, epochs, batch, rate, device)
                scored = accuracy(trunk, heads[group], tasks[group]["test"], device)
                print(f"  learned group {group} ({position}/9): loss "
                      f"{losses[0]:.3f} -> {losses[-1]:.3f}, test {scored:.1f}%")
                stream_log.add([dict(backbone=args.backbone, seed=seed,
                                     stage="learn", point=position,
                                     group=group, first_epoch_loss=losses[0],
                                     last_epoch_loss=losses[-1],
                                     just_learned=scored,
                                     code_revision=head_revision, device=gpu)])
            save_trunk(store, trunk_key(seed, 0), cache, trunk, heads,
                       start_buffers, args.no_upload)
            print(f"  stream finished in "
                  f"{(time.perf_counter() - started) / 60:.1f} minutes")

        # --- soak, measuring at each stop ----------------------------------
        # Every soak point is saved, so a session that stopped partway loads
        # the point it needs rather than soaking the same steps again. The
        # readings resume on their own, by identity, so a point whose model is
        # saved but whose readings are missing is read without any training.
        done_steps = 0
        for point in soak_points:
            saved = store.info(trunk_key(seed, point)) is not None
            if saved and point != done_steps:
                payload = torch.load(store.download(trunk_key(seed, point), cache),
                                     map_location=device, weights_only=False)
                trunk.load_state_dict(payload["trunk"])
                heads.load_state_dict(payload["heads"])
                del payload
                done_steps = point
                print(f"  loaded the model at {point} soak steps")
            elif point > done_steps:
                loss = soak(trunk, heads[SOAK_GROUP], soak_set,
                            steps=point - done_steps, rate=rate,
                            seed=SOAK_LABEL_SEED + point, device=device)
                done_steps = point
                print(f"  soaked to {point} steps, loss {loss:.4f} "
                      f"(chance {chance:.3f})")
                stream_log.add([dict(backbone=args.backbone, seed=seed,
                                     stage="soak", point=point,
                                     soak_loss=loss, chance_loss=chance,
                                     code_revision=head_revision, device=gpu)])
                save_trunk(store, trunk_key(seed, point), cache, trunk, heads,
                           start_buffers, args.no_upload)

            if not indicators.has(args.backbone, seed, point, "own",
                                  "in_stream", sizes[-1]):
                rows = read_indicators(
                    trunk, start_buffers, image_sets, sizes, device,
                    dict(study=STUDY_ID, backbone=args.backbone, order=ORDER,
                         seed=seed, point=point, code_revision=head_revision,
                         device=gpu))
                indicators.add(rows)
                shown = [r for r in rows if r["buffers"] == "own"
                         and r["images"] == "in_stream"
                         and r["n_images"] == sizes[-1]][0]
                print(f"    indicators: effective rank "
                      f"{shown['effective_rank']:.4f}, srank {shown['srank']}, "
                      f"dormant 0.01 {shown.get('dormant_0.01', float('nan')):.4f}")

            if args.skip_probe:
                continue
            if probes.has(args.backbone, seed, point, args.repetitions - 1,
                          PROBE_RATES[-1]):
                print(f"    probe at {point}: already measured")
                continue
            runs = probe(trunk, width, classes, probe_sets,
                         repetitions=args.repetitions, steps=probe_steps,
                         point=point, seed=seed, device=device)
            probes.add([dict(study=STUDY_ID, backbone=args.backbone,
                             order=ORDER, seed=seed,
                             code_revision=head_revision, device=gpu, **run)
                        for run in runs])
            found = best_test(probes.rows, point, seed)
            print(f"    probe at {point}: {found['mean']:.2f}% "
                  f"(se {found['se']:.2f}, {found['n']} repetitions)")

        indicators.flush()
        probes.flush()
        stream_log.flush()
        print(f"  seed {seed} done in "
              f"{(time.perf_counter() - started) / 60:.1f} minutes")
        del trunk, heads
        if device == "cuda":
            torch.cuda.empty_cache()

    report(args, indicators.rows, probes.rows, sizes)


def save_trunk(store, key, cache, trunk, heads, start_buffers, no_upload):
    """Write the trunk, its classifiers and its birth statistics.

    The published control run saved its readings and not its weights, which is
    why this script has to train the stream again rather than load it. Saving
    here means that never happens twice, and it means a later question about
    these models can be answered without any training at all.
    """
    import torch

    path = Path(cache) / Path(key).name
    torch.save({"trunk": trunk.state_dict(), "heads": heads.state_dict(),
                "start_buffers": {name: value.cpu()
                                  for name, value in start_buffers.items()}},
               path)
    if not no_upload:
        store.upload(path, key, overwrite=True)
    path.unlink(missing_ok=True)


def report(args, indicator_rows, probe_rows, sizes):
    """Did the indicators follow the directly measured damage, or not?"""
    biggest = max(sizes)
    points = sorted({row["point"] for row in indicator_rows})
    if len(points) < 2:
        print("\nOnly one reading point, so there is nothing to compare.")
        return
    first, last = points[0], points[-1]

    common.rule(f"{args.backbone}: DID THE SOAK DAMAGE THE MODEL?")
    if probe_rows:
        start = best_test(probe_rows, first)
        end = best_test(probe_rows, last)
        change = end["mean"] - start["mean"]
        floor = (start["se"] ** 2 + end["se"] ** 2) ** 0.5
        print(f"Directly measured learning ability, averaged over seeds:")
        print(f"  at {first:>5} steps  {start['mean']:7.2f}%  "
              f"(se {start['se']:.2f})")
        print(f"  at {last:>5} steps  {end['mean']:7.2f}%  "
              f"(se {end['se']:.2f})")
        print(f"  change        {change:+7.2f} points, against a floor of "
              f"{floor:.2f}")
        if change < -floor:
            print("\nThe damage is real and clears its own noise. The "
                  "indicators below had")
            print("something to detect.")
        else:
            print("\nThe soak did not measurably reduce learning ability "
                  "here, so nothing below")
            print("is a test of the indicators. Soak further before reading "
                  "the next table.")
    else:
        print("The probe was skipped, so there is no direct measurement to "
              "compare against.")

    common.rule(f"{args.backbone}: DID THE INDICATORS FOLLOW?")
    print("A loss of plasticity predicts the rank measures FALL and the "
          "dormant fractions RISE.\n")
    print(f"{'route':>8}{'measure':>22}{'at ' + str(first):>12}"
          f"{'at ' + str(last):>12}{'change':>12}  agrees")
    common.rule()
    fields = [("effective_rank", "fall"), ("srank", "fall"),
              ("dormant_0.01", "rise"), ("dormant_0.1", "rise")]
    for route in ("own", "start"):
        for field, expected in fields:
            def average(point):
                values = [row.get(field) for row in indicator_rows
                          if row["buffers"] == route and row["point"] == point
                          and row["images"] == "in_stream"
                          and row["n_images"] == biggest]
                return common.spread([v for v in values
                                      if isinstance(v, (int, float))])["mean"]

            start_value, end_value = average(first), average(last)
            if start_value != start_value or end_value != end_value:
                continue
            change = end_value - start_value
            agrees = (change < 0) if expected == "fall" else (change > 0)
            print(f"{route:>8}{field:>22}{start_value:>12.4f}"
                  f"{end_value:>12.4f}{change:>+12.4f}  "
                  f"{'yes' if agrees else 'NO'}")
    print(f"\nsrank ceiling check: read at {biggest} pictures, so any srank "
          f"near {biggest} is")
    print("measuring the picture count and not the model.")


if __name__ == "__main__":
    main()
