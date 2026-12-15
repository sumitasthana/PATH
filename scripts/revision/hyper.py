"""Loading and reading the hypernetwork streams.

Stage 1A has two scripts and both of them need the same three things: the
Tiny ImageNet groups, a model rebuilt from a checkpoint, and the two reading
routes. They live here so the two scripts cannot drift apart.

Every function is notebook 61's, with the settings it hardcoded turned into
arguments. The arithmetic is untouched.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

from common import REPO  # noqa: F401  (REPO puts the checkout on sys.path)

# The task each ordering unlearns at the end. This is part of what names a
# run, so a configuration rebuilt without it will be refused by the
# checkpoint it is trying to load.
FORGET = {"order_A": "0", "order_B": "4", "order_C": "8"}

# The nine groups every ordering learns. Group 9 is held out and is what the
# probe is scored on, so it must never appear here.
STREAM_TASKS = [str(index) for index in range(9)]


def load_plan(store, source_study, cache):
    """The settings the published streams were trained with.

    Read back from the training summary rather than retyped, so a model
    rebuilt here has the shape its checkpoint expects. A typo in a retyped
    learning rate would load fine and quietly measure a different model.
    """
    key = f"uncle/indicators/{source_study}/job2_summary.json"
    text = Path(store.download(key, cache)).read_text(encoding="utf-8")
    plan = json.loads(text)
    print(f"Streams used learning rate {plan['learning_rate']}, "
          f"{plan['epochs']} epochs, batch {plan['batch_size']}, "
          f"{plan['classes_per_task']} classes per group")
    return plan


def load_tasks(data_root):
    """The ten Tiny ImageNet groups, downloaded if they are not here yet.

    The nine the streams learn plus the held-out group the probe uses. The
    partition seed and the class split are the study's own, so the groups are
    the same groups every published number was measured on.
    """
    from uncle.config import PROBE_TASK
    from uncle.streams import build_tasks
    from uncle.tasks import PARTITIONS

    needed = tuple(STREAM_TASKS + [PROBE_TASK])
    tasks = build_tasks(root=data_root, partition_path=PARTITIONS[20],
                        partition_seed=42, include=needed, download=True)
    print(f"Loaded Tiny ImageNet pictures for {len(needed)} groups")
    return tasks


def image_sources(tasks):
    """The two sets every indicator is read on.

    `in_stream` is held-out pictures from the groups the model learned, and
    `probe` is the held-out group no model ever trained on. They are kept
    apart because a measure that moved on only one of them would mean
    something different from one that moved on both: a collapse on `probe`
    while `in_stream` holds says the measure is reporting unfamiliar input,
    not the health of the network.
    """
    from torch.utils.data import ConcatDataset
    from uncle.config import PROBE_TASK

    return {
        "in_stream": ConcatDataset([tasks[name]["test"] for name in STREAM_TASKS]),
        "probe": tasks[PROBE_TASK]["test"],
    }


def adapt_source(tasks):
    """Where the matched BatchNorm statistics are measured from.

    The training split of the nine learned groups, so these pictures do not
    overlap the held-out ones the indicators are read on. Measuring the
    statistics on the same pictures the rank is read from would let the model
    normalise itself against the exact batch being measured.
    """
    from torch.utils.data import ConcatDataset

    return ConcatDataset([tasks[name]["train"] for name in STREAM_TASKS])


def healthy_key(source_study, order, seed, boundary):
    """A published stream's checkpoint at one task boundary."""
    return (f"uncle/checkpoints/{source_study}/{order}/"
            f"seed_{seed}/boundary_{boundary}.pt")


def soaked_key(study_id, run_label, order, seed, point, *,
               source_study, start_boundary):
    """A soaked model after `point` steps.

    Step 0 is not a soaked file. It is that seed's own checkpoint at the
    boundary the soak started from, written by the published run long before
    the soak existed, so it is fetched from the source study instead.
    """
    if point == 0:
        return healthy_key(source_study, order, seed, start_boundary)
    return (f"uncle/checkpoints/{study_id}/{run_label}/{order}/"
            f"seed_{seed}/soaked_{point}.pt")


def build(order, seed, key, *, store, cache, tasks, plan, device,
          keep_download=False):
    """One model, rebuilt from its checkpoint.

    The configuration is rebuilt from the study's own defaults, including the
    unlearn request, because the request list is part of what names the run
    and the checkpoint refuses a configuration that differs anywhere. Only the
    weights come from the file.

    `key` of None means the untrained model, which needs no file: the seed
    alone decides it. The study's boundary 0 is that model, which is why no
    boundary 0 checkpoint was ever saved.

    The downloaded file is deleted afterwards unless asked for. They are about
    539 MB each and nine of them will not fit beside the images on a small
    disk.
    """
    import random

    import numpy as np
    import torch
    from uncle import checkpoint
    from uncle.config import Config, study_defaults
    from uncle.hypernet import HyperNetwork, build_target
    from uncle.trainer import UnCLe

    settings = study_defaults(order)
    settings["requests"] = settings["requests"] + (("forget", FORGET[order]),)
    config = Config(**settings, seed=seed,
                    learning_rate=plan["learning_rate"], epochs=plan["epochs"],
                    batch_size=plan["batch_size"],
                    initialization=plan["initialization"], device=device)
    # Every random draw the build makes is pinned to the run's own seed, so an
    # untrained model rebuilt here is the untrained model the stream started
    # from, not a different one.
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    target = build_target(config)
    hypernet = HyperNetwork(target, config)
    trainer = UnCLe(hypernet, config, target, tasks, progress=False)
    if key is not None:
        path = store.download(key, cache)
        payload = torch.load(path, map_location=device, weights_only=False)
        checkpoint.restore(payload, hypernet=hypernet, uncle=trainer)
        del payload
        if not keep_download:
            Path(path).unlink(missing_ok=True)
    return target, hypernet, trainer, config


def release(*objects):
    """Hand a model's memory back before loading the next one."""
    import torch

    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measured_buffers(target, trainer, weights, adapt_images, batch_size=64):
    """BatchNorm statistics that match these generated weights.

    The study reads every model through `trainer.buffer_template`, which holds
    what a freshly built ResNet50 has: a running mean of 0 and a variance of 1
    at every BatchNorm layer, values that never change however far the weights
    travel. This function makes the other reading. It runs the generated
    weights over the adaptation pictures with the BatchNorm layers in training
    mode, so each layer measures the mean and variance its own weights
    actually produce on data from the learned groups.

    Setting `momentum` to None makes each layer keep a plain running average
    over every batch it sees, instead of an exponentially decaying one. The
    result then does not depend on the order the batches arrive in, which an
    exponential average would. The momentum values are put back afterwards.
    """
    import torch
    from torch import nn
    from torch.func import functional_call

    with torch.no_grad():
        buffers = {name: value.detach().clone()
                   for name, value in trainer.buffer_template.items()}
        # Start every counter at zero so the running average covers these
        # batches and nothing else.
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
            for start in range(0, len(adapt_images), batch_size):
                batch = adapt_images[start:start + batch_size].to(trainer.device)
                # strict=True means every parameter and buffer must be
                # supplied, so a name that stops matching fails here rather
                # than silently falling back to the module's own value.
                functional_call(target, (weights, buffers), (batch,), strict=True)
        finally:
            target.train(was_training)
            for name, module in target.named_modules():
                if name in saved:
                    module.momentum = saved[name]

        # Every BatchNorm layer should have seen every batch. If this fails,
        # the statistics are not an average over the data they claim to
        # describe.
        counted = {int(value.item()) for name, value in buffers.items()
                   if name.endswith("num_batches_tracked")}
        expected = (len(adapt_images) + batch_size - 1) // batch_size
        assert counted == {expected}, (counted, expected)
        return buffers


def read_features(hypernet, target, trainer, images, weights, buffers,
                  batch_size=64):
    """The classifier's inputs, for one set of weights and one set of buffers.

    Evaluation mode is forced. A BatchNorm layer left in training mode
    rescales using whatever batch is in front of it, which revives a nearly
    dead signal and hides what is being measured. The previous modes are put
    back afterwards.
    """
    import torch
    from uncle.probe import _features_and_logits

    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    collected = []
    try:
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = images[start:start + batch_size].to(trainer.device)
                # task is unused once weights and buffers are both supplied.
                captured, _ = _features_and_logits(
                    hypernet, target, trainer, None, batch,
                    weights=weights, buffers=buffers)
                collected.append(captured.float().cpu())
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])
    return torch.cat(collected)


def read_dormant(hypernet, target, trainer, images, weights, buffers,
                 batch_size=64):
    """The share of units that have gone quiet, at three cut-offs.

    A unit is called dormant when its mean absolute activation is small beside
    the mean over all units at the same place in the network. Sokar et al.
    2023 define it that way and report three cut-offs, which is what the
    library's THRESHOLDS holds.

    The counting is the library's own, so these numbers go through exactly the
    same arithmetic as the published ones. The one difference is that the
    buffers are supplied by the caller instead of always being the fixed
    template, which is the whole point of the matched route.
    """
    import torch
    from uncle.plasticity_indicators import activation_sites, dormant_fraction
    from uncle.probe import _features_and_logits

    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    try:
        with torch.no_grad():
            def run(reset):
                for start in range(0, len(images), batch_size):
                    # The sums are keyed by the position of each ReLU call, so
                    # the counter goes back to zero at the start of every
                    # batch.
                    reset()
                    _features_and_logits(
                        hypernet, target, trainer, None,
                        images[start:start + batch_size].to(trainer.device),
                        weights=weights, buffers=buffers)
            return dormant_fraction(activation_sites(target, run))
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])
