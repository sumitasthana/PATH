"""Stage 1A: the largest Hessian eigenvalue, beside the mean one.

The paper's curvature appendix reports the mean Hessian eigenvalue, estimated
by stepping the generator in random directions and watching the loss rise.
Every sharpness and plasticity paper it sits next to tracks the largest
eigenvalue instead, because that is the one that bounds how large a step the
model can take before the loss stops falling. A reviewer who knows that
literature will ask for it, and the answer costs no new training.

This script reports both, on the same models, the same pictures and the same
two arms, so the new number can be read against the published one rather than
beside it.

  mean       the published method, unchanged: step a small distance in a
             random direction, measure how much the loss rises, repeat. The
             average over many directions estimates the average eigenvalue.
  largest    power iteration. Start from a random direction, repeatedly
             multiply it by the Hessian and renormalise. The direction settles
             on the one the surface curves most sharply along, and the length
             of the multiplied vector settles on that curvature.

The multiplication by the Hessian is done without ever building the Hessian,
which for a 135-million-parameter generator would be impossible. It uses the
standard trick: differentiate the loss once to get the gradient, take the dot
product of that gradient with the direction, then differentiate again. The
result is the Hessian times the direction.

Two arms, as in the published appendix:

  reference  a code belonging to no group, with the clean BatchNorm template.
             This is where the indicators are read, so it is the arm that is
             comparable with them.
  learned    a code the model actually trained, with that group's own
             BatchNorm statistics. This is a place the stream really settled.

The published finding was that the sharpening is a property of the reference
point and not of the model. If that holds, the largest eigenvalue should
behave the same way, and this script says whether it does.

  python scripts/revision/stage1a_hessian.py
  python scripts/revision/stage1a_hessian.py --smoke

Needs R2_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in the
environment or in the checkout's .env file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common
import hyper

BUCKET = "uncle-experiments"
SOURCE_STUDY = "plasticity_revised_v1"
ORDER = "order_A"
SEEDS = [0, 1, 2, 3, 4]

# The published appendix's points. Boundary 0 needs no file: the untrained
# generator is rebuilt from the seed. The learned arm cannot reach back past
# boundary 4, because group 0 has no code until it has been learned.
REFERENCE_POINTS = [0, 4, 9]
LEARNED_POINTS = [4, 9]

PROBE_GROUP = "9"       # held out, never learned, so no code is its own
LEARNED_GROUP = "0"     # first in ordering A, so learned by boundary 4

IMAGES_PER_SET = 256
BATCH_SIZE = 64

# The published mean estimate's settings, kept exactly, so the mean column
# here and the mean column in the appendix are the same measurement.
RADII = [0.001, 0.003, 0.01]
MEAN_REPEATS = 40
CURVATURE_SEED = 20261104

# Power iteration settings. Twenty steps is well past where the ratio between
# one step and the next stops moving for a matrix with a clearly largest
# eigenvalue; the printed convergence column says whether that happened here.
# Three independent starts, because power iteration finds nothing if the start
# happens to be orthogonal to the top direction, and three starts that agree
# rule that out.
POWER_STEPS = 20
POWER_STARTS = 3
POWER_SEED = 20261215


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--power-steps", type=int, default=POWER_STEPS)
    parser.add_argument("--power-starts", type=int, default=POWER_STARTS)
    parser.add_argument("--mean-repeats", type=int, default=MEAN_REPEATS,
                        help="Random directions per radius for the published "
                             "mean estimate. 0 skips the mean entirely.")
    parser.add_argument("--hvp-images", type=int, default=BATCH_SIZE,
                        help="Pictures in the batch each Hessian "
                             "multiplication runs over. The whole batch goes "
                             "through one graph, so this is the number that "
                             "decides whether the run fits in memory. "
                             "Default 64.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    return parser.parse_args()


def labelled_set(tasks, group, count):
    """The fixed pictures of one group, with their labels kept.

    `fixed_image_sets` returns images only, because the indicators never need
    a label. A loss needs labels too. This repeats that function's draw
    exactly: same seed, same permutation, same count, so the pictures the
    curvature is measured on are the pictures the indicators are read on.
    """
    import torch
    from uncle.plasticity_indicators import REFERENCE_SEED

    pool = tasks[group]["test"]
    stream = torch.Generator().manual_seed(REFERENCE_SEED)
    picked = torch.randperm(len(pool), generator=stream)[:count]
    images = torch.stack([pool[int(index)][0] for index in picked])
    labels = torch.tensor([pool[int(index)][1] for index in picked])
    return images, labels


def arm_code(arm, hypernet):
    """Where this arm stands: a code belonging to nothing, or a learned one."""
    from uncle.plasticity_indicators import reference_code

    if arm == "reference":
        return reference_code(hypernet)
    if LEARNED_GROUP not in hypernet.task_codes:
        raise RuntimeError(
            f"This model has no code for group {LEARNED_GROUP}, so it never "
            "learned it. The learned arm has nothing to stand on here.")
    return hypernet.task_codes[LEARNED_GROUP].detach()


def arm_buffers(arm, trainer):
    """The BatchNorm statistics that belong with this arm's code.

    The reference arm stands at a code belonging to no group, so no measured
    set is its own and the clean template every group starts from is the only
    defensible choice. It is also what the indicators use, which is what keeps
    this arm comparable with them. The learned arm stands at a code the model
    trained, so it gets that group's own set.
    """
    if arm == "reference":
        return trainer.buffer_template
    if LEARNED_GROUP not in trainer.task_buffers:
        raise RuntimeError(
            f"This model has no BatchNorm statistics for group {LEARNED_GROUP}.")
    return trainer.task_buffers[LEARNED_GROUP]


def loss_value(hypernet, target, trainer, code, images, labels, buffers,
               *, differentiable):
    """Mean cross-entropy on one batch, for the generator as it stands now.

    With `differentiable` set, the graph is kept so the result can be
    differentiated twice, which is what the Hessian multiplication needs. The
    published mean estimate does not need it and is much cheaper without it.

    Evaluation mode is forced, for the same reason the indicators force it: a
    BatchNorm layer left in training mode rescales using whatever batch is in
    front of it, which would hide what is being measured.
    """
    import torch
    from torch.nn import functional
    from uncle.probe import _features_and_logits

    weights = hypernet.weights_from_code(code)
    modes = hypernet.training, target.training
    hypernet.eval()
    target.eval()
    try:
        _, logits = _features_and_logits(
            hypernet, target, trainer, None, images.to(trainer.device),
            weights=weights, buffers=buffers)
        loss = functional.cross_entropy(logits, labels.to(trainer.device))
        return loss if differentiable else float(loss.detach())
    finally:
        hypernet.train(modes[0])
        target.train(modes[1])


def hessian_times(hypernet, target, trainer, code, images, labels, buffers,
                  vector):
    """The Hessian multiplied by one direction, without building the Hessian.

    Differentiate the loss once to get the gradient, take the dot product of
    that gradient with the direction, then differentiate that dot product
    again. The second derivative of a dot product with a fixed direction is
    the Hessian times that direction. This is the standard trick and it costs
    about two ordinary backward passes, not 135 million of them.
    """
    import torch

    params = hypernet.generator_parameters()
    loss = loss_value(hypernet, target, trainer, code, images, labels, buffers,
                      differentiable=True)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    dot = sum((g * v).sum() for g, v in zip(grads, vector))
    product = torch.autograd.grad(dot, params, retain_graph=False)
    return [p.detach() for p in product], float(loss.detach())


def largest_eigenvalue(hypernet, target, trainer, code, images, labels,
                       buffers, *, steps, seed):
    """Power iteration for the sharpest direction and its curvature.

    Start from a random direction. Multiply by the Hessian, measure how long
    the result is, and make it the new direction. Each multiplication shrinks
    whatever part of the direction belongs to the flatter directions, so the
    direction settles on the sharpest one and the length settles on its
    curvature.

    Returns the eigenvalue, how much it moved on the last step, and the loss
    at the point, because the published finding was that curvature and loss
    scale rise together and dividing one by the other leaves nothing.
    """
    import torch

    params = hypernet.generator_parameters()
    generator = torch.Generator(device=params[0].device).manual_seed(seed)
    vector = [torch.randn(p.shape, generator=generator, device=p.device,
                          dtype=p.dtype) for p in params]
    length = float(torch.sqrt(sum((v.double() ** 2).sum() for v in vector)))
    vector = [v / length for v in vector]

    value = float("nan")
    previous = float("nan")
    loss = float("nan")
    for _ in range(steps):
        product, loss = hessian_times(hypernet, target, trainer, code, images,
                                      labels, buffers, vector)
        # The eigenvalue estimate is the direction's own curvature, which is
        # the dot product of the direction with the Hessian times it. Taken
        # before renormalising, because the direction is already unit length.
        previous = value
        value = float(sum((v.double() * p.double()).sum()
                          for v, p in zip(vector, product)))
        size = float(torch.sqrt(sum((p.double() ** 2).sum() for p in product)))
        if size == 0:
            break
        vector = [p / size for p in product]
    moved = abs(value - previous) / abs(value) if value else float("nan")
    return value, moved, loss


def mean_eigenvalue(hypernet, target, trainer, code, images, labels, buffers,
                    *, radius, repeats, seed):
    """The published estimate: step in random directions and watch the rise.

    A small step in a random direction raises the loss by roughly half the
    curvature along that direction times the step squared. Averaged over
    enough random directions, that is the average eigenvalue.

    Three step sizes are used because this only measures curvature while the
    step is small enough that the surface still looks like a parabola. If the
    three sizes agree, the step was small enough.
    """
    import torch

    params = hypernet.generator_parameters()
    with torch.no_grad():
        size = float(torch.sqrt(sum((p.double() ** 2).sum() for p in params)))
    distance = radius * size
    here = loss_value(hypernet, target, trainer, code, images, labels, buffers,
                      differentiable=False)

    readings = []
    for repetition in range(repeats):
        generator = torch.Generator(device=params[0].device)
        generator.manual_seed(seed + repetition)
        with torch.no_grad():
            noise = [torch.randn(p.shape, generator=generator, device=p.device,
                                 dtype=p.dtype) for p in params]
            length = float(torch.sqrt(sum((n.double() ** 2).sum() for n in noise)))
            for item in noise:
                item.div_(length)
            # Step out, measure, step back. The model has to be left exactly
            # where it was found, because the next reading uses it.
            for param, item in zip(params, noise):
                param.add_(item * distance)
        there = loss_value(hypernet, target, trainer, code, images, labels,
                           buffers, differentiable=False)
        with torch.no_grad():
            for param, item in zip(params, noise):
                param.sub_(item * distance)
        readings.append(2.0 * (there - here) / (distance ** 2))
    return common.spread(readings) | {"loss": here, "distance": distance}


def main():
    args = parse_args()
    device, gpu, head = common.setup()

    import torch

    if args.smoke:
        args.seeds = [0]
        args.power_steps, args.power_starts = 3, 1
        args.mean_repeats = 2
        print("SMOKE RUN: three power steps. These numbers are not results.")

    scratch = common.data_home()
    cache = scratch / "revision-hessian"
    cache.mkdir(parents=True, exist_ok=True)
    data_root = scratch / "data/tiny-imagenet-200"

    store = common.connect(BUCKET)
    plan = hyper.load_plan(store, SOURCE_STUDY, cache)
    tasks = hyper.load_tasks(data_root)

    batches = {
        "reference": labelled_set(tasks, PROBE_GROUP, IMAGES_PER_SET),
        "learned": labelled_set(tasks, LEARNED_GROUP, IMAGES_PER_SET),
    }
    for arm, (images, labels) in batches.items():
        group = PROBE_GROUP if arm == "reference" else LEARNED_GROUP
        print(f"{arm:<10} group {group}: {tuple(images.shape)}, "
              f"{len(set(labels.tolist()))} classes present")

    points = {"reference": REFERENCE_POINTS, "learned": LEARNED_POINTS}
    every_point = sorted(set(REFERENCE_POINTS) | set(LEARNED_POINTS))

    missing = [hyper.healthy_key(SOURCE_STUDY, ORDER, seed, point)
               for seed in args.seeds for point in every_point if point > 0
               if store.info(hyper.healthy_key(SOURCE_STUDY, ORDER, seed,
                                               point)) is None]
    if missing:
        raise RuntimeError("Missing checkpoints in R2:\n" + "\n".join(missing))
    print(f"{len(args.seeds)} seeds at boundaries {every_point}, all present.")

    results = common.Results(
        None if args.no_upload else store,
        f"uncle/curvature/{SOURCE_STUDY}/{ORDER}/revision_top_eigenvalue.jsonl",
        cache / "revision_top_eigenvalue.jsonl",
        lambda row: (row["arm"], row["seed"], row["point"], row["measure"],
                     row.get("start"), row.get("radius")))

    for seed in args.seeds:
        for point in every_point:
            arms = [arm for arm in ("reference", "learned")
                    if point in points[arm]]
            if all(results.has(arm, seed, point, "largest", start, None)
                   for arm in arms for start in range(args.power_starts)):
                print(f"seed {seed} boundary {point}: already measured")
                continue
            print(f"\n=== seed {seed}, boundary {point} ===")
            key = (None if point == 0
                   else hyper.healthy_key(SOURCE_STUDY, ORDER, seed, point))
            target, hypernet, trainer, _ = hyper.build(
                ORDER, seed, key, store=store, cache=cache, tasks=tasks,
                plan=plan, device=device)
            rows = []
            try:
                for arm in arms:
                    code = arm_code(arm, hypernet)
                    buffers = arm_buffers(arm, trainer)
                    images, labels = batches[arm]
                    images = images[:args.hvp_images]
                    labels = labels[:args.hvp_images]

                    for start in range(args.power_starts):
                        value, moved, loss = largest_eigenvalue(
                            hypernet, target, trainer, code, images, labels,
                            buffers, steps=args.power_steps,
                            seed=POWER_SEED + 1000 * seed + 100 * point + start)
                        rows.append(dict(
                            study=SOURCE_STUDY, order=ORDER, seed=seed,
                            point=point, arm=arm, measure="largest",
                            start=start, radius=None, value=value,
                            last_move=moved, loss=loss,
                            steps=args.power_steps,
                            n_images=int(images.shape[0]),
                            code_revision=head, device=gpu))
                        print(f"  {arm:<10} largest  start {start}  "
                              f"{value:14.6g}  (moved {moved * 100:.2f}% on "
                              f"the last step, loss {loss:.4g})")

                    for radius in RADII:
                        if args.mean_repeats <= 0:
                            break
                        found = mean_eigenvalue(
                            hypernet, target, trainer, code, images, labels,
                            buffers, radius=radius, repeats=args.mean_repeats,
                            seed=CURVATURE_SEED + 100000 * seed + 1000 * point)
                        rows.append(dict(
                            study=SOURCE_STUDY, order=ORDER, seed=seed,
                            point=point, arm=arm, measure="mean",
                            start=None, radius=radius, value=found["mean"],
                            sd=found["sd"], se=found["se"], n=found["n"],
                            loss=found["loss"], distance=found["distance"],
                            n_images=int(images.shape[0]),
                            code_revision=head, device=gpu))
                        print(f"  {arm:<10} mean     radius {radius:<7} "
                              f"{found['mean']:14.6g}  "
                              f"(se {found['se']:.3g}, loss {found['loss']:.4g})")
            finally:
                hyper.release(trainer, hypernet, target)
            results.add(rows)
    results.flush()
    report(results.rows)


def report(rows):
    """Does the largest eigenvalue tell the same story as the mean?"""
    common.rule("LARGEST HESSIAN EIGENVALUE, BY ARM AND BOUNDARY")
    print("The published finding was that the sharpening belongs to the "
          "reference point and")
    print("not to the model: the learned arm did not move along the stream. "
          "If the largest")
    print("eigenvalue behaves the same way, that finding survives the "
          "reviewer's question.\n")
    print(f"{'arm':>10}{'boundary':>10}{'seeds':>7}{'largest':>16}"
          f"{'se':>14}{'mean':>16}{'loss':>12}")
    common.rule()
    for arm in ("reference", "learned"):
        for point in sorted({r["point"] for r in rows if r["arm"] == arm}):
            top = [r["value"] for r in rows if r["arm"] == arm
                   and r["point"] == point and r["measure"] == "largest"]
            avg = [r["value"] for r in rows if r["arm"] == arm
                   and r["point"] == point and r["measure"] == "mean"]
            loss = [r["loss"] for r in rows if r["arm"] == arm
                    and r["point"] == point and r["measure"] == "largest"]
            if not top:
                continue
            top_spread = common.spread(top)
            seeds = len({r["seed"] for r in rows if r["arm"] == arm
                         and r["point"] == point})
            mean_text = (f"{common.spread(avg)['mean']:16.6g}" if avg
                         else f"{'not run':>16}")
            print(f"{arm:>10}{point:>10}{seeds:>7}{top_spread['mean']:>16.6g}"
                  f"{top_spread['se']:>14.4g}{mean_text}"
                  f"{common.spread(loss)['mean']:>12.4g}")
    print("\nA rise in the largest eigenvalue that only happens on the "
          "reference arm is the")
    print("published conclusion restated. A rise on both arms is a new "
          "result and changes")
    print("what the curvature appendix can claim.")


if __name__ == "__main__":
    main()
