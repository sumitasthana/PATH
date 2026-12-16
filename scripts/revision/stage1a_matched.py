"""Stage 1A: the matched BatchNorm readings, with no sample-size ceiling and
with error bars.

Three gaps in the paper are closed by this one script, because all three are
the same forward pass read three ways.

  1. Matched statistics on all nine soaked streams. The published run has
     ordering A only, three streams of nine.
  2. No ceiling on srank. srank counts singular values, and a matrix of 256
     pictures has at most 256 of them, so the published matched srank sits at
     248 of a possible 256 and is measuring the picture count rather than the
     model. Reading at 2,048 pictures removes that.
  3. A noise floor under the matched readings. The matched route measures its
     statistics on a drawn set of pictures, so the reading inherits whatever
     spread that draw carries. Repeating the whole reading on several
     independent draws says how much of a small move, such as the published
     +0.9 percent on ordering A seed 1, is just the draw.

Nothing is trained. Every model comes from a checkpoint already in R2.

The 256-picture reading is kept beside the 2,048-picture one, from the same
forward pass, because `fixed_image_sets` draws by permuting with a fixed seed
and taking the first `count`. The first 256 of a 2,048 draw are therefore
exactly the published 256, which is what lets section "the gate" below check
this run against the published tables before any new number is believed.

  python scripts/revision/stage1a_matched.py --streams both
  python scripts/revision/stage1a_matched.py --smoke        # a few minutes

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

# --- what this reads -------------------------------------------------------

BUCKET = "uncle-experiments"

# The published streams, and the soak that damaged nine of them.
SOURCE_STUDY = "plasticity_revised_v1"
STUDY_ID = "plasticity_loss_hypernet_v1"
START_BOUNDARY = 9
RUN_LABEL = f"noise_soak_2k_from_b{START_BOUNDARY}"

ORDERS = ["order_A", "order_B", "order_C"]

# Three seeds were soaked per ordering; five were trained per ordering. That
# is why the soaked set is nine streams and the healthy set is fifteen.
SOAK_SEEDS = [0, 1, 2]
HEALTHY_SEEDS = [0, 1, 2, 3, 4]
SOAK_POINTS = [0, 1000, 2000]

# Boundary 0 is the model before any training, 9 is the end of the learning
# stream, and 10 is after the unlearn request. The paper reads all three.
HEALTHY_BOUNDARIES = [0, 9, 10]

# The published picture count, kept so this run can check itself, and the new
# one, which is the point of the exercise. 2,048 is eight times the ceiling
# that was pinning srank, and it is the same count the matched statistics are
# already measured over.
PUBLISHED_IMAGES = 256
BATCH_SIZE = 64

# Where the indicator readings the soak published live, for the gate.
PUBLISHED_INDICATORS = f"uncle/noise_soak/{STUDY_ID}/{RUN_LABEL}_indicators.jsonl"

# A fixed-route reading here and a published fixed-route reading come from the
# same file with nothing trained in between, so they should agree closely. Two
# percent is the tolerance notebook 61 used and it is kept.
GATE_TOLERANCE = 0.02


def key_for(kind, order, seed, point):
    """Where this model's weights are, or None if it needs no file.

    Boundary 0 of a healthy stream is the model before any training. No
    checkpoint was ever saved for it, because the seed alone decides it and
    the study rebuilds it rather than storing fifteen copies of a freshly
    initialised generator. Asking R2 for that file finds nothing, which is
    correct and is not a missing file.

    Soak step 0 is a different thing with a similar name: it is the model the
    stream ended on, which is a real checkpoint at the starting boundary.
    """
    if kind == "soaked":
        return hyper.soaked_key(STUDY_ID, RUN_LABEL, order, seed, point,
                                source_study=SOURCE_STUDY,
                                start_boundary=START_BOUNDARY)
    if point == 0:
        return None
    return hyper.healthy_key(SOURCE_STUDY, order, seed, point)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--streams", choices=["soaked", "healthy", "both"],
                        default="both",
                        help="soaked: the nine damaged streams. healthy: the "
                             "fifteen published streams at boundaries 0, 9 "
                             "and 10. Default both.")
    parser.add_argument("--images", type=int, default=2048,
                        help="Pictures per reading set. The published count "
                             "of 256 is always read as well, from the same "
                             "forward pass. Default 2048.")
    parser.add_argument("--adapt-images", type=int, default=2048,
                        help="Pictures the matched statistics are measured "
                             "over. Default 2048, the published value.")
    parser.add_argument("--draws", type=int, default=5,
                        help="Independent draws of the matched calibration "
                             "set, which is what the error bars are built "
                             "from. Draw 0 is the published draw. Default 5.")
    parser.add_argument("--orders", nargs="+", default=ORDERS)
    parser.add_argument("--smoke", action="store_true",
                        help="One model, one draw, small picture counts. For "
                             "checking the script runs, not for results.")
    parser.add_argument("--no-upload", action="store_true",
                        help="Keep results on this machine only.")
    return parser.parse_args()


def main():
    args = parse_args()
    device, gpu, head = common.setup()

    import torch
    from uncle.plasticity_indicators import (REFERENCE_SEED, fixed_image_sets,
                                             flatten, reference_code)

    if args.smoke:
        args.images, args.adapt_images, args.draws = 128, 128, 2
        args.orders = ["order_A"]
        print("SMOKE RUN: tiny picture counts. These numbers are not results.")

    scratch = common.data_home()
    cache = scratch / "revision-stage1a"
    cache.mkdir(parents=True, exist_ok=True)
    data_root = scratch / "data/tiny-imagenet-200"

    store = common.connect(BUCKET)
    plan = hyper.load_plan(store, SOURCE_STUDY, cache)
    tasks = hyper.load_tasks(data_root)

    # --- the pictures ------------------------------------------------------
    # One draw of the reading sets, shared by every model, so two models
    # differ only by the model. The matched calibration sets are drawn once
    # per draw index and also shared, for the same reason.
    eval_sets = fixed_image_sets(hyper.image_sources(tasks), count=args.images)
    for name, images in eval_sets.items():
        print(f"reading set {name:<10} {tuple(images.shape)}")
        if images.shape[0] < args.images:
            # fixed_image_sets draws without replacement, so a set smaller
            # than the request comes back whole and silently short. The
            # held-out group is one group of twenty classes with fifty test
            # pictures each, so it tops out at 1,000. That is still four times
            # the published 256, but it is a lower ceiling for srank than the
            # in-stream set has, and the tables have to say so rather than
            # pretend both sets were read at the same count.
            print(f"            only {images.shape[0]} pictures exist in this "
                  f"set, so it is read at {images.shape[0]}, not {args.images}")

    adapt = hyper.adapt_source(tasks)
    adapt_sets = []
    for draw in range(args.draws):
        # Draw 0 uses the library's own seed, so its matched reading is the
        # published protocol exactly. Later draws move the seed, which is what
        # makes them independent and therefore what the floor is built from.
        seed = REFERENCE_SEED + 1000 * draw
        adapt_sets.append(
            fixed_image_sets({"adapt": adapt}, count=args.adapt_images,
                             seed=seed)["adapt"])
    print(f"matched calibration: {args.draws} draws of "
          f"{tuple(adapt_sets[0].shape)}, draw 0 is the published one")

    # The two picture counts every model is read at. Sorted so the published
    # count is always the prefix of the larger one.
    sizes = sorted({min(PUBLISHED_IMAGES, args.images), args.images})

    # --- what to read ------------------------------------------------------
    jobs = []
    if args.streams in ("soaked", "both"):
        for order in args.orders:
            for seed in SOAK_SEEDS:
                for point in SOAK_POINTS:
                    jobs.append(("soaked", order, seed, point))
    if args.streams in ("healthy", "both"):
        for order in args.orders:
            for seed in HEALTHY_SEEDS:
                for boundary in HEALTHY_BOUNDARIES:
                    jobs.append(("healthy", order, seed, boundary))
    if args.smoke:
        jobs = jobs[:1]

    # Fail now rather than an hour in, if a model this run needs is missing.
    missing = [key_for(*job) for job in jobs
               if key_for(*job) is not None
               and store.info(key_for(*job)) is None]
    if missing:
        raise RuntimeError("Missing checkpoints in R2:\n" + "\n".join(missing))
    rebuilt = sum(1 for job in jobs if key_for(*job) is None)
    print(f"{len(jobs)} models to read. {len(jobs) - rebuilt} come from "
          f"checkpoints, all present in R2; {rebuilt} are untrained models "
          f"rebuilt from their seed.")

    results = common.Results(
        None if args.no_upload else store,
        f"uncle/indicator_protocol/{STUDY_ID}/revision_matched_n{args.images}.jsonl",
        cache / f"revision_matched_n{args.images}.jsonl",
        lambda row: (row["kind"], row["order"], row["seed"], row["point"],
                     row["buffers"], row["draw"], row["images"],
                     row["n_images"]))

    # --- read --------------------------------------------------------------
    for position, (kind, order, seed, point) in enumerate(jobs, start=1):
        if results.has(kind, order, seed, point, "fixed", 0,
                       list(eval_sets)[0], sizes[-1]):
            print(f"[{position}/{len(jobs)}] {kind} {order} seed {seed} "
                  f"point {point}: already read")
            continue
        print(f"[{position}/{len(jobs)}] {kind} {order} seed {seed} point {point}")

        target, hypernet, trainer, _ = hyper.build(
            order, seed, key_for(kind, order, seed, point),
            store=store, cache=cache, tasks=tasks, plan=plan, device=device)
        rows = []
        try:
            code = reference_code(hypernet)
            weights = hypernet.weights_from_code(code)
            # The size of the generated weights. A soak that damages by
            # growing the weights should show here, and it is one number per
            # model, so there is no reason not to record it.
            norm = float(flatten(hypernet, code)["target"].norm())

            routes = [("fixed", 0, trainer.buffer_template)]
            for draw in range(args.draws):
                routes.append(("matched", draw,
                               hyper.measured_buffers(target, trainer, weights,
                                                      adapt_sets[draw],
                                                      BATCH_SIZE)))

            for route, draw, buffers in routes:
                for set_name, images in eval_sets.items():
                    matrix = hyper.read_features(hypernet, target, trainer,
                                                 images, weights, buffers,
                                                 BATCH_SIZE)
                    for count in sizes:
                        part = matrix[:count]
                        raw_e, raw_s = common.rank_pair(part, centre=False)
                        mid_e, mid_s = common.rank_pair(part, centre=True)
                        quiet = hyper.read_dormant(hypernet, target, trainer,
                                                   images[:count], weights,
                                                   buffers, BATCH_SIZE)
                        rows.append(dict(
                            study=STUDY_ID, run_label=RUN_LABEL, kind=kind,
                            order=order, seed=seed, point=point,
                            code="reference", buffers=route, draw=draw,
                            images=set_name,
                            effective_rank=raw_e, srank=raw_s,
                            effective_rank_centred=mid_e, srank_centred=mid_s,
                            mean_share=common.mean_share(part),
                            nonfinite=float((~torch.isfinite(part))
                                            .double().mean().item()),
                            **quiet, weight_norm=norm,
                            n_images=int(part.shape[0]),
                            feature_width=int(part.shape[1]),
                            n_adapt_images=int(len(adapt_sets[draw])),
                            code_revision=head, device=gpu))
        finally:
            hyper.release(trainer, hypernet, target)
        results.add(rows)
        shown = [r for r in rows if r["n_images"] == sizes[-1]
                 and r["images"] == "in_stream"]
        for row in shown:
            print(f"    {row['buffers']:<8} draw {row['draw']}  "
                  f"effective rank {row['effective_rank']:8.4f}  "
                  f"srank {row['srank']:>5}  "
                  f"dormant 0.01 {row.get('dormant_0.01', float('nan')):.4f}")
    results.flush()

    gate(store, results.rows, cache, sizes)
    report(results.rows, sizes, args)


def gate(store, rows, cache, sizes):
    """Does this run reproduce the published fixed-route numbers?

    The fixed-route readings here come from the same checkpoints the published
    run read, with nothing trained in between, so they have to reproduce it.
    If they do not, the model being read is not the model that produced the
    published result, and nothing else in this run means anything.

    Only the published picture count is compared, because that is the only
    count the published numbers exist at.
    """
    import json

    common.rule("THE GATE. Fixed route at 256 pictures against the published run")
    if store is None or store.info(PUBLISHED_INDICATORS) is None:
        print("No published indicator file in R2 at")
        print(f"  {PUBLISHED_INDICATORS}")
        print("so this run cannot check itself. Treat every number below as "
              "unverified.")
        return
    text = Path(store.download(PUBLISHED_INDICATORS, cache)).read_text(encoding="utf-8")
    published = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for set_name in ("in_stream", "probe"):
            value = row.get(f"effective_rank_{set_name}")
            if value is not None:
                # The soak wrote the seed as "seed_label". Reading "seed" here
                # gave None for every line, so all 27 readings collapsed onto
                # 18 colliding keys and no row ever matched one.
                seed = row.get("seed_label", row.get("seed"))
                published[(row.get("order"), seed,
                           row.get("soaked_steps"), set_name)] = value
    print(f"{len(published)} published readings found.")

    print(f"{'order':>9}{'seed':>6}{'steps':>8}{'set':>12}"
          f"{'published':>12}{'here':>12}{'gap':>10}  ok")
    common.rule()
    checked = failed = 0
    for row in rows:
        if row["buffers"] != "fixed" or row["n_images"] != min(sizes):
            continue
        # Soaked rows only. "point" counts soak steps on a soaked stream and
        # boundaries on a healthy one, so a healthy boundary 0, which is the
        # untrained generator, would otherwise be compared against soak step 0,
        # which is the model after all nine tasks. Both are called 0 and they
        # are not the same model.
        if row["kind"] != "soaked":
            continue
        found = published.get((row["order"], row["seed"], row["point"],
                               row["images"]))
        if found is None:
            continue
        here = row["effective_rank"]
        gap = abs(here - found) / abs(found) if found else float("inf")
        ok = gap <= GATE_TOLERANCE
        checked += 1
        failed += 0 if ok else 1
        print(f"{row['order']:>9}{row['seed']:>6}{row['point']:>8}"
              f"{row['images']:>12}{found:>12.4f}{here:>12.4f}"
              f"{gap * 100:>9.2f}%  {'yes' if ok else 'NO'}")
    if checked == 0:
        print("Nothing overlapped the published file, so nothing was checked.")
    elif failed:
        print(f"\n{failed} of {checked} readings missed by more than "
              f"{GATE_TOLERANCE * 100:.0f} percent. Stop here and find out why.")
    else:
        print(f"\nAll {checked} readings reproduce the published run. "
              "The numbers below stand on the same models.")


def report(rows, sizes, args):
    """The two questions Stage 1A exists to answer, printed as tables."""
    common.rule("DOES srank STILL SIT ON ITS CEILING?")
    print("srank cannot exceed the number of pictures. A reading near that "
          "number is")
    print("measuring the picture count, not the model.\n")
    print(f"{'route':>9}{'set':>12}{'pictures':>10}{'highest srank':>16}"
          f"{'share of ceiling':>18}")
    common.rule()
    # Grouped by the count actually read, not the count asked for, because a
    # set with fewer pictures than the request comes back short.
    for route in ("fixed", "matched"):
        seen = sorted({(row["images"], row["n_images"]) for row in rows
                       if row["buffers"] == route})
        for set_name, count in seen:
            values = [row["srank"] for row in rows
                      if row["buffers"] == route and row["n_images"] == count
                      and row["images"] == set_name
                      and row["srank"] == row["srank"]]
            if not values:
                continue
            top = max(values)
            print(f"{route:>9}{set_name:>12}{count:>10}{top:>16}"
                  f"{top / count * 100:>17.1f}%")
    print("\nAnything above about 95 percent is still pinned.")

    common.rule("HOW BIG IS THE MATCHED ROUTE'S OWN NOISE?")
    print(f"Each model read on {args.draws} independent draws of the "
          f"calibration pictures.")
    print("The spread below is what a change in a single reading has to clear "
          "before it")
    print("means anything about the model.\n")
    print(f"{'measure':>22}{'mean':>12}{'sd':>12}"
          f"{'se':>12}{'se as % of mean':>18}")
    common.rule()
    # The largest count each set was actually read at. A set that ran short
    # of pictures still has its own fullest reading, and that is the one the
    # floor belongs to.
    top_count = {}
    for row in rows:
        name = row["images"]
        top_count[name] = max(top_count.get(name, 0), row["n_images"])

    fields = ["effective_rank", "srank", "dormant_0.01", "dormant_0.1"]
    for field in fields:
        # One spread per model, then the typical one, because the question is
        # how noisy one model's reading is, not how different the models are.
        per_model = []
        keys = {(r["kind"], r["order"], r["seed"], r["point"], r["images"])
                for r in rows if r["buffers"] == "matched"}
        for key in keys:
            values = [r.get(field) for r in rows
                      if r["buffers"] == "matched"
                      and r["n_images"] == top_count[r["images"]]
                      and (r["kind"], r["order"], r["seed"], r["point"],
                           r["images"]) == key]
            values = [v for v in values if isinstance(v, (int, float))]
            if len(values) > 1:
                per_model.append(common.spread(values))
        if not per_model:
            continue
        mean = sum(s["mean"] for s in per_model) / len(per_model)
        sd = sum(s["sd"] for s in per_model) / len(per_model)
        se = sum(s["se"] for s in per_model) / len(per_model)
        share = se / abs(mean) * 100 if mean else float("nan")
        print(f"{field:>22}{mean:>12.4f}{sd:>12.4f}{se:>12.4f}{share:>17.2f}%")
    print("\nA published move smaller than the last column is inside the "
          "measurement's own noise.")


if __name__ == "__main__":
    main()
