"""Checks for the revision scripts' arithmetic.

These scripts spend GPU hours before they print anything, so the parts that
are arithmetic rather than training are checked here, where a mistake costs a
second instead of a day.

Four things have to hold.

The rank measures have to read the matrix. A matrix built from three
directions has to report about three, whatever its scale, or every number in
the paper's rank tables is measuring something else.

The 256-picture reading has to be the first 256 of the 2,048-picture reading.
The whole saving in Stage 1A rests on that: it is what lets one forward pass
produce both the published number and the new one, and it is what makes the
gate a real check rather than a different measurement.

The noise floor has to fall as more draws are added, and it has to survive a
reading that came back as not-a-number, because a soaked generator really does
produce those.

The probe has to take one score per repetition, at the rate the validation
split chose. Averaging over the three rates instead would mix a deliberately
bad rate into the result.
"""

import contextlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/revision"))

import common  # noqa: E402
import stage1a_matched  # noqa: E402
import stage2_stream  # noqa: E402
from uncle.plasticity_indicators import fixed_image_sets  # noqa: E402


class CheckpointKeys(unittest.TestCase):
    """Which models come from a file, and which are rebuilt from a seed.

    This cost a whole run once. Boundary 0 of a healthy stream has no
    checkpoint, because the seed decides it and the study never stored
    fifteen copies of an untrained generator. Treating that as a missing file
    stopped the run before it read anything.
    """

    def test_untrained_boundary_needs_no_file(self):
        self.assertIsNone(stage1a_matched.key_for("healthy", "order_A", 0, 0))

    def test_trained_boundaries_come_from_files(self):
        for boundary in (9, 10):
            key = stage1a_matched.key_for("healthy", "order_A", 3, boundary)
            self.assertIsNotNone(key)
            self.assertIn(f"seed_3/boundary_{boundary}.pt", key)

    def test_soak_step_zero_is_a_real_checkpoint(self):
        # Soak step 0 has a similar name and is the opposite case: it is the
        # model the stream ended on, so it is the starting boundary's file.
        key = stage1a_matched.key_for("soaked", "order_B", 1, 0)
        self.assertIsNotNone(key)
        self.assertIn(f"boundary_{stage1a_matched.START_BOUNDARY}.pt", key)

    def test_later_soak_steps_have_their_own_files(self):
        key = stage1a_matched.key_for("soaked", "order_C", 2, 2000)
        self.assertIn("soaked_2000.pt", key)


class RankPair(unittest.TestCase):
    """Effective rank and srank, as the revision scripts compute them."""

    def test_reads_the_number_of_directions(self):
        # Twenty rows built from exactly three directions of equal size. Both
        # measures should say three: effective rank because the three
        # singular values are equal, srank because three of them hold all the
        # weight.
        torch.manual_seed(0)
        basis = torch.linalg.qr(torch.randn(8, 3))[0]
        weights = torch.randn(20, 3)
        matrix = weights @ basis.T
        effective, count = common.rank_pair(matrix, centre=False)
        self.assertAlmostEqual(effective, 3.0, delta=0.6)
        self.assertEqual(count, 3)

    def test_scale_does_not_change_it(self):
        # Both measures divide out the overall size, so a matrix ten times
        # larger has to read the same. The paper leans on this: a soak that
        # grows the weights must not look like a rank change on that account
        # alone.
        torch.manual_seed(1)
        matrix = torch.randn(32, 6) @ torch.randn(6, 10)
        small = common.rank_pair(matrix, centre=False)
        large = common.rank_pair(matrix * 10.0, centre=False)
        self.assertAlmostEqual(small[0], large[0], places=4)
        self.assertEqual(small[1], large[1])

    def test_infinities_are_reported_not_raised(self):
        # A soaked generator can overflow. That is a result, not an accident,
        # and it must not end a run hours in.
        matrix = torch.ones(10, 4)
        matrix[3, 2] = float("inf")
        effective, count = common.rank_pair(matrix, centre=False)
        self.assertTrue(math.isnan(effective))
        self.assertTrue(math.isnan(count))

    def test_srank_cannot_exceed_the_row_count(self):
        # This is the ceiling the revision exists to get off. Eight rows of
        # full-rank noise cannot report more than eight.
        torch.manual_seed(2)
        _, count = common.rank_pair(torch.randn(8, 500), centre=False)
        self.assertLessEqual(count, 8)


class PictureDraw(unittest.TestCase):
    """The prefix property the whole Stage 1A saving rests on."""

    def test_the_small_draw_is_the_start_of_the_large_one(self):
        pool = torch.utils.data.TensorDataset(
            torch.arange(4000, dtype=torch.float32).reshape(4000, 1, 1, 1),
            torch.zeros(4000, dtype=torch.long))
        small = fixed_image_sets({"set": pool}, count=256)["set"]
        large = fixed_image_sets({"set": pool}, count=2048)["set"]
        self.assertEqual(large.shape[0], 2048)
        self.assertTrue(torch.equal(small, large[:256]))

    def test_a_short_set_comes_back_short_not_padded(self):
        # The held-out group has 1,000 test pictures, so a request for 2,048
        # has to return 1,000 and the caller has to notice. The scripts print
        # the real count and record it on every row for this reason.
        pool = torch.utils.data.TensorDataset(
            torch.arange(1000, dtype=torch.float32).reshape(1000, 1, 1, 1),
            torch.zeros(1000, dtype=torch.long))
        drawn = fixed_image_sets({"set": pool}, count=2048)["set"]
        self.assertEqual(drawn.shape[0], 1000)


class Spread(unittest.TestCase):
    """The noise floor arithmetic."""

    def test_the_floor_falls_as_draws_are_added(self):
        values = [1.0, 1.2, 0.8, 1.1, 0.9]
        few = common.spread(values[:2])
        many = common.spread(values)
        self.assertLess(many["se"], few["se"])
        self.assertEqual(many["n"], 5)

    def test_one_reading_has_no_spread(self):
        found = common.spread([4.2])
        self.assertEqual(found["n"], 1)
        self.assertEqual(found["se"], 0.0)
        self.assertEqual(found["mean"], 4.2)

    def test_not_a_number_readings_are_dropped_and_counted(self):
        found = common.spread([1.0, float("nan"), 3.0])
        self.assertEqual(found["n"], 2)
        self.assertAlmostEqual(found["mean"], 2.0)

    def test_nothing_usable_is_not_a_number(self):
        found = common.spread([float("nan")])
        self.assertEqual(found["n"], 0)
        self.assertTrue(math.isnan(found["mean"]))


class ProbeScoring(unittest.TestCase):
    """One score per repetition, at the rate the validation split chose."""

    def runs(self):
        # Two repetitions, three rates each. In both, the middle rate wins on
        # validation, and its test score is the one that counts. The last rate
        # has the best test score and the worst validation score, which is
        # exactly the mistake picking on test would make.
        rows = []
        for repetition, offset in enumerate([0.0, 2.0]):
            rows += [
                dict(seed=0, point=0, repetition=repetition,
                     learning_rate=1e-4, val=40.0, test=41.0 + offset),
                dict(seed=0, point=0, repetition=repetition,
                     learning_rate=3e-4, val=55.0, test=50.0 + offset),
                dict(seed=0, point=0, repetition=repetition,
                     learning_rate=1e-3, val=30.0, test=99.0 + offset),
            ]
        return rows

    def test_the_validation_split_picks_the_rate(self):
        found = stage2_stream.best_test(self.runs(), 0)
        self.assertEqual(found["n"], 2)
        self.assertAlmostEqual(found["mean"], 51.0)

    def test_seeds_can_be_read_apart(self):
        rows = self.runs()
        for row in rows[3:]:
            row["seed"] = 1
        both = stage2_stream.best_test(rows, 0)
        one = stage2_stream.best_test(rows, 0, seed=1)
        self.assertEqual(both["n"], 2)
        self.assertEqual(one["n"], 1)
        self.assertAlmostEqual(one["mean"], 52.0)


class Secrets(unittest.TestCase):
    """Credentials have to be found whichever way the pod supplies them."""

    def setUp(self):
        self.names = ["R2_ENDPOINT", "RUNPOD_SECRET_R2_ENDPOINT"]
        self.saved = {name: os.environ.pop(name, None) for name in self.names}

    def tearDown(self):
        for name, value in self.saved.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value

    def test_plain_name_is_found(self):
        os.environ["R2_ENDPOINT"] = "plain"
        self.assertEqual(common.secret("R2_ENDPOINT"), "plain")

    def test_runpod_prefixed_name_is_found(self):
        # A Runpod account-level secret named R2_ENDPOINT reaches the
        # container as RUNPOD_SECRET_R2_ENDPOINT, and a run must not fail for
        # that reason alone.
        os.environ["RUNPOD_SECRET_R2_ENDPOINT"] = "prefixed"
        self.assertEqual(common.secret("R2_ENDPOINT"), "prefixed")

    def test_plain_name_wins(self):
        os.environ["R2_ENDPOINT"] = "plain"
        os.environ["RUNPOD_SECRET_R2_ENDPOINT"] = "prefixed"
        self.assertEqual(common.secret("R2_ENDPOINT"), "plain")


class BalancedSplit(unittest.TestCase):
    """The probe and soak splits must not share a picture."""

    def test_splits_are_disjoint_and_evenly_drawn(self):
        labels = [index % 4 for index in range(400)]
        first, second = stage2_stream.balanced_split(labels, [10, 5], seed=606)
        self.assertEqual(len(first), 40)
        self.assertEqual(len(second), 20)
        self.assertEqual(set(first) & set(second), set())
        # Equal numbers from every class, which is what "balanced" has to
        # mean, or one class quietly carries the result.
        for split, per_class in ((first, 10), (second, 5)):
            counts = {}
            for row in split:
                counts[labels[row]] = counts.get(labels[row], 0) + 1
            self.assertEqual(set(counts.values()), {per_class})

    def test_asking_for_more_than_exists_fails_loudly(self):
        labels = [index % 4 for index in range(40)]
        with self.assertRaises(RuntimeError):
            stage2_stream.balanced_split(labels, [20, 20], seed=606)


class Gate(unittest.TestCase):
    """The gate compares this run against the published soak.

    It did neither of these things on its first run. It read the seed under
    the wrong name, so every key it built was for seed None and nothing ever
    matched; and once that was fixed it compared a healthy stream's boundary 0,
    which is the untrained generator, against the soak's step 0, which is the
    model after all nine tasks. Both are written as 0 and they are different
    models.
    """

    class FakeStore:
        """Stands in for R2, holding one published file written as text."""

        def __init__(self, text):
            self.text = text

        def info(self, key):
            return {"size": len(self.text)}

        def download(self, key, cache):
            path = Path(cache) / "published.jsonl"
            path.write_text(self.text, encoding="utf-8")
            return str(path)

    PUBLISHED = json.dumps({
        "order": "order_A", "seed_label": 3, "soaked_steps": 1000,
        "effective_rank_in_stream": 10.0,
    })

    def run_gate(self, rows):
        store = self.FakeStore(self.PUBLISHED)
        with tempfile.TemporaryDirectory() as cache:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                stage1a_matched.gate(store, rows, cache, [256, 2048])
        return printed.getvalue()

    def row(self, **kw):
        base = {"buffers": "fixed", "n_images": 256, "kind": "soaked",
                "order": "order_A", "seed": 3, "point": 1000,
                "images": "in_stream", "effective_rank": 10.0}
        base.update(kw)
        return base

    def test_the_seed_is_read_under_the_name_the_soak_wrote(self):
        output = self.run_gate([self.row()])
        self.assertIn("All 1 readings reproduce", output)
        self.assertNotIn("Nothing overlapped", output)

    def test_a_healthy_boundary_is_never_matched_against_a_soak_step(self):
        # Same order, seed and number, but a healthy stream. Its value is far
        # from the published one, so if it were compared the gate would fail.
        rows = [self.row(kind="healthy", effective_rank=99.0)]
        output = self.run_gate(rows)
        self.assertIn("Nothing overlapped", output)


if __name__ == "__main__":
    unittest.main()
