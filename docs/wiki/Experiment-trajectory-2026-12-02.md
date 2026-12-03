# 2 December 2026

Stage 2A, the noise soak. The first soak that reached 3,000 steps ended with
the run crashing, not with a reading. The generator now writes a network whose
activations overflow, so the rank code could not run on it.

No measurement was lost that had already been written. 20 probe rows and 2
indicator rows were in R2 before the crash and are still there.

## What was running

Notebook 58, `order_A` seed 0, starting from the boundary 9 model. The run
resumed from a model that had already been soaked for 1,000 steps and carried
it to 3,000.

The soak trains on group 2's pictures with their labels shuffled, at the
stream's own learning rate. Shuffled labels carry no pattern to learn, so
fitting them is memorising noise. That is the point: it is a published way of
damaging a network on purpose.

The soak itself finished. 3,000 steps in 59 minutes 20 seconds, 2.64 steps a
second, final soak loss 0.029. A loss that low on random labels means the model
memorised the noise almost completely.

This ran on Colab. The RunPod attempt the day before was abandoned: even after
moving the pictures into memory, a probe run took 458 seconds against Colab's
35, and the thread-count fix for the rest of it was never seen working on a
pod.

## The crash

At the 2,000-step reading point, the indicator code raised:

```
_LinAlgError: linalg.svd: The algorithm failed to converge because the
input matrix contained non-finite values.
```

It came from `effective_rank`, through `ranks`, through `read_indicators`.

The rank measures read the network that one fixed reference code generates, so
that nothing but the generator can vary. That network's feature matrix came
back holding infinities or NaNs. The singular value decomposition cannot run on
such a matrix, so it raised, and the whole run ended.

The readings at 0 and 1,000 steps had already been taken on an earlier run and
were skipped. So the last known good state of this model is 1,000 soak steps.

## What this means, and what is not established

The straightforward reading is that the soak worked, and worked hard. Fitting
3,000 steps of noise grew the generator's parameters far enough that the
network it writes overflows a 32-bit float in the forward pass. A network that
cannot produce a finite number has lost everything there is to lose.

That is a hypothesis, not a measured fact. Two things are not established:

- **Whether the generator's own parameters are non-finite, or only the
  activations.** These are different failures. The first says the training
  itself diverged. The second says the weights are finite but far too large.
- **Whether this is reachable damage or a broken experiment.** A model that
  overflows is at the extreme end of the damage scale. Stage 2A wants a model
  that has lost plasticity and can still be measured. An overflowing one cannot
  be measured by anything, including the probe.

The evidence that would settle the first is already in R2. The indicator row at
1,000 steps carries `weight_norm_target` and `delta_w_target`. If that row's
norm is already orders of magnitude above the boundary 9 row's, the weights
were on their way out before the crash.

## The code change

`uncle.plasticity_indicators.ranks` no longer raises on a non-finite feature
matrix. It records the share of non-finite values as `nonfinite_{set}` and
writes both rank measures as NaN.

A dead generator is a result. Ending a run over it, hours in, and losing every
row not yet written is not. Commit `3a98a43`, with a test that blows up a small
generator on purpose and checks the row comes back instead of an exception.

Nothing else changed. The dormancy and weight measures already return NaN on a
non-finite model without raising, and the probe trains a fork rather than
decomposing a matrix, so neither needed a guard.

## Next

Restart the Colab runtime so the new code is loaded, then run notebook 58
again. It resumes: the 20 probe rows and 2 indicator rows are skipped and the
2,000-step reading is retaken.

Then read `nonfinite_in_stream` in the new rows. If it is 0 the overflow was
transient and the reading stands. If it is above 0, the soak length has to come
down until the model is damaged and still finite, and the ladder of soak
lengths becomes the experiment rather than a single 3,000-step point.
