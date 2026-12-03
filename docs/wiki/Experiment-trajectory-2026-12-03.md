# 3 December 2026

Stage 2A finished its first soak and produced the result the whole stage was
built to get: a hypernetwork that has really lost plasticity. On that model,
at 2,000 soak steps, all four indicators agree with the direct probe for the
first time in this study.

The run is void by its own gate, because the end point it is judged at is
3,000 steps and the soak diverged before reaching it. The usable experiment is
the stretch from 0 to 2,000 steps.

## The run

Notebook 58, `RUN_LABEL = plasticity_loss_hypernet_v1`, soak label
`noise_soak_from_b9`. One stream, `order_A` seed 0, starting from the boundary
9 model. 60 probe runs.

The soak trains on group 2's pictures with their labels shuffled, at the
stream's own learning rate. There is no pattern in shuffled labels, so a low
loss means the model memorised the set rather than learned anything. Readings
at 0, 1,000, 2,000 and 3,000 soak steps. The probe forks the model, trains the
fork for 250 steps on group 9, the held-out group no stream ever learns,
scores it and throws it away. Five forks per reading point, each the best of
three learning rates chosen on a validation split the fork never trained on.
Chance is 5 percent.

## Probe accuracy

| Soak steps | 0 | 1,000 | 2,000 | 3,000 |
| --- | --- | --- | --- | --- |
| Probe accuracy | 43.04 | 39.44 | 36.20 | 36.24 |

The fall from 0 to 2,000 steps is -6.84 points against a floor of 2.21, so 3.1
times the floor. From 2,000 to 3,000 the probe does not move: +0.04, which is
nothing.

**This is the first hypernetwork model in the study whose ability to learn
something new has gone down.** Every one of the fifteen healthy streams moved
the other way, gaining about 17.9 points from boundary 0 to boundary 9.

## Did the soak work

| Soak steps | Soak loss | Chance | Memorised |
| --- | --- | --- | --- |
| 1,000 | 0.0823 | 2.996 | yes |
| 2,000 | 0.0258 | 2.996 | yes |
| 3,000 | not a number | 2.996 | diverged |

The soak memorised the shuffled labels almost completely by 1,000 steps and
went further by 2,000. Between 2,000 and 3,000 the training stopped producing
finite numbers.

## The indicators

Read through the fixed reference route, the same route the fifteen published
streams used, so these numbers sit beside those directly.

| Measure | Set | 0 | 1,000 | 2,000 | 3,000 |
| --- | --- | --- | --- | --- | --- |
| effective rank | in_stream | 5.0206 | 5.6041 | 3.5086 | not a number |
| effective rank | probe | 4.9459 | 5.6475 | 3.5421 | not a number |
| srank | in_stream | 192 | 192 | 166 | not a number |
| srank | probe | 189 | 191 | 163 | not a number |
| dormant 0.01 | in_stream | 0.2589 | 0.2470 | 0.4419 | 0.3654 |
| dormant 0.01 | probe | 0.2581 | 0.2463 | 0.4406 | 0.3648 |
| dormant 0.1 | in_stream | 0.4127 | 0.4095 | 0.5613 | 0.4592 |
| dormant 0.1 | probe | 0.4122 | 0.4083 | 0.5610 | 0.4588 |

A loss of plasticity predicts the rank measures fall and the dormant fractions
rise.

**At 2,000 steps every indicator points the right way.** Effective rank falls
from 5.02 to 3.51, srank from 192 to 166, dormant 0.01 rises from 0.259 to
0.442 and dormant 0.1 from 0.413 to 0.561. The probe fell over the same
stretch. Both image sets agree to three decimal places with each other, which
they have done throughout the study.

This has not happened before. In the fifteen healthy streams the indicators
fell hard while the probe rose 17.9 points. The obvious reading of that was
that the indicators are simply wrong on this architecture. This run says
something narrower: when the damage is real, they see it.

**At 1,000 steps every indicator points the wrong way.** Effective rank rises
from 5.02 to 5.60, srank does not move at all, and both dormant fractions fall
slightly. The probe had already lost 3.60 points by then, which is 1.6 times
its floor.

So the indicators do not track the damage as it accumulates. They register
nothing over the first half of the fall and then move all at once. That is a
limit on using them as an early warning, which is the use the literature
proposes for them.

## The 3,000-step point is void

The soak loss there is not a number, both rank measures are not numbers, and
the model is partly non-finite. The gate reads that reading point and declares
the run void, which is correct under its own rule.

Two things at that point should not be read as results. The probe still returns
36.24, and the dormant fractions come back down, from 0.442 to 0.365 and from
0.561 to 0.459. A movement in the healthy direction at a point where the model
cannot produce finite numbers is not evidence about plasticity.

The probe reading being finite at all says the generator's own parameters are
probably not non-finite, since a fork of a non-finite model could not train to
36 percent. What is non-finite is the network the fixed reference code
generates. That code is a point the generator was never trained near, so it is
where the generator's growth shows up first. This is consistent with the
2 December crash and is still not measured directly.

## Limits

- **One seed, one order, one soak schedule.** The healthy comparison set has
  five seeds across three orders.
- **One yardstick, and a generous one.** The floor is the spread across five
  forks of one model on one task, so it measures fork-to-fork wobble only.
  Notebook 57 had a floor and a drift band. Four reading points are too few to
  fit a drift band, so a margin of 3.1 times here is worth less than 3.1 times
  there.
- **Reading 2,000 steps as the end point is a choice made after seeing the
  data.** The run was designed to end at 3,000. A confirming run has to fix
  2,000 as the end point before it starts.
- **The matched route was not read.** On 20 November, reading the fifteen
  healthy streams through BatchNorm statistics measured from their own weights
  turned effective rank completely over, from falling on 15 of 15 to rising on
  15 of 15. If the fall at 2,000 steps here is also a property of the fixed
  route, the agreement with the probe is about the route and not about the
  measure. This has to be read before the result can be claimed.
- **The share of non-finite values was not printed.** The rows carry
  `nonfinite_in_stream` and `nonfinite_probe` from the 2 December change, and
  the summary does not show them.

## Decisions

1. Rerun with 2,000 steps as the end point, fixed in advance, on more seeds.
   The soak length is now known to sit between damage and divergence, so the
   ladder is 500, 1,000, 1,500, 2,000 rather than one long soak.
2. Read the matched route at the same reading points, on the same saved models,
   before writing any of this into the paper.
3. The verdict line was fixed the same day. It read a loss of nan as "the soak
   never memorised", which states the opposite of the table above it. It now
   says the soak diverged. Commit `aebe65d`.
