# 6 December 2026

Notebook 59 read the three soaked models through both BatchNorm routes. The
question was whether notebook 58's result is a property of the measures or of
the reading protocol.

The answer is in two halves, and they point different ways. **The direction
survives the route change. The size does not.**

## The run

Notebook 59, `order_A` seed 0, soak steps 0, 1,000 and 2,000. The 3,000-step
model was left out because it is not finite. Nothing was trained. Three saved
models, each read through the fixed route and the matched route, on both
picture sets.

The fixed route is the BatchNorm statistics a freshly built ResNet50 starts
with, the same for every model. The matched route measures each layer's
statistics from the model's own generated weights, on 2,048 training pictures.

## The table

| Measure | Route | 0 | 1,000 | 2,000 | Change | Of start |
| --- | --- | --- | --- | --- | --- | --- |
| effective rank | fixed | 5.0206 | 5.6041 | 3.5086 | -1.5121 | **-30.1%** |
| effective rank | matched | 136.6221 | 133.3081 | 135.1060 | -1.5161 | **-1.1%** |
| srank | fixed | 192 | 192 | 166 | -26 | -13.5% |
| srank | matched | 248 | 249 | 249 | +1 | at ceiling |
| dormant 0.01 | fixed | 0.2589 | 0.2470 | 0.4419 | +0.1830 | +70.7% |
| dormant 0.01 | matched | 0.1114 | 0.1178 | 0.1178 | +0.0064 | +5.7% |
| dormant 0.1 | fixed | 0.4127 | 0.4095 | 0.5613 | +0.1486 | +36.0% |
| dormant 0.1 | matched | 0.1953 | 0.2186 | 0.2212 | +0.0259 | +13.3% |

The `probe` picture set agrees with `in_stream` on every row, as it has
throughout the study.

## What survives

**The sign flip does not happen.** On the fifteen healthy streams the matched
route turned effective rank's fall into a rise, on 15 of 15. On the soaked
model it does not. Both routes move the same way on effective rank and on both
dormant fractions.

That is worth something on its own. The route change is not a switch that
reverses whatever the fixed route says. On a damaged model the two routes
agree about which way things went.

It also sharpens what the 20 November result was. Healthy streams gain about
37 points of matched-route effective rank over nine groups, from 106.272 to
143.001. The soaked model starts at 136.6221, which is where a boundary 9 model
of this study sits, and 2,000 soak steps move it by 1.5 points. So on the
matched route the soak does not undo the gain. It stops it.

## What does not survive

**The size collapses.** Effective rank falls 30.1 percent of its starting value
through the fixed route and 1.1 percent through the matched one, a ratio of
0.04. The damage is plain on one route and nearly invisible on the other.

**The matched effective rank is not even a steady fall.** It reads 136.6221,
then 133.3081, then 135.1060. The middle point is below both ends. A measure
that goes down and then back up has wobbled, and with one seed and no repeated
readings there is no floor here to say whether a move of 1.5 points on a base
of 136 is the model or the measurement.

**srank on the matched route reports nothing.** It reads 248, 249, 249 against
a ceiling of 256, which is the number of pictures in the reading set. Notebook
52 found the same thing on the healthy streams, 248.20 at boundary 0 and 248.40
at boundary 9, and the 16 November record called it untested. This confirms it
on a damaged model: the measure is out of room and cannot say anything either
way.

**The two routes locate the damage at different times.** The probe fell 3.60
points in the first thousand steps and 3.24 in the second, so the damage is
spread fairly evenly. The fixed-route dormant fraction moves almost entirely in
the second window: 0.2589, 0.2470, 0.4419. The matched-route dormant fraction
moves almost entirely in the first: 0.1114, 0.1178, 0.1178, where 90 percent of
its total change happens before step 1,000 and it is flat afterwards. Neither
route sees both halves.

## Where this leaves notebook 58's result

The 3 December headline was that all four indicators agree with the probe. That
is true, and it is true only on the fixed route.

The honest version after this run is narrower:

- Effective rank and both dormant fractions move the right way on both routes.
- On the matched route they move by 1 to 13 percent of where they started,
  against 30 to 71 percent on the fixed route.
- srank is at its ceiling on the matched route and says nothing.
- No measure tracks the damage through both halves of the soak on either route.

So the claim that can be made is about the fixed protocol. The weaker claim that
holds on both routes is directional only: whatever these measures are reading,
it does not move the wrong way when the model is really damaged.

## The gate

The fixed-route readings reproduced notebook 58's Table 4, which is what the
notebook checks before printing anything else. Same files, nothing trained in
between, so this says the model being read is the model that produced the
3 December result.

## A defect found and fixed in the printing

The comparison table put a fall of 1.5121 from 5.0206 beside a fall of 1.5161
from 136.6221 and labelled both "agrees". The two numbers look identical in a
column of absolute changes and are 30 percent and 1 percent of their own
starting values.

Three changes, commit `235d0db`. Every row now carries the change as a share of
its starting value. srank on the matched route prints "at ceiling" rather than a
verdict. The closing verdict separates the question of sign from the question of
size, and says explicitly when the middle reading sits below both ends.

This is the third time in two weeks that a rule comparing only signs has stated
something the numbers behind it did not support. Notebook 57's separation rule
did it on 28 November, notebook 58's soak gate did it on 3 December, and this is
the third.

## Limits

- One stream, one seed, one soak schedule.
- No floor on the matched route. The fixed route has notebook 58's fork-to-fork
  floor for the probe, but there is no repeated reading of either rank measure
  here, so "1.1 percent" cannot be called small or large against anything.
- This does not say which route is the honest reading. It says whether the two
  agree, and on direction they do.
- The soaked models' weight norms were read in the same run and belong in the
  next update of this page.

## Next

Two things, in this order.

1. **Repeat the matched-route reading enough times to get a floor on it.** The
   reading is deterministic given a model, so a floor has to come from repeated
   models, not repeated readings: the rerun at 2,000 steps on more seeds gives
   both at once.
2. **Rerun the soak with 2,000 steps fixed as the end point in advance**, on
   more seeds, and read both routes at every point from the start.
