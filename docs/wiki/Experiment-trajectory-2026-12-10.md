# 10 December 2026. Both routes read on three damaged seeds

## The run

Notebook 61. The nine models notebook 60 saved, three soak points for each of
three seeds of `order_A`, each read twice: once through the fixed BatchNorm
route the paper uses, once through statistics measured from the model's own
generated weights. Nothing was trained. 2,048 adaptation pictures, 256 reading
pictures, the readers unchanged from notebooks 52 and 55.

The gate passed on all eighteen of notebook 60's fixed-route numbers, so the
models read here are the models that produced that result.

## The pre-registered count

Twelve chances per route: four measures by three seeds, on the in-stream
pictures, counted as agreement when the measure moved the way the probe did.

| Route | Agrees | Of |
| --- | --- | --- |
| fixed | 4 | 12 |
| matched | 7 | 12 |

The rule written into the notebook before the run asked for most of twelve on
one route and few on the other. Seven of twelve is neither. **The notebook
printed NO CLEAN ANSWER, and that stands.** Neither "the measures work and the
protocol breaks them" nor "neither route tracks the damage" is available from
the count.

## What the per-measure table says

The count hides a clean split, and the split is visible in the table the
notebook was always going to print, one row per measure per route per seed.

| Measure | Fixed route | Matched route |
| --- | --- | --- |
| effective rank | 1 of 3 | 1 of 3 |
| srank | 1 of 3 | 0 of 3, all at ceiling |
| dormant 0.01 | 1 of 3 | **3 of 3** |
| dormant 0.1 | 1 of 3 | **3 of 3** |

Every one of the fixed route's four hits is seed 0. Every one of the matched
route's seven hits is a dormant fraction.

**The rank measures fail on both routes.** Through the fixed route, effective
rank rises 99.2 percent on seed 1 and 207.1 percent on seed 2 while the probe
falls 7.28 and 7.42 points. Through the matched route it moves -0.1, +5.8 and
+0.8 percent, which is a different kind of failure: not wrong, but not moving.
srank through the matched route reads 248, 248 and 249 against a ceiling of
256 and says nothing at all, for the third time in this study.

**The dormant fractions move the right way on every seed, but only through the
matched route.** Dormant 0.1 rises 13.0, 0.9 and 8.7 percent. Dormant 0.01
rises 5.7, 0.6 and 11.3 percent. Through the fixed route the same two measures
fall on seeds 1 and 2, by 5.0 and 9.1 percent, and by 13.4 and 23.7 percent.

## How much to believe the dormant result

Less than three out of three suggests.

**Seed 1 barely moved.** Its dormant 0.1 rises 0.9 percent and its dormant 0.01
rises 0.6 percent. Both are an order of magnitude smaller than the other two
seeds.

**And on seed 1 the two picture sets disagree in sign.** Dormant 0.01 reads
+0.6 percent on the in-stream pictures and -0.3 percent on the held-out ones.
Every other row in this study has had the two sets agree. Two picture sets of
the same model disagreeing about the direction is the clearest available sign
that a move is inside the reading's own noise.

So the honest reading is two clear agreements and one non-move, not three
agreements.

**There is still no floor on the matched route.** The reading is deterministic
given a model, so repeating it changes nothing. A floor would need repeated
soaks. Until that exists, 8.7 percent cannot be called large and 0.9 percent
cannot be called small, except against each other.

## No measure traced the shape of the damage

The probe fell at both steps on all three seeds, so a steady fall is the only
path that matches it. Effective rank produced none:

| Seed | Fixed | Matched |
| --- | --- | --- |
| 0 | wobble, middle below both ends | wobble, middle below both ends |
| 1 | steady rise | hump, middle above both ends |
| 2 | steady rise | wobble, middle below both ends |

Where an endpoint comparison agrees, it agrees by accident of where the middle
reading happened to land.

## The matched route is the more reproducible measurement

An unplanned result, and a useful one. These are the three seeds before any
damage, at boundary 9.

| Quantity | Spread across the three healthy seeds |
| --- | --- |
| effective rank, fixed | 42.0 percent of the mean, 5.02 against 2.13 |
| effective rank, matched | 6.6 percent, 136.6 against 135.4 and 152.2 |
| srank, fixed | 28.5 percent, 192 against 106 |
| srank, matched | 0.2 percent, 248 against 249 |
| weight norm | 1.1 percent, 442.8 against 433.5 |
| dormant 0.1, matched | 1.7 percent |

Three runs that differ only by seed give fixed-route effective ranks of 5.02,
2.13 and 3.25. The same three models read through matched statistics give
136.6, 135.4 and 152.2.

So the matched route is not only a different sign. It is a far steadier
quantity between runs. The fixed route's healthy spread of 42 percent is larger
than most of the damage it is being asked to detect.

## The weights grew

| Seed | 0 steps | 2,000 steps | Times |
| --- | --- | --- | --- |
| 0 | 442.8 | 782.1 | 1.77 |
| 1 | 436.2 | 635.9 | 1.46 |
| 2 | 433.5 | 677.0 | 1.56 |

The soak inflates the generated target weights by half again or more. The three
starting norms agree within 1.1 percent, so the growth is the soak's doing.

This is the opposite direction from the unlearning step in the paper's
Section 3.5, where the norm drops to 0.757 of its earlier value and both rank
measures rise. Here the norm grows and effective rank rises on two seeds and
falls on one. The seed that grew most, seed 0 at 1.77, is the one whose
effective rank fell. With three seeds that is not a relation, only a note that
weight scale does not explain this result the way Appendix F bounds it for the
unlearning step.

## What this means for the paper

**The rank measures.** The claim that they do not track the ability to learn is
now supported on damaged models, through both reading routes. This is stronger
than the healthy-stream evidence, because a measure that fails to move when
nothing is happening is a weaker finding than one that rises 207 percent while
the model is being destroyed.

**The dormant fractions.** They become protocol-dependent, in the paper's own
Section 3.1 sense. Read through the default protocol they point the wrong way
on two of three damaged seeds. Read through matched statistics they point the
right way on all three, clearly on two of them. That is a sharper version of
the paper's existing claim, with the damage measured directly rather than
assumed, and it is also a caution: a single measure survives the test, and the
paper should say so rather than reporting one verdict for all three families.

**The reproducibility argument.** The 42 percent healthy spread on fixed-route
effective rank, against 6.6 percent matched, is a direct argument about which
protocol produces a comparable number. It belongs beside Section 3.1.

## Limits

One ordering. One soak recipe. No floor on the matched route. Twelve chances
per route, which is too few for anything but a coarse split, which is why the
pre-registered rule returned no answer rather than a weak one. Nothing here
says which route is the honest one.

## Next

Two candidates, in order of what they would settle.

1. A floor on the matched route. It needs repeated soaks of the same seed, not
   repeated readings. Two extra soaks of one seed would give the first interval
   the matched route has ever had, and would say whether seed 1's 0.9 percent
   and seed 2's 8.7 percent are different numbers.
2. The other two orderings. Three seeds of `order_A` cannot tell a property of
   this architecture from a property of this task order.

---

# 10 December 2026, second run. All nine streams soaked

## The run

Notebook 62. The same soak on all three orderings, three seeds each, writing to
notebook 60's results file under the same run label, so `order_A` resumed and
only the six new streams ran. 405 probe runs in total. Nothing about the recipe
changed, and the 2,000-step end point was fixed before notebook 60 ran, so the
six new streams were judged by a rule that predates their own data.

## The probe: nine of nine

| Stream | Before | After | Change | Floor | Times floor |
| --- | --- | --- | --- | --- | --- |
| order_A seed 0 | 43.5400 | 35.0000 | -8.5400 | 2.0455 | 4.2 |
| order_A seed 1 | 44.1400 | 36.8600 | -7.2800 | 2.8841 | 2.5 |
| order_A seed 2 | 44.1800 | 36.7600 | -7.4200 | 1.5065 | 4.9 |
| order_B seed 0 | 42.2400 | 37.5400 | -4.7000 | 1.4366 | 3.3 |
| order_B seed 1 | 45.0400 | 37.1000 | -7.9400 | 2.9159 | 2.7 |
| order_B seed 2 | 46.0200 | 36.0800 | -9.9400 | 1.6361 | 6.1 |
| order_C seed 0 | 43.9800 | 36.8800 | -7.1000 | 1.1642 | 6.1 |
| order_C seed 1 | 45.1000 | 37.5600 | -7.5400 | 2.2604 | 3.3 |
| order_C seed 2 | 47.2600 | 36.1200 | -11.1400 | 2.5564 | 4.4 |

Every stream passed. Mean change -7.9556, spread 1.8258. Per ordering:
`order_A` -7.7467, `order_B` -7.5267, `order_C` -8.5933, three of three each.
Every soak memorised, with end losses from 0.0245 to 0.1192 against a chance
loss of 2.996. No stream is void.

**The damage is a property of the architecture under this recipe, not of one
task order.** That was the question this run existed to answer.

## The indicators: eight of thirty-six, and they move as one

Fixed route, in-stream pictures, 0 steps against 2,000, counted as agreement
when the measure moved the way the probe did.

| Measure | Agrees |
| --- | --- |
| effective rank | 2 of 9 |
| srank | 2 of 9 |
| dormant 0.01 | 2 of 9 |
| dormant 0.1 | 2 of 9 |

Eight of thirty-six, which is 22 percent.

**The four counts are not four results.** On every one of the nine streams,
either all four measures agree or none of them do. `order_A` seed 0 and
`order_C` seed 1 score 4 of 4. The other seven score 0 of 4.

So the three measures the literature treats as separate diagnostics behave here
as one measure with four names. The effective number of independent tries is
nine, not thirty-six, and that one measure was right on two of them. With nine
tries, two is not far enough below the four or five a coin would give to call
it worse than chance, and this record does not claim that. What it does say is
that no one of the four adds anything the others do not already say.

## The healthy spread is larger than the damage

The starting values, before any soak, across the nine streams.

| Quantity | Smallest | Largest | Largest over smallest | Spread as a share of the mean |
| --- | --- | --- | --- | --- |
| probe accuracy | 42.24 | 47.26 | 1.12 | **3.3 percent** |
| dormant 0.1 | 0.4127 | 0.4708 | 1.14 | 4.6 percent |
| dormant 0.01 | 0.2589 | 0.3444 | 1.33 | 9.9 percent |
| effective rank | 1.4665 | 5.0206 | 3.42 | **47.3 percent** |
| srank | 37 | 192 | 5.19 | **52.2 percent** |

Nine models that all probe within 42.2 and 47.3, a band of 12 percent, read
srank anywhere from 37 to 192, a factor of five.

This is the clearest statement the study has produced about why these measures
cannot be compared across models. The quantity they are supposed to stand for
varies by 3.3 percent between healthy runs. They vary by 47 and 52 percent.
Whatever the rank measures are tracking between one trained model and another,
it is not the ability to learn.

## What is now settled and what is not

**Settled.** The soak damages every stream of every ordering. The fixed-route
indicators track that damage on two streams of nine, and the four measures give
one answer rather than four. The healthy spread of the rank measures is an
order of magnitude larger than the healthy spread of the probe.

**Not settled.** The matched route has been read on `order_A` only, three
streams of the nine. On those three the dormant fractions tracked the damage
and the rank measures did not. Whether that holds on `order_B` and `order_C` is
the one measurement still missing, and notebook 61 reads saved models through
both routes.

**Still outstanding.** No floor on the matched route. One soak recipe. Three
seeds per ordering where the healthy side has five.
