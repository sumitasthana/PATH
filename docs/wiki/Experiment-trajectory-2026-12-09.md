# 9 December 2026. Three seeds of the noise soak, and the indicators fall apart

## The run

Notebook 60, `noise_soak_2k_from_b9`. The same soak as notebook 58, on three
seeds of `order_A` instead of one, with 2,000 steps written down as the
judging point before the run rather than chosen after it.

Everything else was held: group 2's pictures with shuffled labels, the same
2,000 pictures, split seed 606, label seed 5801, batch 64, the stream's own
learning rate read back from the training plan, the probe on group 9 at 250
steps with three rates and five forks, and the fixed BatchNorm route for the
indicators. 135 probe runs in total.

Run on a Paperspace A4000, not Colab. Two setup problems and their causes are
at the end of this page.

## What the probe says

| Stream | 0 steps | 1,000 | 2,000 | Change | Floor | Times floor |
| --- | --- | --- | --- | --- | --- | --- |
| order_A seed 0 | 43.5400 | 39.3400 | 35.0000 | -8.5400 | 2.0455 | 4.2 |
| order_A seed 1 | 44.1400 | 38.4000 | 36.8600 | -7.2800 | 2.8841 | 2.5 |
| order_A seed 2 | 44.1800 | 36.4800 | 36.7600 | -7.4200 | 1.5065 | 4.9 |

Three seeds out of three pass the plasticity gate. Mean change -7.7467, with a
seed-to-seed spread of 0.6906. Every soak memorised: the losses at 2,000 steps
are 0.0245, 0.1015 and 0.0512 against a chance loss of 2.996. No seed is void.

**The damage is a property of the recipe, not of one run.** That was the
question notebook 60 was built to answer, and the answer is yes. Stage 3 has a
damaged arm: nine saved models, three per seed.

The seed-to-seed spread of 0.69 is also the first honest look this study has
had at how much a probe result moves between runs of the same recipe. It is
small next to the fork-to-fork floors of 1.5 to 2.9, which is reassuring about
the probe.

## What the indicators say

Read through the fixed route, in-stream picture set, 0 steps against 2,000.
The prediction under a loss of plasticity is that the rank measures fall and
the dormant fractions rise.

| Measure | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| effective rank | 5.0206 → 3.5459, **agrees** | 2.1305 → 4.2446, DISAGREES | 3.2482 → 9.9756, DISAGREES |
| srank | 192 → 169, **agrees** | 106 → 171, DISAGREES | 162 → 216, DISAGREES |
| dormant 0.01 | 0.2589 → 0.4400, **agrees** | 0.3124 → 0.2706, DISAGREES | 0.3116 → 0.2376, DISAGREES |
| dormant 0.1 | 0.4127 → 0.5703, **agrees** | 0.4502 → 0.4275, DISAGREES | 0.4474 → 0.4067, DISAGREES |

Four of twelve directions agree with the probe. The split is not spread across
measures: **all four agree on seed 0, and none agree on seed 1 or seed 2.**

The probe is unanimous. Every seed lost between 7.3 and 8.5 points of accuracy,
at 2.5 to 4.9 times its own floor. Over the same stretch, on two of the three
seeds, every indicator moved the way a *healthier* network is supposed to
move. Seed 2's effective rank tripled, from 3.2482 to 9.9756, while its probe
fell 7.42 points.

The probe picture set agrees with the in-stream set on every row, as it has
throughout the study, so this is not about unfamiliar input.

## What this does to the 3 December claim

The 3 December record says: "on it all four indicators agree with the probe for
the first time in this study." That sentence is now known to be about seed 0,
not about damage. Run the same recipe on two more seeds of the same ordering
and the agreement disappears completely.

This is the correct reading of notebook 58 with hindsight: it reported a
one-seed coincidence as a property of damaged models. The 3 December page
listed "one seed and one order" as its first limit, so the limit was stated. It
turned out to be the limit that mattered.

## The indicators are not stable enough to compare across models

Two separate pieces of evidence from this run.

**The starting values differ by more than the damage does.** At boundary 9,
before anything is done, effective rank reads 5.0206 on seed 0, 2.1305 on seed
1 and 3.2482 on seed 2. That is a factor of 2.4 between seeds of the *same*
ordering with the *same* recipe. srank reads 192, 106 and 162. The soak then
moves effective rank by between 1.5 and 6.7. A measure whose healthy value
varies that much between runs cannot be put on one axis against a damaged one.

**The same seed does not even repeat itself.** Notebook 58 soaked seed 0 with
this recipe and read effective rank 5.0206, 5.6041, 3.5086 at 0, 1,000 and
2,000 steps. Notebook 60 soaks the same seed with the same recipe and reads
5.0206, 2.7233, 3.5459.

The 0-step reading is identical to four decimal places, which confirms the
reader itself is deterministic and that moving from Colab to a Paperspace A4000
changed nothing about how a model is read. What differs is the model, because
training on a GPU is not bit-exact and memorising noise amplifies small
differences. The probe absorbed that: 43.04 against 43.54 at the start, 36.20
against 35.00 at the end, both differences inside the floor. The indicator did
not: 5.6041 against 2.7233 at the 1,000-step point, a factor of two, on what is
meant to be the same model.

This is the same lesson as the 28 November and 6 December defects, arriving
from the data instead of from a printing bug: the rank measures are the
noisiest quantities in this study, and a rule that reads their sign states more
than they support.

## Where this leaves the study

| Question | Where it stands |
| --- | --- |
| Can this architecture lose plasticity? | Yes, settled. Three seeds out of three, 2.5 to 4.9 times the floor, end point fixed before the run. |
| Do the cheap indicators detect it? | On the fixed route, no. Four of twelve directions, and the four are one seed. |
| Is the 3 December agreement still a result? | No. It is a seed-0 coincidence. The sentence in the index has been corrected. |
| Does the matched route rescue them? | Unknown, and now the first thing to check. The 6 December matched reading covers seed 0 only, which is the seed where everything agreed anyway. Notebook 59 reads saved models, and this run saved nine. |
| Is the floor still the right yardstick? | For the probe, yes, and it now has a seed-to-seed spread beside it. For the indicators there is still no floor at all, which is why their disagreement has to be read as direction only. |
| One ordering | Only `order_A` was run. Whether order_B and order_C behave the same way is untested. |
| One recipe | One soak rate, one step count, one soaked group. A result here is a result for this recipe. |

## Next

Read the nine saved models through notebook 59, both routes, all three seeds.
That is the only measurement that can tell a broken indicator from a broken
reading route, and it trains nothing, so it is cheap.

## Two setup problems on Paperspace

Recorded because both will recur on any machine that is not Colab.

**Paperspace project secrets do not reach a Notebook.** The DigitalOcean
documentation injects secrets with a `secret:NAME` reference written into a
Deployment or Workflow spec, and describes project scope as applying to
Workflows. Notebooks have no field to put that reference in. The keys were
supplied through the repository's own `.env` file instead, which the notebook
already looks for. Jupyter will not upload a file whose name begins with a dot,
so the file was uploaded as `env.txt` and copied into place with
`shutil.copy`; `Path.rename` fails across the two disks with
`Invalid cross-device link`.

**The setup cell installs boto3 only when it is missing.** Paperspace ships an
older boto3, so the check passed and the install was skipped, and
`R2Store.connect` failed with
`TypeError: Got unexpected keyword argument 'request_checksum_calculation'`.
That argument needs botocore 1.36 or newer, which is what `pyproject.toml`
already requires. The notebook's check tests for presence, not version. It
should test the version.
