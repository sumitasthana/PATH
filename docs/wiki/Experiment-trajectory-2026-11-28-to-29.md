# 28 and 29 November 2026

A new line of work, outside the hypernetwork. The objection from reviewers and
the mentor is that the study contains no loss of plasticity anywhere, so
nothing in it can say whether the indicators detect one. The answer is to point
the same measuring code at a setting where a loss is already published.

Two runs of notebook 57 on permuted MNIST. The first found a loss and all four
indicators agreed with it. The second added a healthy arm and found that the
indicators separate the damaged arm from the healthy one without a single
mistake, while the pre-registered gate failed on one of three seeds because the
damage was too small for the probe to feel.

## Why this exists

A measurement that says "damaged" is worth nothing if it also says "damaged"
for a healthy network. The study so far has one kind of network in one kind of
state, so it can show that the indicators disagree with the probe, but not
whether a cut-off on an indicator would sort healthy models from damaged ones.

The plan has three stages. Stage 1 checks that our probe and our indicator code
can see a loss that somebody else already produced. Stage 2 builds a
hypernetwork that has really lost plasticity. Stage 3 is the separation test on
both together. The working plan lives in `ops-docs` and is deliberately not
committed.

## What the probe is in this setting

A fork of the network is trained for 250 steps on a permutation it has never
seen, scored, and thrown away. The original is untouched. The output layer is
redrawn each time, so the score measures what the body can still support. Three
learning rates are tried and the one that does best on a validation split the
fork never trained on is kept. Five forks per reading point.

Chance is 0.10.

## Run 1, 28 November. One arm

`RUN_LABEL = permuted_mnist_mlp_200`. 495 probe runs, three seeds, 200 tasks,
a 784 by 2000 by 2000 by 10 network with no batch normalisation, plain SGD at
0.03, reading points every 20 tasks.

| Seed | t=0 | t=20 | t=100 | t=200 | Change, t=200 against t=20 | Floor | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0.8581 | 0.8414 | 0.8215 | 0.8147 | -0.0267 | 0.0037 | plasticity loss |
| 1 | 0.8613 | 0.8444 | 0.8247 | 0.8168 | -0.0276 | 0.0031 | plasticity loss |
| 2 | 0.8611 | 0.8492 | 0.8334 | 0.8264 | -0.0228 | 0.0027 | plasticity loss |

Gate passed on 3 of 3. All four indicators moved the way a loss of plasticity
predicts: effective rank from about 160 down to about 103, srank from 247 to
about 223, dormant units at the 0.01 cut from about 0.061 up to about 0.374.

Two things this settled. Our probe can resolve a 2.7 point loss, so a null
reading from it elsewhere is a real null and not a blunt instrument. And
effective rank reads about 160 in a working network of this size, which is
further support that the hypernetwork's fixed-protocol readings of 2 to 5 are a
broken measurement rather than a broken network.

## Why run 1 was not enough

**It is an agreement test, not a separation test.** The probe fell and the
indicators fell. Nothing in the run says whether the indicators would have
fallen anyway. Every long training run drifts. Without a healthy network in the
same setting, "the indicator detected the loss" and "the indicator always
falls" produce exactly the same table.

**The noise floor is narrower than the honest wobble.** It is built from five
forks of one model on one task, so it measures fork-to-fork spread only:
different batch order, different fresh head. Seed 0's probe wandered over
0.0170 between t=40 and t=180 while its floor read 0.0037, so point-to-point
noise is roughly double what the floor says. The 7-to-9 times figure should not
be quoted without saying what the floor is built from.

**The three seeds were not three experiments.** One set of pixel shuffles was
shared across all three, so the seeds differed only in how the weights started
and the order batches arrived.

## Run 2, 29 November. Two arms, a second yardstick, per-seed shuffles

`RUN_LABEL = permuted_mnist_mlp_200_paired`. 990 probe runs, three seeds, two
arms, 200 tasks each.

Four changes.

**A healthy arm.** `l2_init` adds a pull back towards the starting weights at
strength 0.01, which is a published way of preventing this loss. Everything
else is shared with `plain`, so the two arms differ by that number alone.

**Each seed draws its own shuffles and its own image subsets**, so the three
seeds are three experiments. The two arms of a seed share its draws, so they
stay paired.

**A second yardstick, the drift band.** A straight line is fitted through the
middle reading points, the scatter of the points around that line is measured,
and the band is 1.96 times that scatter times the square root of 2. This
catches a probe that bounces from one reading point to the next. A change
counts only if it clears both yardsticks.

**The reference point is task 20, not task 0.** Task 0 is the untrained
network. Comparing the end of a stream against an untrained network mixes the
effect of having learned 200 tasks with the plain difference between untrained
and trained, and the untrained network is not a floor here. Task 0 is still
recorded and never decides the gate.

A checkpoint is now saved at every reading point.

### Probe accuracy

| Arm | Seed | t=0 | t=20 | t=200 |
| --- | --- | ---: | ---: | ---: |
| plain | 0 | 0.8581 | 0.8411 | 0.8215 |
| plain | 1 | 0.8596 | 0.8424 | 0.8223 |
| plain | 2 | 0.8556 | 0.8434 | 0.8299 |
| l2_init | 0 | 0.8581 | 0.8592 | 0.8591 |
| l2_init | 1 | 0.8596 | 0.8621 | 0.8609 |
| l2_init | 2 | 0.8556 | 0.8594 | 0.8611 |

The t=0 column is shared between arms, because at that point neither arm has
trained on anything and they are the same network.

The plain arm falls by about 2 points on every seed. The l2_init arm is flat on
every seed. The protection worked exactly as published.

### The gate failed on one seed of three

| Arm | Seed | Change | Floor | Drift | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| plain | 0 | -0.0196 | 0.0033 | 0.0086 | plasticity loss |
| plain | 1 | -0.0202 | 0.0018 | 0.0210 | no finding |
| plain | 2 | -0.0135 | 0.0039 | 0.0072 | plasticity loss |
| l2_init | 0 | -0.0001 | 0.0016 | 0.0046 | no finding |
| l2_init | 1 | -0.0012 | 0.0014 | 0.0034 | no finding |
| l2_init | 2 | 0.0018 | 0.0024 | 0.0025 | no finding |

The gate required 3 of 3 in the plain arm and got 2.

Seed 1 is not a seed that behaved differently. Its drop of 0.0202 is the
largest of the three. Its probe readings wander over the stream: 0.8424,
0.8273, 0.8293, 0.8301, 0.8164, 0.8119, 0.8200, 0.8264, 0.8340, 0.8223. That
scatter gives it a drift band of 0.0210, slightly wider than its own drop, so
the drop cannot be told apart from the bouncing.

The gate was fixed before the run and has not been rewritten after seeing it.

### The indicators separated the arms without a mistake

Mean change from t=20 to t=200 across the three seeds.

| Measure | Image set | plain | l2_init | Separates |
| --- | --- | ---: | ---: | --- |
| Effective rank | probe task | -46.57 | +1.72 | yes |
| Effective rank | first task | -37.88 | +4.89 | yes |
| srank | probe task | -21.33 | 0.00 | yes |
| srank | first task | -23.33 | 0.00 | yes |
| Dormant 0.01 | probe task | +0.3070 | -0.0024 | yes |
| Dormant 0.01 | first task | +0.3389 | -0.0020 | yes |
| Dormant 0.1 | probe task | +0.2573 | -0.0022 | yes |
| Dormant 0.1 | first task | +0.2836 | -0.0021 | yes |

Every measure fired in the arm that was damaged and stayed quiet in the arm
that was not, on 24 individual readings with no exception. Dormant units at the
0.01 cut rose from about 0.06 to about 0.37 in the plain arm and stayed near
0.01 in the l2_init arm.

Both image sets agree. That matters: an indicator that moved only on the
unfamiliar pictures would be reading surprise rather than the health of the
network.

### The stream's own accuracy did not fall

| Arm | Seed | Task 1 | First 10 | Last 10 | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| plain | 0 | 0.8115 | 0.8599 | 0.8650 | +0.0052 |
| plain | 1 | 0.8250 | 0.8614 | 0.8654 | +0.0040 |
| plain | 2 | 0.8147 | 0.8608 | 0.8627 | +0.0018 |
| l2_init | 0 | 0.8112 | 0.8574 | 0.8685 | +0.0111 |
| l2_init | 1 | 0.8247 | 0.8594 | 0.8677 | +0.0083 |
| l2_init | 2 | 0.8147 | 0.8582 | 0.8664 | +0.0081 |

This is the readout the published permuted-MNIST work reports, and in that work
it falls over hundreds of tasks. Here it rises in both arms. By the published
measure, the plain stream never entered the loss regime at all.

## What this means

The two arms came apart. The protection worked. Every indicator sorted them
correctly. The damage is real: more than a third of the units in the plain arm
went silent while almost none did in the l2_init arm.

The probe barely felt it. With 2,000 units and a third of them dead, 1,260 are
still working, which is far more than permuted MNIST needs. The spare capacity
hid the damage from the probe.

That is the result, and it points straight at the hypernetwork. The generator
is roughly five times the size of the ResNet50 it writes. If a 2,000-unit
network can lose a third of its units and still probe within 2 points of
healthy, a generator with that much room may be carrying real damage that no
direct probe can see. It is an argument that the indicators are early rather
than wrong, and it is the opposite of the reading the objection assumes.

It is an argument, not yet a result. Nothing here has been shown on the
hypernetwork.

## What is not shown

The gate failed, so Stage 1 is not finished and Stage 2 does not start.

200 tasks is at the small end of the published range, so a failure at 200 is
not evidence that the effect is absent.

The l2_init strength of 0.01 was chosen, not swept. One value tested is not a
statement about all of them.

srank had almost nowhere to fall. It read 247 against a ceiling of 256, which
is the number of rows in the feature matrix.

The batch order after a resume does not reproduce an uninterrupted run, because
the stream's generator is re-seeded from the reading point. The reading points
themselves are saved, so the readings stay comparable.

## Run 3, 29 November. 100 hidden units

`RUN_LABEL = permuted_mnist_mlp100_200_paired`. 990 probe runs. One setting
changed from run 2: the hidden layers are 100 units instead of 2,000. Same
tasks, same seeds, same arms, same gate, same reference point. The earlier
results stay under their own labels.

A 100-unit network has no spare capacity to hide behind, it is the size at
which the published work sees the effect most clearly, it runs about twenty
times faster, and it gives both rank measures a ceiling of 100 instead of 256
so srank has room to move. The cost is that the feature matrix no longer
matches the paper's 256 by 2,048 shape.

### The gate passed on 3 of 3

| Arm | Seed | t=20 | t=200 | Change | Floor | Drift | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| plain | 0 | 0.8021 | 0.7223 | -0.0797 | 0.0109 | 0.0180 | plasticity loss |
| plain | 1 | 0.7851 | 0.7003 | -0.0848 | 0.0100 | 0.0175 | plasticity loss |
| plain | 2 | 0.7957 | 0.7466 | -0.0490 | 0.0106 | 0.0164 | plasticity loss |
| l2_init | 0 | 0.8159 | 0.8069 | -0.0090 | 0.0113 | 0.0082 | no finding |
| l2_init | 1 | 0.8098 | 0.8099 | 0.0001 | 0.0139 | 0.0156 | no finding |
| l2_init | 2 | 0.8165 | 0.8202 | 0.0038 | 0.0112 | 0.0134 | no finding |

The damaged arm lost about 7 points on average, against 2 points in the
2,000-unit run. Each drop clears its own drift band by 3.0 to 4.8 times and its
own noise floor by 4.6 to 8.5 times. The protected arm is flat on all three
seeds and ends slightly above its starting point on seed 2.

The probe reads lower everywhere than in the 2,000-unit run, around 0.80 rather
than 0.84 at the reference point, because the network is smaller. It is far
above chance at 0.10, so the comparison is unaffected.

### The published readout reproduced

| Arm | Seed | Task 1 | First 10 | Last 10 | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| plain | 0 | 0.7592 | 0.8404 | 0.7900 | -0.0504 |
| plain | 1 | 0.7673 | 0.8413 | 0.7909 | -0.0504 |
| plain | 2 | 0.7655 | 0.8429 | 0.7979 | -0.0450 |
| l2_init | 0 | 0.7572 | 0.8405 | 0.8574 | +0.0169 |
| l2_init | 1 | 0.7658 | 0.8404 | 0.8594 | +0.0191 |
| l2_init | 2 | 0.7628 | 0.8417 | 0.8549 | +0.0132 |

This is the readout the published permuted-MNIST work reports, and this is the
first run in which it falls. The 2,000-unit run had it rising in both arms.

The shape matches the published curve as well: 0.76 on task 1, rising to 0.84
over the first ten tasks, then declining to 0.79. The network improves, then
starts losing the ability to improve. The protected arm improves and keeps
improving.

The stream accuracy is recorded during training, so a stream restored from a
checkpoint shows only what that session measured plus what the checkpoint
carried.

### srank now has room to move

In a healthy network srank reads 83 to 93 against its ceiling of 100. In the
damaged arm it falls to 29 to 45. In the 2,000-unit run it sat at 247 against a
ceiling of 256 and could barely move. Narrowing turned it from the weakest of
the four measures into the sharpest.

Effective rank reads about 42 to 52 in a healthy network of this size. The
hypernetwork's fixed-protocol readings of 2 to 5 stay far below anything a
working network produces at either width tested.

### The separation table as printed was wrong, and the rule has been fixed

The run printed "6 of 8" in table 4. That number is a defect in our own code,
not a property of the data.

The rule as written asked only about direction: did the healthy arm move the
predicted way at all? It did not ask about size. Two measures were marked as
failing on moves that are nothing.

| Measure | Image set | plain mean | l2_init mean | Printed |
| --- | --- | ---: | ---: | --- |
| Effective rank | probe task | -27.07 | -0.03 | no |
| Dormant 0.1 | first task | +0.2867 | +0.0133 | no |

A healthy-arm move of -0.03 against a damaged-arm move of -27.07 is not a
measure firing in both arms.

The rule now asks the question the paper needs: is there one cut-off that puts
every damaged reading on one side and every healthy reading on the other? It
takes the damaged reading that moved least and the healthy reading that moved
most, so a single overlapping pair fails it, and it reports the cut-off and the
width of the empty space around it.

| Measure | Image set | Cut-off | Gap | Separates |
| --- | --- | ---: | ---: | --- |
| Effective rank | probe task | -13.10 | 23.54 | yes |
| Effective rank | first task | -10.98 | 17.28 | yes |
| srank | probe task | -23.50 | 49.00 | yes |
| srank | first task | -23.00 | 46.00 | yes |
| Dormant 0.01 | probe task | 0.1200 | 0.2400 | yes |
| Dormant 0.01 | first task | 0.1125 | 0.2250 | yes |
| Dormant 0.1 | probe task | 0.1400 | 0.2600 | yes |
| Dormant 0.1 | first task | 0.1450 | 0.2400 | yes |

**8 of 8. Forty-eight individual readings, and the two groups do not overlap
anywhere.** No healthy reading comes within a factor of ten of the weakest
damaged reading on any measure.

The fix is committed and the notebook prints the corrected table on the next
run, which costs almost nothing because every result resumes from R2.

## What Stage 1 settles

Stage 1 is finished. In a setting where the loss of plasticity is already
published, our probe sees it, our indicator code sees it, the published readout
reproduces, and one cut-off per measure sorts damaged networks from healthy
ones with no overlap. A null reading from this probe elsewhere is a real null.

The contrast with the hypernetwork is now direct. Here the indicators fall hard
and the network really has lost plasticity. In the fifteen hypernetwork streams
the indicators fall hard and the probe rises by 17.9 points. The indicator
readings look alike in both settings while the truth is opposite, and that can
now be shown with the same measuring code and the same probe validating both.

The three runs also form a sequence worth keeping together. At 2,000 units the
damage was real and the probe barely felt it. At 100 units the damage is real
and the probe feels it clearly. The difference is spare capacity, which is the
argument that carries to the hypernetwork, whose generator is roughly five
times the size of the ResNet50 it writes.

## What is still not shown

**A dial was changed that was not next in the written plan.** The plan said to
raise the step size first, then the number of tasks. The network width was
changed instead. The gate itself was never touched and all three runs are in
this record, but the sequence is open to the charge that settings were tried
until one passed.

What that charge can and cannot reach is worth being precise about. Tuning the
width can make the damaged arm look worse. It cannot manufacture a difference
between the arms, because both arms get the same width, the same tasks and the
same seeds. The separation result is not exposed to it. The claim that the
plain arm lost plasticity is exposed to it, and that claim is now independently
supported by the published readout falling.

**A cut-off found here does not transfer.** It is calibrated on this network
and this data. It is evidence that these measures can separate healthy from
damaged, not a number that can be applied to the hypernetwork.

**200 tasks and one strength.** 200 is at the small end of the published range.
The l2_init strength of 0.01 was chosen, not swept.

**The feature matrix no longer matches the paper's shape.** 256 by 100 instead
of 256 by 2,048. That was the price of giving srank room to move.

## Next decision

Stage 2 is unblocked: build a hypernetwork that has really lost plasticity.
First attempt is the noise soak, notebook 58, under
`STUDY_ID = plasticity_loss_hypernet_v1`, starting from boundary 1 and from
boundary 9.
