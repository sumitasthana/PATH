# The paper revision runs

Four scripts that close the evidence gaps in the TMLR draft. They are plain
Python files, not notebooks, so they run from a pod terminal and keep running
after you close the laptop.

Everything writes to R2 as it goes. Every script reads its own results file
back on startup and skips what is already finished, so stopping a run and
starting it again loses at most one model.

## On a pod, from nothing

```bash
cd /root
git clone https://github.com/sumitasthana/PATH.git
cd PATH
pip install -r requirements.txt
bash scripts/revision/run_all.sh
```

Credentials come from the pod's own secrets. Set `R2_ENDPOINT`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` and `RUNPOD_API_KEY` as Runpod
secrets on the pod and the scripts find them, under the plain name or under
Runpod's `RUNPOD_SECRET_` prefix. A `.env` file in the checkout still works
as a fallback if you prefer it.

To rerun one stage on a fresh pod, clone again first. The checkout lives on
the container disk, so a new pod starts with nothing:

```bash
cd /root && git clone https://github.com/sumitasthana/PATH.git && cd PATH
pip install -r requirements.txt
ONLY=stage1a bash scripts/revision/run_all.sh
```

Clone into `/root` and not `/workspace`. A network volume refuses the
permission change git makes on its own lock file, and the clone dies with
`chmod on .git/config.lock failed`. Nothing is lost by using the container
disk: every result goes to R2, so the checkout does not need to survive the
pod.

`RUNPOD_API_KEY` needs the `pods:write` scope. It is what lets the pod shut
itself down when the work ends.

Check it works before committing a GPU-day to it. The smoke run uses tiny
picture counts and a twenty-step soak, takes a few minutes, and writes
nothing to R2:

```bash
python scripts/revision/stage1a_matched.py --smoke --no-upload
python scripts/revision/stage2_stream.py --smoke --no-upload
```

To watch a long run from another terminal:

```bash
tail -f outputs/revision-logs/stage2-resnet50.log
```

## What each script does

### `stage1a_matched.py`: the matched readings, no ceiling, with error bars

Reads checkpoints that are already in R2. Trains nothing. About an hour.

Closes three gaps at once, because all three are the same forward pass read
three ways:

- matched BatchNorm statistics on all nine soaked streams, where the published
  run covers three
- 2,048 pictures instead of 256, so srank stops sitting on a ceiling it cannot
  exceed
- five independent draws of the calibration pictures, which is what the error
  bars are made of

It prints a gate first. The fixed-route readings here come from the same files
the published run read, so they must reproduce it. If the gate fails, the
model being read is not the model that produced the published numbers and
nothing else in the run means anything.

The 256-picture reading is kept beside the 2,048-picture one and costs nothing
extra: the picture draw permutes with a fixed seed and takes the first N, so
the first 256 of a 2,048 draw are exactly the published 256.

One thing the output will say and the paper has to repeat: the held-out group
has only 1,000 test pictures, so that set is read at 1,000 and not 2,048. That
is still four times the published count, but the two sets have different
ceilings and the tables must not imply otherwise.

```bash
python scripts/revision/stage1a_matched.py --streams both
python scripts/revision/stage1a_matched.py --streams soaked --draws 5
```

### `stage1a_hessian.py`: the largest Hessian eigenvalue

The paper reports the mean eigenvalue. The sharpness literature it sits beside
reports the largest one. This reports both on the same models, so the new
number can be read against the published one.

The largest one comes from power iteration, which never builds the Hessian:
differentiate the loss, take the dot product of the gradient with a direction,
differentiate again. That gives the Hessian times the direction for about the
cost of two backward passes.

If memory is tight, lower `--hvp-images`. The whole batch goes through one
graph that has to be differentiated twice, so that number is what decides
whether it fits.

```bash
python scripts/revision/stage1a_hessian.py
python scripts/revision/stage1a_hessian.py --hvp-images 32 --mean-repeats 0
```

### `stage2_stream.py`: the same soak on a network with no hypernetwork

This is the long one. It trains a full nine-group stream per seed before it
measures anything, because the published control run saved its readings and
not its weights.

Per seed it trains the stream, saves the trunk, soaks it on shuffled labels to
0, 1,000 and 2,000 steps, and at each stop measures learning ability directly
by training a discarded copy on an unseen group, five times over, and reads
the cheap indicators through both BatchNorm routes.

Two backbones. `resnet50` is the paper's own architecture, so it is the direct
control for the hypernetwork result. `vgg16_bn` has no residual connections,
so it says whether anything here depends on residual blocks.

```bash
python scripts/revision/stage2_stream.py --backbone resnet50 --seeds 0 1 2 3 4
python scripts/revision/stage2_stream.py --backbone vgg16_bn --seeds 0 1 2
```

Rough cost, from this project's own records of a nine-group stream at 1.4 to
2.3 hours on an A100: about 8 to 12 hours for the five ResNet50 seeds and 5 to
8 for the three VGG seeds, plus the probing.

### `run_all.sh`: all of it, then shut the pod down

Stage 1A first, because it finishes in an hour and its numbers are the gate on
the manuscript. The training jobs follow and use the GPU while you read them.

When the work ends the pod deletes itself. That happens whether every stage
succeeded, a stage failed, or something killed the script, because idle time
costs exactly what working time costs and a run that dies at 2am should not
bill until morning. The logs are uploaded to R2 first, under
`uncle/runs/revision/`, so a run that died leaves its traceback behind.

The one case it cannot cover is the machine being taken away underneath it.
Nothing can cover that.

```bash
bash scripts/revision/run_all.sh                      # run, then delete the pod
ON_FINISH=stop bash scripts/revision/run_all.sh       # keep the pod and its disk
ON_FINISH=keep bash scripts/revision/run_all.sh       # leave it running
ONLY=stage1a bash scripts/revision/run_all.sh
SEEDS="0 1" ONLY=stage2 bash scripts/revision/run_all.sh
```

`terminate`, the default, deletes the pod: no GPU bill and no storage bill.
`stop` ends the GPU bill but keeps the pod and its disk, so it still costs
something and you can start it again. Every result is in R2 either way.

If `RUNPOD_API_KEY` is missing the run still happens and the pod is left
alone, with a warning at the start and another at the end. A key that does not
work must never look like a pod that was cleaned up.

## Where the results land

| What | R2 key |
| --- | --- |
| Matched readings | `uncle/indicator_protocol/plasticity_loss_hypernet_v1/revision_matched_n2048.jsonl` |
| Largest eigenvalue | `uncle/curvature/plasticity_revised_v1/order_A/revision_top_eigenvalue.jsonl` |
| Plain network indicators | `uncle/noise_soak/plasticity_loss_plain_v1/<backbone>_soak_2000_indicators.jsonl` |
| Plain network probes | `uncle/noise_soak/plasticity_loss_plain_v1/<backbone>_soak_2000_probe.jsonl` |
| Plain network trunks | `uncle/checkpoints/plasticity_loss_plain_v1/<backbone>/order_A/seed_<n>/soaked_<point>.pt` |

The trunks are saved on purpose. The published control run did not save its
weights, which is the only reason Stage 2 has to train rather than load. With
these in R2, the next question about these models costs no training at all.

## Shared files

`common.py` holds what every script needs: the thread cap, the credentials,
the results file that survives a deleted pod, and the rank arithmetic.
`hyper.py` holds what the two hypernetwork scripts need: loading a stream
checkpoint and the two BatchNorm reading routes.

The measurement functions are lifted from notebooks 55, 60, 61 and 62 rather
than rewritten, so a revision number and a published number go through the
same arithmetic. `tests/test_revision.py` checks the parts that are arithmetic
rather than training.
