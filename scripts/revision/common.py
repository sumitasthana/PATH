"""Shared pieces for the paper revision runs.

Every script in this folder imports from here, so a Stage 1A number and a
Stage 2 number go through the same arithmetic, and it is the same arithmetic
the published notebooks used. The measurement functions are lifted from
notebooks 55, 60, 61 and 62 rather than rewritten, so nothing silently
changes meaning between the published tables and the revision tables.

Nothing here runs on import except the path search. Each script calls
`setup()` once, near the top, and gets back the settings it needs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    """The checkout this file lives in.

    Found by walking up from this file until the ten-group class split shows
    up, which is the one file only this project has. Walking up beats a
    hardcoded path because a pod clones the repository wherever it likes.
    """
    here = Path(__file__).resolve()
    for folder in [here.parent, *here.parents]:
        if (folder / "uncle/task_partition_10x20.json").exists():
            return folder
    raise FileNotFoundError(
        "Run this from a checkout that has uncle/task_partition_10x20.json.")


REPO = repo_root()
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def allowed_cores() -> int:
    """How many cores this machine may actually use, not how many it can see.

    A rented pod is shown every core on the host while it rents a fraction of
    them. PyTorch sizes its thread pool from what it can see, so on a 128-core
    host that rents 13 cores it starts 128 threads and spends most of its time
    switching between them. Measured on an L40S pod: 56 images a second
    decoded with the default pool, 2,057 with the pool capped at the real
    number.

    Three places to look, because different hosts write the limit in different
    files and a missing file is silent. The first is the current cgroup
    layout, the second is the older one, and the third is the set of cores
    this process is pinned to.
    """
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def data_home() -> Path:
    """Where the images and downloads go.

    Network storage on a pod reads at about 15 images a second, which turns a
    reading job into a waiting job. The runner picks a local disk and passes
    it down in DATA_DISK. Without it, the checkout is used.
    """
    chosen = os.environ.get("DATA_DISK")
    return Path(chosen) if chosen else REPO


def setup(*, quiet: bool = False):
    """Import torch, cap the thread pool, pin the matrix algorithms.

    Returns the device, the GPU name and the git revision. Every results row
    carries the last two, so a number can be traced back to the code and the
    machine that made it.

    The three backend flags matter. Left off, the library picks a different
    matrix algorithm from one call to the next, which would put spread into
    numbers that are supposed to be a property of the model.
    """
    import torch

    cores = int(os.environ.get("THREADS") or 0) or min(allowed_cores(), 16)
    torch.set_num_threads(cores)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    try:
        head = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        head = "unknown"
    if not quiet:
        print(f"Repository : {REPO}")
        print(f"Revision   : {head}")
        print(f"PyTorch    : {torch.__version__}")
        print(f"Device     : {gpu}")
        print(f"CPU        : {cores} threads of {os.cpu_count()} visible cores")
        print(f"Scratch    : {data_home()}")
        if device == "cpu":
            print("WARNING: no GPU found. These scripts want one.")
    return device, gpu, head


def secret(name: str):
    """One credential, from the environment or the checkout's .env file.

    The environment comes first so that one way of supplying these works on a
    pod, in a container and on a laptop. A missing one has to stop the script
    here rather than at the first upload, hours in.

    Runpod's account-level secrets arrive under a prefix: a secret named
    R2_ENDPOINT is handed to the container as RUNPOD_SECRET_R2_ENDPOINT. Both
    spellings are looked for, so a pod set up either way works and nobody has
    to find that out from a failed run.
    """
    for key in (name, f"RUNPOD_SECRET_{name}"):
        value = os.environ.get(key)
        if value:
            return value
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(name + "="):
                return line.partition("=")[2].strip().strip('"').strip("'")
    return None


def connect(bucket: str):
    """The R2 bucket every result and checkpoint lives in."""
    from uncle.storage import R2Store

    needed = ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    missing = [name for name in needed if not secret(name)]
    if missing:
        raise RuntimeError(
            "Missing credentials: " + ", ".join(missing) +
            ". Put them in the environment or in the checkout's .env file.")
    return R2Store.connect(secret("R2_ENDPOINT"), bucket,
                           secret("R2_ACCESS_KEY_ID"),
                           secret("R2_SECRET_ACCESS_KEY"))


class Results:
    """A results file that survives the pod being deleted.

    Rows are kept in memory, written to a local file after every addition, and
    pushed to R2 on the same schedule. A run that dies reads its own file back
    and skips whatever it already finished, so the expensive part, which is
    downloading half-gigabyte checkpoints, never happens twice.

    `identity` turns a row into whatever makes it unique. Two rows with the
    same identity are the same measurement, and the second one is skipped.
    """

    def __init__(self, store, key, local, identity, *, every=1):
        self.store, self.key = store, key
        self.local = Path(local)
        self.identity, self.every = identity, every
        self.rows = []
        self.pending = 0
        if store is not None and store.info(key) is not None:
            downloaded = store.download(key, self.local.parent)
            for line in Path(downloaded).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    self.rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A run killed mid-upload can leave half a last line. One
                    # unreadable line at the end is expected: it is dropped,
                    # and the measurement it belonged to simply runs again.
                    print("Skipped one unreadable line at the end of the saved file.")
            print(f"Resuming: {len(self.rows)} rows already saved under {key}")
        elif store is not None:
            print(f"Starting fresh: nothing saved under {key} yet.")
        self.done = {identity(row) for row in self.rows}

    def has(self, *parts) -> bool:
        """Is this measurement already in the file?"""
        return tuple(parts) in self.done

    def add(self, rows):
        """Keep these rows and save. Call once per unit of work, not per row."""
        for row in rows:
            self.rows.append(row)
            self.done.add(self.identity(row))
        self.pending += 1
        if self.pending >= self.every:
            self.flush()

    def flush(self):
        self.local.parent.mkdir(parents=True, exist_ok=True)
        self.local.write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        if self.store is not None:
            self.store.upload(self.local, self.key, overwrite=True)
        self.pending = 0


# --- the measurements ------------------------------------------------------
# These are notebook 61's, unchanged, so a revision number and a published
# number go through the same arithmetic.


def rank_pair(matrix, centre):
    """Effective rank and srank of one feature matrix.

    `matrix` has one row per picture and one column per feature. Setting
    `centre` to True subtracts the average row first, which removes what every
    picture has in common and leaves only how the pictures differ.

    Effective rank is the exponential of the entropy of the normalised
    singular values, from Roy and Vetterli 2007. srank counts how many
    singular values are needed to reach 99 percent of their total, from Kumar
    et al. 2021.

    A soaked generator can grow far enough that the network it writes
    overflows and the matrix comes back holding infinities. The decomposition
    raises on such a matrix, so it is checked first and reported as
    not-a-number instead.
    """
    import torch
    from uncle.plasticity_indicators import SRANK_DELTA

    if not bool(torch.isfinite(matrix).all()):
        return float("nan"), float("nan")
    work = matrix.double()
    if centre:
        work = work - work.mean(dim=0, keepdim=True)
    values = torch.linalg.svdvals(work)
    total = values.sum()
    if total <= 0:
        return float("nan"), 0
    weights = values / total
    weights = weights[weights > 0]
    effective = float(torch.exp(-(weights * weights.log()).sum()).item())
    shares = torch.cumsum(values, 0) / total
    return effective, int((shares < 1 - SRANK_DELTA).sum().item()) + 1


def mean_share(matrix):
    """How much of the matrix is the one row every picture shares.

    Take the average row, measure its length, and compare it to the length of
    the whole matrix. The square root of the number of rows is there because
    the whole matrix stacks that many rows. The result runs from 0 to 1. Near
    1 means every picture gives almost the same features, which by itself
    drives the uncentred effective rank towards 1 whatever else the model
    does.
    """
    import torch

    if not bool(torch.isfinite(matrix).all()):
        return float("nan")
    work = matrix.double()
    norm = float(work.norm())
    if norm <= 0:
        return float("nan")
    return float(work.mean(dim=0).norm() * (work.shape[0] ** 0.5) / norm)


def spread(values):
    """Mean, standard deviation and standard error of a list of readings.

    This is the noise floor arithmetic. The standard error is what a change in
    a single reading has to clear before it means anything, and it is the
    number Stage 1A's error bars report. Readings that came back as
    not-a-number are dropped, and the count that survived is returned, so a
    floor built from two usable draws cannot be mistaken for one built from
    five.
    """
    clean = [value for value in values if value == value]
    count = len(clean)
    if count == 0:
        return {"mean": float("nan"), "sd": float("nan"),
                "se": float("nan"), "n": 0}
    mean = sum(clean) / count
    if count == 1:
        return {"mean": mean, "sd": 0.0, "se": 0.0, "n": 1}
    variance = sum((value - mean) ** 2 for value in clean) / (count - 1)
    sd = variance ** 0.5
    return {"mean": mean, "sd": sd, "se": sd / (count ** 0.5), "n": count}


def rule(title=None, width=100):
    """A heading line, so a long log can be skimmed."""
    if title:
        print("=" * width)
        print(title.center(width))
        print("=" * width)
    else:
        print("-" * width)
