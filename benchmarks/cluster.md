# Benchmarks on a cluster

`cluster.sh` builds and runs the programs `sharing`, `memory` and `loops` on a cluster with Slurm. It needs no
administrator, and neither Clang nor Enzyme nor a recent CMake: it builds them in a folder of your choice.

> The scripts have not run on a cluster yet. All steps ran on one computer, with stand-ins for `sbatch` and
> `srun`, without modules, and with less optimization of the compiler to save time. Read the log of each job before you start the next one.

## Before you start

You need about 10 GB on a disk that all nodes see, and modules with

- GCC 7.4 or newer, which builds Clang. The benchmarks use the C++ library of Clang, not that of GCC,
- Python 3.8 or newer, if the system has none,
- an MPI library with MPI 3.0 or newer.

`module spider OpenMPI` lists what there is. Many clusters have all of it in one toolchain, such as `foss`.
Clone the repository to a disk that all nodes see as well, and set in its folder:

```bash
export ANSATZ_FOLDER=...     # an empty folder for everything that is built
export ANSATZ_MODULES="..."  # the modules, separated by spaces
export ANSATZ_ACCOUNT=...    # the account that Slurm charges
export ANSATZ_PARTITION=...  # a partition of nodes without GPUs
```

A step stops with the name of a variable if it is missing. `benchmarks/cluster.sh help` lists more of them.

## Steps

Wait for each job to end before the next step. The logs are in `$ANSATZ_FOLDER/logs`.

```bash
benchmarks/cluster.sh download          # on a login node, 230 MB
benchmarks/cluster.sh submit toolchain  # a job, up to 3 hours: Clang and Enzyme. Only once
benchmarks/cluster.sh configure         # on a login node, downloads a few libraries
benchmarks/cluster.sh submit build      # a job, some minutes
ANSATZ_RUN_OPTIONS=--short benchmarks/cluster.sh submit run 2  # a first try
benchmarks/cluster.sh submit run 2
benchmarks/cluster.sh submit run 3
benchmarks/cluster.sh submit run 4
```

- After an update of the repository, run `configure` and `submit build` again. Only `configure` uses the
  internet, `submit build` takes the libraries that are there.
- A job has a time limit of 1 hour, or 3 for `toolchain`. `ANSATZ_HOURS=2` changes it.
- If a job runs out of time, submit it again. The build goes on where it stopped.
- The programs only run on processors like the one they were built on. If the partition has several kinds,
  set `ANSATZ_CONSTRAINT` to the name of one. `sinfo -o "%20N %f"` lists the names.
- Each job takes whole nodes, as other programs would disturb the times. It runs once with a rank on every
  core, and once with a quarter of them. Ranks fill one processor after the other, so on a node with two,
  this quarter is all on one. `ANSATZ_RANKS_PER_NODE="56 28 2"` chooses others.
- `ANSATZ_RUN_OPTIONS=--large` adds fields that do not fit into the caches.
- `ANSATZ_RUN_OPTIONS=--sockets` also lets only the ranks on a socket share memory, in `sharing`. The MPI library has to
  support version 4 of the standard for it, which Open MPI 5 does not.
- If each rank believes that it is alone, the programs stop with "There should be ... ranks". Then `srun`
  and the MPI library do not know each other. Try another name from `srun --mpi=list`, such as `pmix`,
  and keep the other options, which decide where ranks run:
  `ANSATZ_SRUN="srun --mpi=pmix --cpu-bind=cores --distribution=block:block --ntasks-per-core=1"`.
- If Slurm does not accept `--ntasks-per-core`, set `ANSATZ_SRUN` without it.

## Results

Each job writes `$ANSATZ_FOLDER/results/<job>-<nodes>-nodes.csv`, with the columns that the
[README](../README.md#several-ranks) describes. A name that ends in `.part.csv` means that the job runs or
has failed. Files hold no names of users or computers, and several of them can be
put together. The first column is `yes`, as the scripts take a cluster to be like the computers of real runs,
but not with `--short`, which takes too few times.
Some advice for reading them:

- Compare medians, and trust a difference only if several jobs show it. The column `started` tells jobs
  apart, and `processor` should be the same in all lines.
- `shared_copy` and `in_place` share memory only within a node, and send messages between nodes. For
  `messages`, the MPI library itself also uses shared memory within a node.
- `in_place` looks up where each value is, in batches of cells that may read ghost values. On a
  laptop this makes a pass of order 1 take 10 to 15 % longer, and costs little with higher orders.
- `equal shares` against `cells to compute first on every 4th rank only` shows what `compute_while_waiting`
  gains, and what it can cost.
- `no neighbors first` is the rule of the library. `no ghosts first` would let more cells come first.
- `another rank is late in each pass` is where counters could be better than barriers.
