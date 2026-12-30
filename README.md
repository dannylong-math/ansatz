# ansatz

[![codecov](https://codecov.io/gh/dannylong-math/ansatz/graph/badge.svg)](https://codecov.io/gh/dannylong-math/ansatz)

A header-only C++23 library. It uses [Enzyme](https://enzyme.mit.edu) for automatic
differentiation, so it needs Clang and the Enzyme plugin.

## Quickstart

You need CMake 3.28 or newer, Ninja, Clang, and Enzyme 0.0.320 or newer, built for the same
major version of LLVM. [Homebrew](https://brew.sh) has a matching pair:

```bash
brew install cmake ninja llvm enzyme
export CXX="$(brew --prefix llvm)/bin/clang++"
export Enzyme_DIR="$(brew --prefix enzyme)/lib/cmake/Enzyme"

cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

To use ansatz in a CMake project, add it with `add_subdirectory` or `FetchContent`, and
link to `ansatz::ansatz`. That also loads the Enzyme plugin, so build with `-O1` or higher,
but not `-Os`, with which second derivatives do not compile. Without derivatives, link to
`ansatz::core` instead, which works in any build. The options for Enzyme apply to every
file of a target that links to `ansatz::ansatz` or `ansatz::derivatives`, or to `ansatz::eos` or
`ansatz::chem`, which need derivatives for the properties of gases and the rates of reactions.
Configure your project with the same two variables set.

MPI is optional. To run on many processes, install any library with MPI 3.0 or newer, set
`ANSATZ_MPI`, and link to `ansatz::core_mpi` as well.

alpaka 3 is optional too. To run loops through it, set `ANSATZ_ALPAKA`, and link to
`ansatz::core_alpaka` as well. CMake's search for C++20 modules fails on alpaka's headers, so
switch it off for each target that links to it:

```cmake
target_link_libraries(app PRIVATE ansatz::core_alpaka)
set_target_properties(app PROPERTIES CXX_SCAN_FOR_MODULES OFF)
```

`ANSATZ_ALPAKA` downloads the headers of alpaka 3.0.0. To use others, for example without a
network, set `FETCHCONTENT_SOURCE_DIR_ALPAKA` to the source code of alpaka or to the folder where
it is installed.

## Example

`examples/flow.cpp` simulates a vortex in a gas that flows through a periodic box, in 3D and with
explicit or implicit steps. Start a program of your own from it. It needs an optimized build:

```bash
cmake --preset release
cmake --build --preset release --target flow
build/release/examples/flow --help
build/release/examples/flow --method radau_slab
```

On several processes, with MPI:

```bash
cmake --preset release -DANSATZ_MPI=ON
cmake --build --preset release --target flow
export OMPI_MCA_osc=^ucx # some builds of Open MPI print harmless errors about OSC UCX without it
mpirun -n 4 build/release/examples/flow --sharing in_place
```

A program with MPI needs `mpirun -n 1` to run on one process, as it can hang on some computers when
started without it.

## Presets

| Preset | Build | Derivative tests | MPI | alpaka |
| --- | --- | --- | --- | --- |
| `debug` | `-O0`, assertions on | no | no | no |
| `release` | optimized, assertions off | yes | no | no |
| `checked` | `-O2`, assertions on | yes | yes | yes |
| `asan`, `analyze` | `-O0` or `-O1` with one kind of check | no | yes | yes |
| `coverage` | `-O0`, but `-O2` for derivative tests | yes | yes | yes |
| `tsan` | `-O1` with ThreadSanitizer | one | no | yes |
| `benchmarks` | optimized, only the programs in `benchmarks/` | no | no | yes |

Enzyme relies on the optimizer and can crash the compiler without it. Tests that use it are
therefore not even built in the other presets, except for one with threads in `tsan`, which is
compiled with `-O2`. The same holds for `examples/`.

The presets with MPI need it installed, on Ubuntu with `sudo apt install openmpi-bin
libopenmpi-dev`, and run some tests on up to 4 ranks. ThreadSanitizer looks for races between
threads. Ranks are processes with one thread each, so it would find nothing in those tests.

A full build of `release` takes many minutes. If [ccache](https://ccache.dev) is installed
(`sudo apt install ccache`), CMake uses it, and compiles only what changed, also after switching
branches or in a new build directory. `-DCMAKE_CXX_COMPILER_LAUNCHER=` turns it off.

## Settings

Set these when configuring, for example `cmake --preset debug -DANSATZ_LOCAL_INDEX_BITS=64`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ANSATZ_GLOBAL_INDEX_BITS` | 64 | Size of an index that is unique across all ranks, 32 or 64 |
| `ANSATZ_LOCAL_INDEX_BITS` | 32 | Size of an index within a rank or node, 32 or 64. Not larger than the global one |
| `ANSATZ_ALPAKA` | `OFF` | Provide `ansatz::core_alpaka`, which downloads alpaka |
| `ANSATZ_MPI` | `OFF` | Provide `ansatz::core_mpi`, for runs on several processes |
| `ANSATZ_LONG_TESTS` | `OFF` | Build the tests that take minutes, with the label `long`. Needs an optimized preset, such as `release`: `ctest --preset release -L long -V` |
| `ANSATZ_BENCHMARKS` | `OFF` | Build the benchmarks. Needs `ANSATZ_ALPAKA`, and downloads the libraries they compare with |

## Benchmarks

`benchmarks/` compares `core::Simd` with plain numbers and with the SIMD types of
[xsimd](https://github.com/xtensor-stack/xsimd), [Highway](https://github.com/google/highway),
[Eigen](https://libeigen.gitlab.io) and [alpaka](https://github.com/alpaka-group/alpaka). Only
these programs use the first three:

```bash
cmake --preset benchmarks
cmake --build --preset benchmarks
ctest --preset benchmarks                                # equal results, without timing
taskset -c 2 build/benchmarks/benchmarks/simd_O3_native  # on one core of Linux
```

`simd` compares the libraries. `reaction` shows what faster versions of `exp` and `log` would gain
in the rate of a chemical reaction and its derivatives. `temperature` solves for the temperatures of
many points, in batches of `core::Simd` and one after the other. A batch takes as many iterations as
its slowest lane, so the program also prints how many each point needs.

There is one program for each of `-O2` and `-O3`, with and without `-march=native`. It prints the
time for each value and the largest error. Other programs on the machine disturb the times, so run
it several times and compare the best ones.

### Several ranks

These programs measure what the settings of the library depend on. They are built only with `ANSATZ_MPI`:

| Program | Compares |
| --- | --- |
| `sharing` | Passes over a box in 3D with orders 1, 2 and 4: the ways to share memory, barriers and counters, and which cells come first. Also with ranks that have no cells to compute first, or that are late |
| `memory` | Allocating fields, changing their size, exchanging ghost values, and writing to memory for the first time, with the time to get and return the memory |
| `loops` | Loops and passes on alpaka and without it. alpaka uses one thread here, so expect no gain, only the cost of starting a loop |

```bash
cmake --preset benchmarks -DANSATZ_MPI=ON
cmake --build --preset benchmarks --target sharing_and_loops
benchmarks/run.sh build/benchmarks/benchmarks results.csv          # some minutes, on 1, 2 and 4 ranks
benchmarks/run.sh build/benchmarks/benchmarks quick.csv --short    # less than a minute
RANKS=8 benchmarks/run.sh build/benchmarks/benchmarks results.csv  # adds more ranks to the file
```

Each line of the file has the times of one variant in microseconds, those of the slowest rank: the best
one, the median, and one that three quarters of the rounds stay below. Lines of the same run have the
same time in the column `started`. `size` is the number of
nodes on each rank, or of numbers for `loop`. The first column says whether a default may be chosen
from the line. **On a laptop or desktop it says no**: these have one processor, few cores that are not
all alike, and other programs that run at the same time. Only `cluster.sh` below makes it say yes. It
also says no if there are more ranks than cores or if ranks are not bound to their own, as ranks then
wait for a core and not for each other.

[benchmarks/cluster.md](benchmarks/cluster.md) describes runs on a cluster with Slurm.

## Documentation

`website/` holds a site with the guides and the API reference, which
[varde](https://github.com/dannylong-math/varde) makes from the comments in the headers.
It needs Node.js 22.23.4 or newer, [Bun](https://bun.sh) 1.4.4 or newer, libclang, and the
headers of MPI; on Ubuntu 26.04: `sudo apt install clang-22 libclang1-22 libopenmpi-dev`. In `website/`:

```bash
./setup.sh       # once, and after a change to setup.sh or package-lock.json
npm run lint     # check the comments in the headers, as CI does
npm run dev      # show the site, and update it whenever a file is saved
npm run build    # write the site to dist/, and fail on links that lead nowhere
npm run preview  # show what the build wrote
```

`dev` and `preview` print the address to open, normally <http://localhost:4321/ansatz/>; Ctrl+C stops
them. Opening `dist/index.html` as a file does not work: its styles and links start with `/ansatz/`,
which only a server resolves.

Guides are in `website/src/content/docs/guides/`, one per namespace. The code they show comes
from `tests/guides/` or `examples/`, where it is compiled and run as a test.

## Reference data from KINSOL

The nonlinear solver is compared with [KINSOL](https://sundials.readthedocs.io/en/latest/kinsol)
in `tests/nonlin/`. The results of KINSOL are stored in the repository, so neither the build nor
the tests need it. After a change to the problems or the generator, this downloads a fixed
release, builds it in `build/kinsol/` and writes the results again:

```bash
cmake -P tools/kinsol/generate.cmake
```

## Known working versions

CI tests these on Ubuntu 26.04, and also the newest versions from Homebrew:

| Clang | Enzyme |
| --- | --- |
| 22.1 | 0.0.320 |

To install them without Homebrew, follow
[the steps CI uses](.github/actions/toolchain/action.yml): Clang from `apt`, and Enzyme
built from source.
