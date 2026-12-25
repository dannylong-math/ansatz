# ansatz

[![codecov](https://codecov.io/gh/dannylong-math/ansatz/graph/badge.svg)](https://codecov.io/gh/dannylong-math/ansatz)

A header-only C++23 library. It uses [Enzyme](https://enzyme.mit.edu) for automatic
differentiation, so it needs Clang and the Enzyme plugin.

## Quickstart

You need CMake 3.28 or newer, Ninja, Clang, and an Enzyme built for the same major
version of LLVM. [Homebrew](https://brew.sh) has a matching pair:

```bash
brew install cmake ninja llvm enzyme
export CXX="$(brew --prefix llvm)/bin/clang++"
export Enzyme_DIR="$(brew --prefix enzyme)/lib/cmake/Enzyme"

cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

To use ansatz in a CMake project, add it with `add_subdirectory` or `FetchContent`, and
link to `ansatz::ansatz`. That also loads the Enzyme plugin. Configure your project with
the same two variables set.

## Presets

| Preset | Build | Derivative tests |
| --- | --- | --- |
| `debug` | `-O0`, assertions on | no |
| `release` | optimized, assertions off | yes |
| `checked` | `-O2`, assertions on | yes |
| `asan`, `tsan`, `coverage`, `analyze` | `-O0` or `-O1` with one kind of check | no |

Enzyme relies on the optimizer and can crash the compiler without it. Tests that use it are
therefore not even built in the other presets.

## Settings

Set these when configuring, for example `cmake --preset debug -DANSATZ_LOCAL_INDEX_BITS=64`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ANSATZ_GLOBAL_INDEX_BITS` | 64 | Size of an index that is unique across all ranks, 32 or 64 |
| `ANSATZ_LOCAL_INDEX_BITS` | 32 | Size of an index within a rank or node, 32 or 64. Not larger than the global one |

## Documentation

`website/` holds a site with the guides and the API reference, which
[varde](https://github.com/dannylong-math/varde) makes from the comments in the headers.
It needs Node.js 22.23.4 or newer, [Bun](https://bun.sh) 1.4.4 or newer, and libclang; on
Ubuntu 26.04: `sudo apt install clang-22 libclang1-22`. In `website/`:

```bash
./setup.sh       # once, and after a change to setup.sh or package-lock.json
npm run lint     # check the comments in the headers, as CI does
npm run dev      # show the site, and update it whenever a file is saved
npm run build    # write the site to dist/, and fail on links that lead nowhere
```

Guides are in `website/src/content/docs/guides/`, one per namespace. The code they show comes
from `tests/guides/`, where it is compiled and run as a test.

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
