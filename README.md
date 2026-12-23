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

## Known working versions

CI tests these on Ubuntu 26.04, and also the newest versions from Homebrew:

| Clang | Enzyme |
| --- | --- |
| 22.1 | 0.0.320 |

To install them without Homebrew, follow
[the steps CI uses](.github/actions/toolchain/action.yml): Clang from `apt`, and Enzyme
built from source.
