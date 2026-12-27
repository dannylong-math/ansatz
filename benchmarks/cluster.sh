#!/usr/bin/env bash
# Builds and runs the benchmarks of sharing and loops on a cluster with Slurm. See cluster.md.
set -euo pipefail

usage() {
  cat >&2 <<'END'
Use cluster.sh <step>. The steps, in this order:

  download          on a login node: source code of the compiler
  submit toolchain  a job on one node: builds the compiler
  configure         on a login node: downloads the libraries that the benchmarks use
  submit build      a job on one node: builds the benchmarks for its processor
  submit run N      a job on N nodes: runs them

Set these variables first:

  ANSATZ_FOLDER     folder for everything that is built, on a disk that all nodes see
  ANSATZ_MODULES    modules with GCC, Python 3.8 or newer and an MPI library, or "" for none
  ANSATZ_ACCOUNT    account that Slurm charges    (only for submit)
  ANSATZ_PARTITION  partition of the jobs         (only for submit)

These have defaults:

  ANSATZ_JOBS             how many files to compile at once: all cores of the node
  ANSATZ_CONSTRAINT       kind of node to ask Slurm for: any
  ANSATZ_HOURS            time limit of a job: 3 for "toolchain", otherwise 1
  ANSATZ_RANKS_PER_NODE   list for "run": all cores, and a quarter of them
  ANSATZ_SRUN             how "run" starts ranks:
                          srun --cpu-bind=cores --distribution=block:block --ntasks-per-core=1
  ANSATZ_RUN_OPTIONS      options for the programs, such as --short or --large
END
  exit 2
}

need() { # need <variable>...   it may be empty, but has to be set
  local name missing=0
  for name in "$@"; do
    [ -n "${!name+set}" ] || { echo "cluster.sh: set the variable $name first" >&2; missing=1; }
  done
  [ "$missing" = 0 ] || usage
}

[ $# -ge 1 ] && [ "$1" != help ] || usage
need ANSATZ_FOLDER ANSATZ_MODULES
[ -n "$ANSATZ_FOLDER" ] || { echo "cluster.sh: ANSATZ_FOLDER is empty" >&2; usage; }
mkdir -p "$ANSATZ_FOLDER"
folder=$(realpath "$ANSATZ_FOLDER")
if [[ $folder == *[[:space:]]* ]]; then
  echo "cluster.sh: there is a space in ANSATZ_FOLDER, which some of the builds cannot take" >&2
  exit 2
fi
script=$(realpath "$0")
repository=$(dirname "$(dirname "$script")")
toolchain=$folder/toolchain
export PATH=$folder/cmake/bin:$folder/ninja:$PATH

if [ -n "$ANSATZ_MODULES" ]; then
  set +eu # the profile and the function `module` are not written for these
  if ! type module >/dev/null 2>&1; then source /etc/profile; fi
  set -e
  module purge
  read -ra modules <<<"$ANSATZ_MODULES"
  module load "${modules[@]}"
  set -u
fi

cores=$(lscpu --parse=core,socket | grep -v '^#' | sort -u | wc -l)
jobs=${ANSATZ_JOBS:-$cores}

download_file() { # download_file <name> <SHA-256> <URL>
  if [ ! -e "$folder/download/$1" ]; then
    curl --fail --location --silent --show-error --retry 3 --output "$folder/download/$1.part" "$3"
    mv "$folder/download/$1.part" "$folder/download/$1"
  fi
  if ! echo "$2  $folder/download/$1" | sha256sum --check --quiet; then
    echo "cluster.sh: not the right file, delete it and try again: $folder/download/$1" >&2
    exit 1
  fi
}

unpack() { # unpack <archive> <folder>
  rm -rf "${folder:?}/$2"
  mkdir -p "$folder/$2"
  tar -xf "$folder/download/$1" -C "$folder/$2" --strip-components=1
}

download() {
  mkdir -p "$folder/download"
  download_file cmake.tar.gz 5bb505d5e0cca0480a330f7f27ccf52c2b8b5214c5bba97df08899f5ef650c23 \
    https://github.com/Kitware/CMake/releases/download/v4.2.3/cmake-4.2.3-linux-x86_64.tar.gz
  download_file ninja.zip 0830252db77884957a1a4b87b05a1e2d9b5f658b8367f82999a941884cbe0238 \
    https://github.com/ninja-build/ninja/releases/download/v1.13.1/ninja-linux.zip
  download_file llvm.tar.xz 62f2f13ff25b1bb28ea507888e858212d19aafb65e8e72b4a65ee0629ec4ae0c \
    https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.2/llvm-project-22.1.2.src.tar.xz
  download_file enzyme.tar.gz eb7f416d80963fce84af9c06118ec04d1eb69a7c758fb4b2df3c6070a09f7ba6 \
    https://github.com/EnzymeAD/Enzyme/archive/refs/tags/v0.0.320.tar.gz
  unpack cmake.tar.gz cmake
  mkdir -p "$folder/ninja"
  python3 -m zipfile -e "$folder/download/ninja.zip" "$folder/ninja"
  chmod +x "$folder/ninja/ninja"
}

# Clang only looks for the files of GCC in the folders of the system, and not in those of a module.
point_to_gcc() { # point_to_gcc <folder with Clang> [option for clang++]...
  local gcc
  gcc=--gcc-install-dir=$(dirname "$(gcc -print-libgcc-file-name)")
  mkdir -p "$1"
  echo "$gcc" >"$1/clang.cfg"
  printf '%s\n' "$gcc" "${@:2}" >"$1/clang++.cfg"
}

# Clang with its own C++ library, so that the age of GCC does not matter. GCC builds Clang and
# Enzyme, which have to use the same C++ library as each other.
build_toolchain() {
  unpack llvm.tar.xz llvm-source
  unpack enzyme.tar.gz enzyme-source
  cmake -S "$folder/llvm-source/llvm" -B "$folder/llvm-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$toolchain" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DLLVM_ENABLE_PROJECTS=clang -DLLVM_ENABLE_RUNTIMES="libunwind;libcxxabi;libcxx" \
    -DLLVM_TARGETS_TO_BUILD=Native -DLLVM_LINK_LLVM_DYLIB=ON -DLLVM_PARALLEL_LINK_JOBS=2 \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLIBCXX_INCLUDE_BENCHMARKS=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF
  point_to_gcc "$folder/llvm-build/bin" # this Clang builds the C++ library
  cmake --build "$folder/llvm-build" --parallel "$jobs" --target install
  local library
  library=$(dirname "$(find "$toolchain/lib" -name libc++.so.1 -print -quit)")
  point_to_gcc "$toolchain/bin" -stdlib=libc++ "-Wl,-rpath,$library"

  cmake -S "$folder/enzyme-source/enzyme" -B "$folder/enzyme-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$toolchain" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DLLVM_DIR="$toolchain/lib/cmake/llvm" -DClang_DIR="$toolchain/lib/cmake/clang"
  cmake --build "$folder/enzyme-build" --parallel "$jobs" --target install
  "$toolchain/bin/clang++" --version
}

configure() {
  cmake -S "$repository" -B "$folder/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$toolchain/bin/clang++" \
    -DEnzyme_DIR="$toolchain/lib/cmake/Enzyme" \
    -DANSATZ_BENCHMARKS=ON -DANSATZ_ALPAKA=ON -DANSATZ_MPI=ON \
    -DFETCHCONTENT_FULLY_DISCONNECTED=OFF
}

build() {
  # Uses the libraries that are there, as compute nodes may have no internet.
  cmake -DFETCHCONTENT_FULLY_DISCONNECTED=ON "$folder/build"
  cmake --build "$folder/build" --parallel "$jobs" --target sharing_and_loops
}

run() {
  local nodes=${1:?use: cluster.sh run <nodes>} ranks_per_node
  local srun=${ANSATZ_SRUN:-srun --cpu-bind=cores --distribution=block:block --ntasks-per-core=1}
  local -a options
  read -ra options <<<"${ANSATZ_RUN_OPTIONS:-}"
  local name=$folder/results/${SLURM_JOB_ID:-no-job-$(date -u +%Y%m%d-%H%M%S)}-$nodes-nodes
  mkdir -p "$folder/results"
  rm -f "$name.part.csv" # of the same job, if Slurm started it again
  for ranks_per_node in ${ANSATZ_RANKS_PER_NODE:-$cores $((cores / 4 > 0 ? cores / 4 : 1))}; do
    RANKS=$((nodes * ranks_per_node)) \
      LAUNCH="$srun --nodes=$nodes --ntasks-per-node=$ranks_per_node --ntasks" \
      "$repository/benchmarks/run.sh" "$folder/build/benchmarks" "$name.part.csv" --for-defaults "${options[@]}"
  done
  mv "$name.part.csv" "$name.csv"
  echo "Results: $name.csv"
}

submit() { # submit <step> [nodes]
  need ANSATZ_ACCOUNT ANSATZ_PARTITION
  local step=${1:-} nodes=1 hours=1
  case $step in
    toolchain) hours=3 ;;
    build) ;;
    run) nodes=${2:?use: cluster.sh submit run <nodes>} ;;
    *) usage ;;
  esac
  mkdir -p "$folder/logs"
  # All of each node, as other programs would disturb the times. The job gets the variables above.
  sbatch --account="$ANSATZ_ACCOUNT" --partition="$ANSATZ_PARTITION" --job-name="ansatz-$step" \
    --nodes="$nodes" --exclusive --mem=0 --time="${ANSATZ_HOURS:-$hours}:00:00" --export=ALL \
    --output="$folder/logs/$step-%j.log" ${ANSATZ_CONSTRAINT:+--constraint="$ANSATZ_CONSTRAINT"} \
    --wrap "$(printf '%q %q %q' "$script" "$step" "$nodes")"
}

case $1 in
  download) download ;;
  toolchain) build_toolchain ;;
  configure) configure ;;
  build) build ;;
  run) run "${2:-}" ;;
  submit) submit "${2:-}" "${3:-}" ;;
  *) usage ;;
esac
