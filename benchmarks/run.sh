#!/usr/bin/env bash
# Runs the programs of the target sharing_and_loops, and adds their results to one file.
#
#   benchmarks/run.sh <folder with the programs> <file for the results> [option for the programs]...
#
# These variables change how:
#
#   RANKS    numbers of ranks, "1 2 4" by default
#   LAUNCH   what comes before a number of ranks and a program, "mpirun --bind-to core -n" by default
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,/^set/{/^#/p}' "$0" >&2
  exit 2
fi
programs=$1 output=$2
shift 2
# Some builds of UCX otherwise print an error that means nothing. Only Open MPI reads this.
export OMPI_MCA_osc=${OMPI_MCA_osc:-^ucx}

read -ra launch <<<"${LAUNCH:-mpirun --bind-to core -n}"
part=$(mktemp "$output.XXXXXX")
trap 'rm -f "$part"' EXIT
for ranks in ${RANKS:-1 2 4}; do
  for program in sharing memory loops; do
    echo "$program on $ranks ranks" >&2
    "${launch[@]}" "$ranks" "$programs/$program" "--ranks=$ranks" "$@" </dev/null >"$part"
    # The names of the columns only once.
    if [ -s "$output" ]; then tail -n +2 "$part" >>"$output"; else cat "$part" >"$output"; fi
  done
done
