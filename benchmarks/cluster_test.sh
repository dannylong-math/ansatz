#!/usr/bin/env bash
# Runs cluster.sh with stand-ins for sbatch and srun, which run everything on this computer.
#
#   cluster_test.sh <folder with the programs of the target sharing_and_loops> <mpirun>
set -euo pipefail
programs=$(realpath "$1") mpirun=$2
cluster=$(dirname "$(realpath "$0")")/cluster.sh
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT

fail() {
  echo "failed: $1" >&2
  exit 1
}

# A step without its variables names each that is missing.
message=$(env -u ANSATZ_ACCOUNT ANSATZ_FOLDER="$folder" ANSATZ_MODULES="" ANSATZ_PARTITION=some \
  "$cluster" submit build 2>&1) && fail "submit without an account"
grep -q "set the variable ANSATZ_ACCOUNT first" <<<"$message" || fail "no name of what is missing"
grep -q "set the variable ANSATZ_PARTITION first" <<<"$message" && fail "a variable that is set"

mkdir -p "$folder/bin" "$folder/build"
ln -s "$programs" "$folder/build/benchmarks"
# Notes its options, and runs the job at once.
cat >"$folder/bin/sbatch" <<'END'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$ANSATZ_FOLDER/sbatch"
SLURM_JOB_ID=17 bash -c "${!#}"
END
# Takes the options up to --ntasks, and starts all ranks here.
cat >"$folder/bin/srun" <<'END'
#!/usr/bin/env bash
printf '%s ' "$@" >>"$ANSATZ_FOLDER/srun"
if [[ "$*" == */${FAILS:-nothing}" "* ]]; then exit 1; fi
while [ "$1" != --ntasks ]; do shift; done
shift
exec "$MPIRUN" -n "$@"
END
chmod +x "$folder/bin/sbatch" "$folder/bin/srun"

export PATH=$folder/bin:$PATH MPIRUN=$mpirun
export ANSATZ_FOLDER=$folder ANSATZ_MODULES="" ANSATZ_ACCOUNT=an-account ANSATZ_PARTITION=a-partition
export ANSATZ_RANKS_PER_NODE="2 1" ANSATZ_RUN_OPTIONS=--check
ANSATZ_HOURS=5 "$cluster" submit run 2

for option in --account=an-account --partition=a-partition --nodes=2 --exclusive --time=5:00:00; do
  grep -qx -- "$option" "$folder/sbatch" || fail "no $option for sbatch"
done
grep -q -- "--nodes=2 --ntasks-per-node=2 --ntasks 4 " "$folder/srun" || fail "wrong options for srun"

results=$folder/results/17-2-nodes.csv
[ "$(grep -c ^suitable_for_defaults "$results")" = 1 ] || fail "not one line with the names of the columns"
for benchmark in pass allocate resize exchange write loop; do
  for ranks in 4 2; do
    grep -q ",$ranks,$benchmark," "$results" || fail "no results of '$benchmark' on $ranks ranks"
  done
done
[ "$(cut -d, -f1 "$results" | sort -u | grep -c ^yes)" = 0 ] || fail "a check chooses defaults"
[ "$(awk -F, '{ print NF }' "$results" | sort -u)" = 17 ] || fail "a line without 17 columns"
[ ! -e "${results%.csv}.part.csv" ] || fail "a file for results that are not complete"
if grep -qF -e "$(uname -n)" -e "$(id -un)" "$results"; then fail "a name of the computer or the user"; fi

# If a program fails, no file looks complete, although there are results of the one before it.
rm "$results"
FAILS=memory "$cluster" submit run 2 2>/dev/null && fail "a run with a program that fails"
[ -s "${results%.csv}.part.csv" ] || fail "no results of the programs before that"
[ ! -e "$results" ] || fail "results of a run that failed"

ANSATZ_FOLDER="$folder/a space" "$cluster" submit build 2>/dev/null && fail "a folder with a space"
exit 0
