#!/bin/bash -l
#SBATCH --job-name=ms2_frm
#SBATCH --partition=gpu-teaching-2h
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=ms2_%j.log
#SBATCH --signal=B:USR1@120

set -u

dataset=${1:-sudoku}
method=${2:-frm}
seed=${3:-0}
segment=${4:-1}
max_segments=${MS2_MAX_SEGMENTS:-10}
repo=${SLURM_SUBMIT_DIR:?Submit from the repository root}
container=${CONTAINER:-"$HOME/pml.sif"}
data_root=${DATA_ROOT:-"$HOME/frm_data"}
time_limit=${MS2_TIME_LIMIT:-02:00:00}

case "$dataset" in sudoku|maze_unique|zebra) ;; *) echo "Invalid dataset: $dataset" >&2; exit 2;; esac
case "$method" in flow|selfcond|frm) ;; *) echo "Invalid method: $method" >&2; exit 2;; esac
for number in "$seed" "$segment" "$max_segments"; do
    case "$number" in ''|*[!0-9]*) echo "Seed and segment limits must be integers" >&2; exit 2;; esac
done
if [ "$segment" -lt 1 ] || [ "$max_segments" -lt 1 ]; then
    echo "Segment limits must be positive" >&2
    exit 2
fi
cd "$repo" || exit 1
if [ ! -f MS2/train_apply.py ] || [ ! -f "$container" ] || [ ! -d "$data_root" ]; then
    echo "Missing repository files, container, or data cache; see MS2/README.md" >&2
    exit 1
fi
for split in train test; do
    case "$dataset" in sudoku) cache=sudoku_extreme ;; *) cache=$dataset ;; esac
    if [ ! -f "$data_root/$cache/$split.npz" ]; then
        echo "Missing $data_root/$cache/$split.npz; prepare data before submitting" >&2
        exit 1
    fi
done

family=frm
if [ "$method" = flow ]; then family=flow; fi
run_dir="$repo/MS2/runs/${dataset}_${family}_seed${seed}"
args=(--dataset "$dataset" --method "$method" --seed "$seed" --data-root "$data_root")
if [ -n "${MS2_MAX_STEPS:-}" ]; then
    run_dir="${run_dir}_smoke_${MS2_MAX_STEPS}"
    args+=(--max-steps "$MS2_MAX_STEPS")
fi
if [ -n "${MS2_N_TEST:-}" ]; then args+=(--n-test "$MS2_N_TEST"); fi
args+=(--run-dir "$run_dir")

progress() {
    if [ -d "$run_dir" ]; then
        find "$run_dir" -type f \( -name 'step_*.pt' -o -name final.pt \) -print | sort
    fi
}
before=$(progress)
timed_out=0
child=
on_timeout() {
    timed_out=1
    if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || true; fi
}
trap on_timeout USR1

echo "Segment $segment/$max_segments: $dataset $method seed $seed"
apptainer exec --nv --bind "$repo:$repo" --bind "$data_root:$data_root" \
    "$container" python -m MS2.train_apply "${args[@]}" &
child=$!
wait "$child"
status=$?
if [ "$timed_out" -eq 1 ]; then
    wait "$child" 2>/dev/null || true
    after=$(progress)
    if [ "$before" = "$after" ]; then
        echo "No new checkpoint this segment; not resubmitting." >&2
        exit 1
    fi
    if [ "$segment" -ge "$max_segments" ]; then
        echo "Reached MS2_MAX_SEGMENTS=$max_segments; resume manually if needed." >&2
        exit 1
    fi
    echo "Time limit approaching; resubmitting after new checkpoint."
    sbatch --partition="${SLURM_JOB_PARTITION:?}" --time="$time_limit" \
        "$repo/MS2/run_train.sbatch" "$dataset" "$method" "$seed" "$((segment + 1))"
    exit $?
fi
exit "$status"
