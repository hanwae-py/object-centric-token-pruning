#!/usr/bin/env bash
# Capped Long controls and ablations for the sequential scorer, same task-to-GPU split as the matched runs.
set -uo pipefail
cd -- "$(dirname -- "$0")"
stage=${STAGE:?set STAGE to the container stage directory used by launch.sh}
container=${CONTAINER:-openvla}
mkdir -p logs raw_ablations
for source in scorer.py rollout.py ../render_detector_pilot.py; do docker cp "$source" "$container:$stage/"; done
declare -A TASKS=([2]="0 1 2" [3]="3 4 5" [4]="6 7" [5]="8 9")
run() {  # gpu name flags...
    local gpu=$1 name=$2; shift 2
    local tasks=${TASKS[$gpu]}
    [[ $name == natural_order ]] && tasks=8
    [[ $name == natural_order && $gpu != 5 ]] && return 0
    docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
        "$container" python -u "$stage/rollout.py" learned "$@" --tasks $tasks --gpu "$gpu" \
        --checkpoint "$stage/checkpoint/long_sequential_mlp.pt" --output "$stage/raw_ablations/$name/gpu$gpu" \
        > "logs/ablation_${name}_gpu$gpu.log" 2>&1
    echo "$(date -Is) done $name gpu$gpu exit=$?" >> logs/ablations_progress.log
}
lane_a() { local g=$1; run $g random --selector random; run $g projected --selector projected; run $g oracle_progress --oracle-progress; }
lane_b() { local g=$1; run $g all_subgoals --selector all_subgoals; run $g center --selector center; run $g natural_order --natural-order; }
pids=()
for g in 2 3 4 5; do lane_a $g & pids+=("$!"); lane_b $g & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
docker cp "$container:$stage/raw_ablations/." raw_ablations/
echo "$(date -Is) all done" >> logs/ablations_progress.log
