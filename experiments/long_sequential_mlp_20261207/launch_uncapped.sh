#!/usr/bin/env bash
# Evaluate the frozen sequential Long scorer with the uncapped ADP gate (same task-to-GPU split as capped).
set -euo pipefail
cd -- "$(dirname -- "$0")"
stage=${STAGE:?set STAGE to the container stage directory used by launch.sh}
container=${CONTAINER:-openvla}
mkdir -p logs raw_uncapped
for source in scorer.py rollout.py ../render_detector_pilot.py; do docker cp "$source" "$container:$stage/"; done
run() {
    local gpu=$1; shift
    docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
        "$container" python -u "$stage/rollout.py" learned --uncapped --tasks "$@" --gpu "$gpu" \
        --checkpoint "$stage/checkpoint/long_sequential_mlp.pt" --output "$stage/raw_uncapped/gpu$gpu" \
        > "logs/evaluate_uncapped_gpu$gpu.log" 2>&1
}
pids=()
run 2 0 1 2 & pids+=("$!")
run 3 3 4 5 & pids+=("$!")
run 4 6 7 & pids+=("$!")
run 5 8 9 & pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
docker cp "$container:$stage/raw_uncapped/." raw_uncapped/
exit "$failed"
