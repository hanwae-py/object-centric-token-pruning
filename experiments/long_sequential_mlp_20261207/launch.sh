#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if [[ $# != 2 || ! $2 =~ ^/tmp/long-seq-20261207\.[[:alnum:]]+$ ]]; then
    printf 'Usage: bash launch.sh {collect|train|evaluate} /tmp/long-seq-20261207.STAGE\n' >&2
    exit 2
fi
mode=$1
stage=$2
container=${CONTAINER:-openvla}
mkdir -p logs

run_gpu() {
    local gpu=$1 script=$2
    shift 2
    docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" \
        -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 "$container" python -u "$stage/$script" "$@"
}

run_partition() {
    local gpu=$1
    shift
    if [[ $mode == collect ]]; then
        run_gpu "$gpu" rollout.py collect --tasks "$@" --cases 12001 12002 12003 12004 22001 22002 \
            --gpu "$gpu" --stride 2 --output "$stage/data"
    else
        run_gpu "$gpu" rollout.py learned --tasks "$@" --gpu "$gpu" \
            --checkpoint "$stage/checkpoint/long_sequential_mlp.pt" --output "$stage/raw/gpu$gpu"
    fi
}

case "$mode" in
    collect|evaluate)
        for source in scorer.py rollout.py ../render_detector_pilot.py; do
            docker cp "$source" "$container:$stage/"
        done
        pids=()
        run_partition 2 0 1 2 > "logs/${mode}_gpu2.log" 2>&1 & pids+=("$!")
        run_partition 3 3 4 5 > "logs/${mode}_gpu3.log" 2>&1 & pids+=("$!")
        run_partition 4 6 7 > "logs/${mode}_gpu4.log" 2>&1 & pids+=("$!")
        run_partition 5 8 9 > "logs/${mode}_gpu5.log" 2>&1 & pids+=("$!")
        failed=0
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        if [[ $mode == evaluate ]]; then
            mkdir -p raw
            docker cp "$container:$stage/raw/." raw/
        fi
        exit "$failed"
        ;;
    train)
        for source in scorer.py train.py; do
            docker cp "$source" "$container:$stage/"
        done
        if [[ -d data ]] && ! docker exec "$container" test -d "$stage/data"; then
            docker exec "$container" mkdir -- "$stage/data"
            docker cp data/. "$container:$stage/data/"
        fi
        run_gpu 4 train.py --data "$stage/data" --output "$stage/checkpoint" \
            --train-seeds 12001 12002 12003 12004 --validation-seeds 22001 22002 \
            --epochs 20 > logs/train.log 2>&1
        mkdir -p checkpoint
        docker cp "$container:$stage/checkpoint/." checkpoint/
        ;;
    *)
        printf 'Unknown stage %s\n' "$mode" >&2
        exit 2
        ;;
esac
