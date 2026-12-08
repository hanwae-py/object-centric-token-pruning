#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TZ=Asia/Seoul
container=${CONTAINER:-openvla}
stage=$(cat container_stage.txt)
exec 9>launch.lock
flock -n 9 || { echo 'Training launcher already active.' >&2; exit 1; }
trap 'printf "failed\n" > status.txt' ERR
[[ $(cat status.txt 2>/dev/null || true) != complete ]] || exit 0
date -Is > started.txt

docker cp generate.py "$container:$stage/"
docker cp train.py "$container:$stage/"
docker cp selector.py "$container:$stage/"
docker cp model.py "$container:$stage/"
mkdir -p data checkpoint

run_gpu() {
    local gpu=$1 entry=$2
    shift 2
    docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" \
        -e MUJOCO_GL=egl -e TF_CPP_MIN_LOG_LEVEL=3 -e OMP_NUM_THREADS=6 -e MKL_NUM_THREADS=6 \
        "$container" python -u "$stage/$entry" "$@"
}

printf 'generating labels\n' > status.txt
pids=()
run_gpu 2 generate.py --jobs spatial:0:6 --output "$stage/data" > generate_gpu2.log 2>&1 & pids+=("$!")
run_gpu 3 generate.py --jobs goal:0:6 --output "$stage/data" > generate_gpu3.log 2>&1 & pids+=("$!")
run_gpu 4 generate.py --jobs object:0:5 spatial:7:9 --output "$stage/data" > generate_gpu4.log 2>&1 & pids+=("$!")
run_gpu 5 generate.py --jobs object:6:9 goal:7:9 --output "$stage/data" > generate_gpu5.log 2>&1 & pids+=("$!")
errors=0
for pid in "${pids[@]}"; do wait "$pid" || errors=1; done
docker cp "$container:$stage/data/." data/
if (( errors )); then
    printf 'label generation incomplete\n' > status.txt
    exit 1
fi

printf 'training\n' > status.txt
run_gpu 4 train.py --data "$stage/data" --output "$stage/checkpoint" --epochs 30 > train.log 2>&1
docker cp "$container:$stage/checkpoint/." checkpoint/
[[ -s checkpoint/agent_part_mlp.pt && -s checkpoint/training_metrics.json ]]
date -Is > finished.txt
printf 'complete\n' > status.txt
