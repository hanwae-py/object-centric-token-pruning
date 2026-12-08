#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TZ=Asia/Seoul
container=${CONTAINER:-openvla}
base=${OFT_BASE:-/workspace/openvla_oft}
focus=..
final="$focus/libero_final_5methods_20261201"
agent="$focus/agent_part_mlp_20261201"
partition_file="$final/partitions.tsv"

exec 9>queue.lock
flock -n 9 || exit 1
trap 'printf "interrupted or failed\n" > status.txt' ERR
printf 'verifying comparison\n' > status.txt
python3 summarize_evidence.py --gate
stage=$(docker exec "$container" mktemp -d /tmp/libero-reviewer-v2.XXXXXXXX)
printf '%s\n' "$stage" > container_stage.txt
for path in reviewer_eval.py "$agent/generate.py" "$agent/selector.py" "$agent/checkpoint/agent_part_mlp.pt" \
    "$focus/render_detector_pilot.py" "$focus/1temp/goal3_agent_part_gt/render_goal3_part_gt.py" \
    "$agent/model.py"; do
    docker cp "$path" "$container:$stage/"
done
{
    date -Is
    docker inspect --format '{{.Id}} {{.Image}}' "$container"
    nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv
    docker exec "$container" sha256sum "$base/pruning/lib/adp_gate.py" "$base/pruning/prune_mlp.pt" \
        "$base/pruning/wrist_mlp.pt" "$stage/agent_part_mlp.pt" "$stage/reviewer_eval.py"
    cat "$partition_file"
} > runtime.txt

run_partition() {
    local method=$1 label=$2 gpu=$3 suite=$4 tasks=$5
    local folder="raw/$method/$label" remote="$stage/$method/$label" log="logs/$method/$label.log"
    local attempt pid code memory scratch
    mkdir -p "$folder" "logs/$method"
    scratch=$(mktemp -d) || return
    for attempt in 1 2; do
        if python3 summarize_evidence.py --partition "$method" "$folder" "$tasks" "$gpu" "$suite"; then
            rm -rf -- "$scratch"
            printf '0\n' > "logs/$method/$label.exit"
            return 0
        fi
        memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return
        while (( memory < 28000 )); do
            printf '%s GPU %s waiting for memory (%s MiB free)\n' "$(date -Is)" "$gpu" "$memory"
            sleep 45
            memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return
        done
        printf '%s %s GPU %s %s tasks %s attempt %s\n' "$(date -Is)" "$method" "$gpu" "$suite" "$tasks" "$attempt"
        docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" \
            -e MUJOCO_GL=egl -e TF_CPP_MIN_LOG_LEVEL=3 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
            "$container" python -u "$stage/reviewer_eval.py" --method "$method" --gpu "$gpu" --suite "$suite" \
            --tasks "$tasks" --out "$remote" --goal-agent "$stage/agent_part_mlp.pt" >> "$log" 2>&1 &
        pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            save_partition "$remote" "$folder" "$scratch"
            sleep 15
        done
        code=0
        wait "$pid" || code=$?
        save_partition "$remote" "$folder" "$scratch"
        printf '%s child exit %s\n' "$(date -Is)" "$code" >> "$log"
    done
    rm -rf -- "$scratch"
    code=0
    python3 summarize_evidence.py --partition "$method" "$folder" "$tasks" "$gpu" "$suite" || code=1
    printf '%s\n' "$code" > "logs/$method/$label.exit"
    return "$code"
}

save_partition() {
    local remote=$1 destination=$2 scratch=$3 file name
    docker cp "$container:$remote/." "$scratch/" 2>/dev/null || return 0
    for file in "$scratch"/task_*.json "$scratch"/latency.json; do
        [[ -f "$file" ]] || continue
        name=${file##*/}
        [[ -f "$destination/$name" ]] && continue
        cp "$file" "$destination/$name.tmp" && mv -- "$destination/$name.tmp" "$destination/$name"
    done
    return 0
}

worker() {
    local owner=$1 method label gpu suite tasks bad=0
    for method in agent_only_adp agent_only_ours shared_agent_adp shared_agent_ours random center objects hand target goal without_route full scorer_audit; do
        while IFS=$'\t' read -r label gpu suite tasks; do
            [[ "$gpu" == "$owner" ]] || continue
            run_partition "$method" "$label" "$gpu" "$suite" "$tasks" || bad=1
        done < "$partition_file"
    done
    return "$bad"
}

printf 'running reviewer controls\n' > status.txt
pids=()
for gpu in 3 4 5; do
    worker "$gpu" &
    pids+=("$!")
done
(
    failed=0
    for suite in spatial object goal; do
        run_partition latency "gpu2_$suite" 2 "$suite" "0,3,7" || failed=1
    done
    worker 2 || failed=1
    exit "$failed"
) &
pids+=("$!")
while :; do
    active=0
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then active=1; fi
    done
    python3 summarize_evidence.py || true
    (( active )) || break
    sleep 30
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
python3 summarize_evidence.py
if (( failed )); then
    printf 'reviewer controls incomplete; inspect logs\n' > status.txt
else
    printf 'reviewer controls complete\n' > status.txt
fi
if [[ -f build_package.py ]]; then
    python3 build_package.py
fi
date -Is > finished.txt
