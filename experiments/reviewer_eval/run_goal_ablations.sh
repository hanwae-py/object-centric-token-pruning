#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TZ=Asia/Seoul
container=${CONTAINER:-openvla}
focus=..
final="$focus/libero_final_5methods_20261201"
agent="$focus/agent_part_mlp_20261201"
partition_file="$final/partitions.tsv"

stage=$(docker exec "$container" mktemp -d /tmp/libero-hybrid-ablation.XXXXXXXX)
for path in "$final/run_partition.py" "$final/record_goal_task3.py" "$agent/replay_failures.py" \
    "$agent/selector.py" "$agent/checkpoint/agent_part_mlp.pt" "$agent/model.py"; do
    docker cp "$path" "$container:$stage/"
done
docker exec "$container" sha256sum "$stage/selector.py" "$stage/agent_part_mlp.pt" > goal_ablation_runtime.txt

copy_tasks() {
    local remote=$1 destination=$2 scratch=$3 file name
    docker cp "$container:$remote/." "$scratch/" 2>/dev/null || return 0
    for file in "$scratch"/task_*.json; do
        [[ -f "$file" ]] || continue
        name=${file##*/}
        [[ -f "$destination/$name" ]] && continue
        cp "$file" "$destination/$name.tmp" && mv -- "$destination/$name.tmp" "$destination/$name"
    done
    return 0
}

worker() {
    local label=$1 gpu=$2 tasks=$3 role name dest remote pid scratch memory tries failed=0
    for role in target goal hand route closed_drawer_border; do
        name="hybrid_without_$role"
        dest="raw/$name/$label"
        remote="$stage/$name/$label"
        mkdir -p "$dest" "logs/$name"
        scratch=$(mktemp -d)
        for tries in 1 2; do
            if python3 summarize_evidence.py --partition "$name" "$dest" "$tasks" "$gpu" goal; then break; fi
            memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            while (( memory < 28000 )); do
                sleep 30
                memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
            done
            printf '%s GPU %s, Goal tasks %s, omit %s, attempt %s\n' "$(date -Is)" "$gpu" "$tasks" "$role" "$tries"
            docker exec -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" \
                -e MUJOCO_GL=egl -e TF_CPP_MIN_LOG_LEVEL=3 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
                "$container" python -u "$stage/replay_failures.py" --full-suite --capped --hybrid-goal \
                --suite goal --task-ids "$tasks" --worker "$gpu" --out "$remote" --omit-goal-role "$role" \
                --checkpoint "$stage/agent_part_mlp.pt" >> "logs/$name/$label.log" 2>&1 &
            pid=$!
            while kill -0 "$pid" 2>/dev/null; do
                copy_tasks "$remote" "$dest" "$scratch"
                sleep 15
            done
            wait "$pid" || true
            copy_tasks "$remote" "$dest" "$scratch"
        done
        rm -rf -- "$scratch"
        python3 summarize_evidence.py --partition "$name" "$dest" "$tasks" "$gpu" goal || failed=1
    done
    return "$failed"
}

pids=()
while IFS=$'\t' read -r label gpu suite tasks; do
    [[ "$suite" == goal ]] || continue
    worker "$label" "$gpu" "$tasks" &
    pids+=("$!")
done < "$partition_file"
while :; do
    active=0
    for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && active=1; done
    python3 summarize_evidence.py
    (( active )) || break
    sleep 30
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
python3 summarize_evidence.py
python3 build_package.py
if (( failed )); then
    printf 'incomplete; inspect ablation logs\n' > followup_status.txt
else
    printf 'complete\n' > followup_status.txt
fi
