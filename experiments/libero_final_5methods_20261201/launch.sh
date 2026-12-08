#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

container=${CONTAINER:-openvla}
base=${OFT_BASE:-/workspace/openvla_oft}
prior=../mlp_fixed_70_106_20261130
new_agent=../agent_part_mlp_20261201
adp_preflight=../preflight.sh
methods=(adp_capped dual30_fixed dual40_fixed adp_uncapped unpruned)
suffix=
agent_checkpoint=
rerun_dir=
reference_suffix=
shared_dir=
long_dir=
partition_file=partitions.tsv
case "${1:-}" in
    --long-table1)
        methods=(unpruned adp_capped dual30_fixed_hybrid_capped adp_uncapped dual30_fixed_hybrid_uncapped)
        suffix=_long_table1
        long_dir=long_table1_20261203
        partition_file="$long_dir/partitions.tsv" ;;
    --long-dual40-capped)
        methods=(dual40_fixed_capped)
        suffix=_long_dual40_capped
        long_dir=long_table1_20261203
        partition_file="$long_dir/partitions.tsv" ;;
    --shared-dual30)
        methods=(adp_capped dual30_fixed_hybrid_capped adp_uncapped dual30_fixed_hybrid_uncapped)
        suffix=_shared_dual30
        shared_dir=shared_dual30_20261202
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt"
        mkdir -p "$shared_dir" ;;
    --shared-unpruned)
        methods=(unpruned)
        suffix=_shared_unpruned
        shared_dir=shared_dual30_20261202
        partition_file="$shared_dir/partitions.tsv" ;;
    --repeat-capped-adp)
        methods=(adp_capped)
        suffix=_repeat_capped_adp
        rerun_dir=adp_capped_repeat_20261202
        mkdir -p "$rerun_dir" ;;
    --repeat-capped-hybrid)
        methods=(dual30_fixed_hybrid_capped)
        suffix=_repeat_capped_hybrid
        rerun_dir=hybrid_capped_repeat_20261202
        reference_suffix=_capped_hybrid
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt"
        mkdir -p "$rerun_dir" ;;
    --capped-ours) methods=(dual30_fixed_capped); suffix=_capped_ours ;;
    --capped-new-agent)
        methods=(dual30_fixed_new_agent_capped); suffix=_capped_new_agent
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt" ;;
    --capped-agent-v3)
        methods=(dual30_fixed_agent_v3_capped); suffix=_capped_agent_v3
        agent_checkpoint="$new_agent/v3/checkpoint/agent_part_mlp_v3.pt" ;;
    --capped-hybrid)
        methods=(dual30_fixed_hybrid_capped); suffix=_capped_hybrid
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt" ;;
    --uncapped-hybrid)
        methods=(dual30_fixed_hybrid_uncapped); suffix=_uncapped_hybrid
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt" ;;
    --no-gate-dual30)
        methods=(adp_no_gate dual30_fixed_hybrid_no_gate); suffix=_no_gate_dual30
        agent_checkpoint="$new_agent/checkpoint/agent_part_mlp.pt" ;;
    --dynamic-splits)
        methods=(dual30_dynamic dual40_dynamic); suffix=_dynamic_splits ;;
    '') ;;
    *) echo "Usage: $0 [--capped-ours | --capped-new-agent | --capped-agent-v3 | --capped-hybrid | --uncapped-hybrid | --no-gate-dual30 | --dynamic-splits | --repeat-capped-adp | --repeat-capped-hybrid | --shared-dual30 | --shared-unpruned | --long-table1 | --long-dual40-capped]" >&2; exit 2 ;;
esac
output_dir=${rerun_dir:-${shared_dir:-$long_dir}}
output_prefix=${output_dir:+"$output_dir/"}
status_file="${output_prefix}status${suffix}.txt"

update_summary() {
    if [[ -n "$rerun_dir" ]]; then
        local -a completion_flag=()
        [[ ${1:-} != --require-complete ]] || completion_flag=(--require-complete)
        python3 summarize_repeat.py "$rerun_dir" --method "${methods[0]}" "${completion_flag[@]}"
    elif [[ -n "$shared_dir" || -n "$long_dir" ]]; then
        local -a completion_flag=()
        local -a mode_flag=()
        [[ ${1:-} != --require-complete ]] || completion_flag=(--require-complete)
        [[ -z "$long_dir" ]] || mode_flag=(--long)
        [[ "$suffix" != _long_dual40_capped ]] || mode_flag+=(--include-dual40-capped)
        [[ "$suffix" != _shared_unpruned ]] || mode_flag+=(--include-unpruned)
        python3 summarize_shared.py "$output_dir" "${mode_flag[@]}" "${completion_flag[@]}"
    else
        python3 summarize.py "$@"
    fi
}

export TZ=Asia/Seoul
exec 9<>launch.lock
if [[ "$suffix" == _repeat_capped_hybrid ]]; then
    if ! flock -n 9; then
        printf 'queued behind the ADP repeat\n' > "$status_file"
        flock 9
    fi
    if [[ $(cat adp_capped_repeat_20261202/status_repeat_capped_adp.txt 2>/dev/null || true) != complete ]]; then
        printf 'waiting for a complete ADP repeat\n' > "$status_file"
        exit 1
    fi
else
    flock -n 9 || { echo "The overnight launcher is already running." >&2; exit 1; }
fi
[[ $(cat "$status_file" 2>/dev/null || true) != complete ]] || { echo "Already complete."; exit 0; }
trap 'printf "failed\n" > "$status_file"' ERR
printf 'preflight\n' > "$status_file"
date -Is > "${output_prefix}started${suffix}.txt"
if [[ -z "$suffix" ]]; then
    cp "$prior/partitions.tsv" partitions.tsv
else
    cmp "$prior/partitions.tsv" partitions.tsv
fi
stage=$(docker exec "$container" mktemp -d /tmp/libero-final.XXXXXXXX)
printf '%s\n' "$stage" > "${output_prefix}container_stage${suffix}.txt"
if [[ -n "$rerun_dir" ]]; then
    original_stage=$(cat "container_stage${reference_suffix}.txt")
    docker exec "$container" cp "$original_stage/run_partition.py" "$stage/run_partition.py"
    cp partitions.tsv "$rerun_dir/partitions.tsv"
else
    docker cp run_partition.py "$container:$stage/run_partition.py"
fi
if [[ "$suffix" == _shared_unpruned ]]; then
    cmp partitions.tsv "$partition_file"
elif [[ -n "$shared_dir" ]]; then
    cp partitions.tsv "$shared_dir/partitions.tsv"
fi
if [[ -n "$agent_checkpoint" ]]; then
    if [[ -n "$rerun_dir" ]]; then
        for file in agent_part_mlp.pt replay_failures.py selector.py record_goal_task3.py model.py; do
            docker exec "$container" cp "$original_stage/$file" "$stage/"
        done
    else
        docker cp "$agent_checkpoint" "$container:$stage/agent_part_mlp.pt"
        for file in "$new_agent/replay_failures.py" "$new_agent/selector.py" \
            record_goal_task3.py "$new_agent/model.py"; do
            docker cp "$file" "$container:$stage/"
        done
    fi
fi
{
    bash "$adp_preflight"
    nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader
    docker exec "$container" sha256sum "$base/pruning/lib/adp_gate.py" \
        "$base/pruning/prune_mlp.pt" "$base/pruning/wrist_mlp.pt" | awk '{print $1}' |
        diff <(grep -E '  pruning/(lib/adp_gate.py|prune_mlp.pt|wrist_mlp.pt)$' ../../expected_sha256.txt | awk '{print $1}') -
    docker exec "$container" python "$stage/run_partition.py" --preflight
    if [[ "$suffix" == _no_gate_dual30 ]]; then
        docker exec "$container" python "$stage/run_partition.py" --preflight-no-gate
        diff <(awk '/agent_part_mlp.pt$/ {print $1}' runtime_uncapped_hybrid.txt) \
             <(docker exec "$container" sha256sum "$stage/agent_part_mlp.pt" | awk '{print $1}')
    fi
    if [[ -n "$shared_dir" ]]; then
        docker exec "$container" python "$stage/run_partition.py" --preflight-shared
        diff <(awk -F, '$1 ~ /^[2-5]$/ {print $1, $2}' runtime.txt) \
             <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, '$1>=2 && $1<=5 {print $1, $2}')
    fi
    if [[ -n "$long_dir" ]]; then
        docker exec "$container" python "$stage/run_partition.py" --preflight-long
        cat "$partition_file"
    fi
    if [[ -n "$rerun_dir" ]]; then
        docker exec "$container" sha256sum "$original_stage/run_partition.py" "$stage/run_partition.py"
        diff <(awk -F, '$1 ~ /^[2-5]$/ {print $1, $2}' "runtime${reference_suffix}.txt") \
             <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, '$1>=2 && $1<=5 {print $1, $2}')
    fi
    if [[ -n "$agent_checkpoint" ]]; then
        docker exec "$container" sha256sum "$stage/agent_part_mlp.pt"
        if [[ -n "$rerun_dir" ]]; then
            docker exec "$container" cmp "$original_stage/agent_part_mlp.pt" "$stage/agent_part_mlp.pt"
        fi
    fi
} > "${output_prefix}runtime${suffix}.txt" 2>&1
printf 'running\n' > "$status_file"
update_summary

copy_tasks() {
    local remote=$1 destination=$2 scratch=$3 file filename
    if docker cp "$container:$remote/." "$scratch/" 2>/dev/null; then
        for file in "$scratch"/task_*.json; do
            [[ -f "$file" ]] || continue
            filename=${file##*/}
            [[ ! -f "$destination/$filename" ]] || continue
            cp "$file" "$destination/$filename.next" && mv -f "$destination/$filename.next" "$destination/$filename"
        done
    fi
}

run_partition() {
    local method=$1 label=$2 gpu=$3 suite=$4 task_ids=$5
    local destination="${output_prefix}raw/$method/$label" remote="$stage/$method/$label"
    local log="${output_prefix}logs/$method/$label.log" scratch attempt pending task pid result=1 memory
    local -a tasks remaining evaluator_env=() evaluator_cmd
    if [[ "$method" == adp_* ]]; then
        evaluator_env=(--workdir "$base/VLA-ADP" -e _CHECK_PEFT=0 -e "PYTHONPATH=$base/VLA-ADP:$base/LIBERO")
    fi
    mkdir -p "$destination" "${output_prefix}logs/$method" || return
    scratch=$(mktemp -d) || return
    IFS=, read -r -a tasks <<< "$task_ids"
    for attempt in 1 2; do
        remaining=()
        for task in "${tasks[@]}"; do
            [[ -f "$destination/task_$task.json" ]] || remaining+=("$task")
        done
        if (( ${#remaining[@]} == 0 )); then
            result=0
            break
        fi
        pending=$(IFS=,; echo "${remaining[*]}")
        memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return
        while (( memory < 28000 )); do
            printf '%s Waiting for memory on GPU %s (%s MiB free)\n' "$(date -Is)" "$gpu" "$memory"
            sleep 60
            memory=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) || return
        done
        printf '%s %s GPU %s %s tasks %s attempt %s\n' "$(date -Is)" "$method" "$gpu" "$suite" "$pending" "$attempt"
        if [[ "$method" == adp_no_gate ]]; then
            evaluator_cmd=("$stage/run_partition.py" --method adp_uncapped --no-gate --suite "$suite" \
                --gpu "$gpu" --task-ids "$pending" --outdir "$remote")
        elif [[ "$method" == dual30_fixed_hybrid_* && "$suite" != goal ]]; then
            local evaluator_method=dual30_fixed
            local -a evaluator_variant=(--output-method "$method")
            [[ "$method" != dual30_fixed_hybrid_capped ]] || evaluator_method=dual30_fixed_capped
            [[ "$method" != dual30_fixed_hybrid_no_gate ]] || evaluator_variant=(--no-gate)
            evaluator_cmd=("$stage/run_partition.py" --method "$evaluator_method" "${evaluator_variant[@]}" \
                --suite "$suite" --gpu "$gpu" --task-ids "$pending" --outdir "$remote")
        elif [[ -n "$agent_checkpoint" && "$method" != adp_* ]]; then
            evaluator_cmd=("$stage/replay_failures.py" --full-suite --suite "$suite" \
                --worker "$gpu" --checkpoint "$stage/agent_part_mlp.pt" --task-ids "$pending" --out "$remote")
            case "$method" in
                dual30_fixed_hybrid_no_gate) evaluator_cmd+=(--no-gate) ;;
                dual30_fixed_hybrid_uncapped) ;;
                *) evaluator_cmd+=(--capped) ;;
            esac
            if [[ "$method" == dual30_fixed_agent_v3_capped ]]; then
                evaluator_cmd+=(--agent-v3)
            elif [[ "$method" == dual30_fixed_hybrid_* ]]; then
                evaluator_cmd+=(--hybrid-goal)
            fi
        else
            evaluator_cmd=("$stage/run_partition.py" --method "$method" --suite "$suite" \
                --gpu "$gpu" --task-ids "$pending" --outdir "$remote")
        fi
        [[ -z "$shared_dir" ]] || evaluator_cmd+=(--shared-checkpoint)
        docker exec "${evaluator_env[@]}" \
            -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "CUDA_VISIBLE_DEVICES=$gpu" \
            -e MUJOCO_GL=egl -e TF_CPP_MIN_LOG_LEVEL=3 \
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
            "$container" python -u "${evaluator_cmd[@]}" >> "$log" 2>&1 &
        pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            copy_tasks "$remote" "$destination" "$scratch"
            sleep 8
        done
        result=0
        wait "$pid" || result=$?
        copy_tasks "$remote" "$destination" "$scratch"
        for task in "${tasks[@]}"; do
            [[ -f "$destination/task_$task.json" ]] || result=1
        done
        (( result )) || break
        printf '%s %s GPU %s %s exited %s. See %s\n' "$(date -Is)" "$method" "$gpu" "$suite" "$result" "$log"
    done
    rm -rf -- "$scratch"
    printf '%s\n' "$result" > "${output_prefix}logs/$method/$label.exit"
    return "$result"
}

worker() {
    local owner=$1 method label gpu suite tasks status=0
    for method in "${methods[@]}"; do
        while IFS=$'\t' read -r label gpu suite tasks; do
            [[ "$gpu" == "$owner" ]] || continue
            run_partition "$method" "$label" "$gpu" "$suite" "$tasks" || status=1
        done < "$partition_file"
    done
    return "$status"
}

pids=()
for gpu in 2 3 4 5; do
    worker "$gpu" &
    pids+=("$!")
done
while :; do
    active=0
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then active=1; fi
    done
    (( active )) || break
    update_summary || echo 'Could not refresh the table. Workers continue.'
    sleep 15
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
update_summary
if (( status )); then
    printf 'incomplete\n' > "$status_file"
    exit 1
fi
update_summary --require-complete "${methods[@]}"
date -Is > "${output_prefix}finished${suffix}.txt"
printf 'complete\n' > "$status_file"
