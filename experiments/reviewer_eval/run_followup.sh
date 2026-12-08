#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export TZ=Asia/Seoul
exec 8>followup.lock
flock -n 8 || exit 1
trap 'printf "interrupted or failed\n" > followup_status.txt' ERR
printf 'queued behind the reviewer runs\n' > followup_status.txt
exec 9<>queue.lock
flock 9
printf 'running uncapped hybrid\n' > followup_status.txt
(
    cd ../libero_final_5methods_20261201
    bash launch.sh --uncapped-hybrid >> launcher_uncapped_hybrid.log 2>&1
)
printf 'running capped Goal ablations\n' > followup_status.txt
exec bash run_goal_ablations.sh
