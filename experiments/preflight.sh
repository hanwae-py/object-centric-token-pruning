#!/usr/bin/env bash
# Portable preflight: checks that the frozen evaluators, configs, scorer weights and
# (if ADP_CKPT_ROOT is set) the VLA-ADP checkpoint files match the hashes used for the paper.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
(cd "$here" && grep -v '^#' expected_sha256.txt | sha256sum -c --quiet)
if [[ -n "${ADP_CKPT_ROOT:-}" ]]; then
  source "$here/third_party/adp_checkpoint_sha256.txt"
  chk() { [[ $(sha256sum "$2" | awk '{print $1}') == "$1" ]] || { echo "FAIL: $2" >&2; exit 1; }; }
  for s in spatial object goal; do chk "$MODEL_CODE_SHA256" "$ADP_CKPT_ROOT/adp_ckpt_$s/modeling_prismatic.py"; done
  chk "$SPATIAL_ACTION_SHA256"  "$ADP_CKPT_ROOT/adp_ckpt_spatial/action_head--150000_checkpoint.pt"
  chk "$SPATIAL_PROPRIO_SHA256" "$ADP_CKPT_ROOT/adp_ckpt_spatial/proprio_projector--150000_checkpoint.pt"
  chk "$OBJECT_ACTION_SHA256"   "$ADP_CKPT_ROOT/adp_ckpt_object/action_head--150000_checkpoint.pt"
  chk "$OBJECT_PROPRIO_SHA256"  "$ADP_CKPT_ROOT/adp_ckpt_object/proprio_projector--150000_checkpoint.pt"
  chk "$GOAL_ACTION_SHA256"     "$ADP_CKPT_ROOT/adp_ckpt_goal/action_head--50000_checkpoint.pt"
  chk "$GOAL_PROPRIO_SHA256"    "$ADP_CKPT_ROOT/adp_ckpt_goal/proprio_projector--50000_checkpoint.pt"
fi
echo "PASS: frozen files match."
