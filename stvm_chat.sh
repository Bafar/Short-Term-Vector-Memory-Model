#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root=$(cd .. && pwd -P)
python="$root/.runtime/python/bin/python"
weights="$root/runs/stvm-address-001/stage3/best.safetensors"
mode=${1:-chat}
gpu=${2:-2}
[[ $gpu =~ ^[0-9]+$ ]] || { echo 'GPU 编号应为整数'; exit 2; }
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* ]] || exit 2
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONUTF8=1 HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
printf '%s  %s\n' 73ae4bf40f774790bd2a1d3bdbe223622d543b1fc392a5982f4fb445b4579d3c "$weights" | sha256sum -c -
args=(--model "$root/models/Qwen3.5-2B" --embedding "$root/models/Qwen3-Embedding-0.6B" --weights "$weights")
case "$mode" in
  debug) exec "$python" -B -X utf8 -u memory_cli.py --debug "${args[@]}" ;;
  chat) exec "$python" -B -X utf8 -u memory_cli.py "${args[@]}" ;;
  check|full|conflicts)
    cases=(examples/acceptance.json)
    if [[ $mode == conflicts ]]; then cases=(examples/conflicts.json); fi
    if [[ $mode == full ]]; then cases+=(examples/{extra_chat,travel_chat,chat_holdout,unseen_chat}.json); fi
    report="$mode-$(date +%Y%m%d-%H%M%S)-$$.json"
    echo "报告：$PWD/$report"
    exec "$python" -B -X utf8 -u check_chat.py "${args[@]}" --report "$report" "${cases[@]}" ;;
  *) echo 'bash chat_release/stvm_chat.sh check|full|conflicts|debug|chat [GPU]'; exit 2 ;;
esac
