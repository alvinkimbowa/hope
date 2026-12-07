#!/bin/bash
# Wait until no training job is left on GPU <gpu>, then run a medseg queue and a ViT queue on it, one
# job at a time ("-" skips either). A training job is a process whose command line runs run.py,
# run_vit.py or nnUNetv2_train with CUDA_VISIBLE_DEVICES=<gpu>.
# Usage: bash medseg/scripts/after_gpu.sh <gpu> <medseg queue | -> <vit queue | ->
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
gpu="$1"; mq="$2"; vq="$3"
busy() {
    for pid in $(pgrep -u "$(id -u)" -f "run.py|run_vit.py|nnUNetv2_train"); do
        tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$gpu" && return 0
    done
    return 1
}
while busy; do sleep 60; done
status=0
[[ "$mq" != "-" ]] && { bash medseg/scripts/queue.sh "$mq" "$gpu" 5 || status=1; }
[[ "$vq" != "-" ]] && { bash vit/queue_vit.sh "$vq" "$gpu" 5 || status=1; }
exit $status
