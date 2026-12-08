#!/bin/bash
# Run a queue of mixed jobs one after another on one GPU, after waiting until no process whose command
# line matches <wait pattern> is left. Lines:
#   kd  <dataset id> <configuration> <scratch|prune> <kd weight> [seed] [teacher]   (kd/run_kd.py)
#   cnx <dataset id> <tiny|small|base|large>                                         (kd/convnext_teacher.py)
#   vit <dataset id> <XTinyFormer config> <init> [seed]                              (vit/run_vit.py)
# Usage: bash medseg/kd/queue_mixed.sh <queue file> <gpu> <wait pattern | ->
set -uo pipefail
queue="$(realpath "$1")"; gpu="$2"; wait_for="$3"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ "$wait_for" != "-" ]]; then
    while pgrep -f "$wait_for" > /dev/null; do sleep 60; done
fi
source medseg/env.sh
export CUDA_VISIBLE_DEVICES="$gpu" nnUNet_n_proc_DA=5 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
status=0
while read -r kind args; do
    [[ -z "$kind" || "$kind" == \#* ]] && continue
    case "$kind" in
        kd)  cmd=($PYTHON medseg/kd/run_kd.py $args) ;;
        cnx) cmd=($PYTHON medseg/kd/convnext_teacher.py $args) ;;
        vit) cmd=(../xtinyformer/.venv/bin/python vit/run_vit.py $args) ;;
        *)   echo "unknown job kind: $kind"; status=1; continue ;;
    esac
    echo "=== $(date '+%F %T') start $kind $args"
    if ! "${cmd[@]}"; then
        echo "=== $(date '+%F %T') FAILED $kind $args"
        status=1
    fi
    echo "=== $(date '+%F %T') end $kind $args"
done < "$queue"
exit $status
