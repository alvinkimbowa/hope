#!/bin/bash
# Run "<dataset id> <configuration> <scratch|prune> <kd weight> [seed] [teacher]" lines of a queue file one after another on one GPU.
# Usage: bash medseg/kd/queue_kd.sh <queue file> <gpu> [workers]
set -uo pipefail
queue="$(realpath "$1")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
gpu="$2"; workers="${3:-5}"
export CUDA_VISIBLE_DEVICES="$gpu" nnUNet_n_proc_DA="$workers" OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
status=0
while read -r ds cfg init kd seed teacher; do
    [[ -z "$ds" || "$ds" == \#* ]] && continue
    echo "=== $(date '+%F %T') start $ds $cfg $init $kd ${seed:-0}"
    if ! $PYTHON kd/run_kd.py "$ds" "$cfg" "$init" "$kd" ${seed:-0} ${teacher:-nnunet}; then
        echo "=== $(date '+%F %T') FAILED $ds $cfg $init $kd ${seed:-0}"
        status=1
    fi
    echo "=== $(date '+%F %T') end $ds $cfg $init $kd ${seed:-0}"
done < "$queue"
exit $status
