#!/bin/bash
# Short runs from a pruned full nnU-Net, one after another on one GPU: each line of the queue file is
#   <dataset id> <configuration> <epochs> <learning rate | ->
# 0 epochs scores the pruned network untouched; "-" keeps nnU-Net's learning rate.
# Usage: bash medseg/kd/quick_prune.sh <queue file> <gpu>
set -uo pipefail
queue="$(realpath "$1")"; gpu="$2"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source medseg/env.sh
export CUDA_VISIBLE_DEVICES="$gpu" nnUNet_n_proc_DA=5 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
status=0
while read -r ds cfg epochs lr; do
    [[ -z "$ds" || "$ds" == \#* ]] && continue
    [[ "$lr" == "-" ]] && lr=""
    echo "=== $(date '+%F %T') start $ds $cfg e$epochs lr${lr:-default}"
    if ! KD_EPOCHS="$epochs" KD_LR="$lr" $PYTHON medseg/kd/run_kd.py "$ds" "$cfg" prune 0; then
        echo "=== $(date '+%F %T') FAILED $ds $cfg e$epochs lr${lr:-default}"
        status=1
    fi
    echo "=== $(date '+%F %T') end $ds $cfg e$epochs lr${lr:-default}"
done < "$queue"
exit $status
