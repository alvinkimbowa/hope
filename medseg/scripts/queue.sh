#!/bin/bash
# Run "<config.json> <dataset_id>" lines of a queue file one after another on one GPU.
# A line "nnunet:<plans configuration>:<tag> <dataset_id>" instead trains that stock nnU-Net configuration
# for 100 epochs into results/nnunet_<tag>/, so repeats of one configuration get separate folders.
# Usage (from the medseg directory or anywhere): bash scripts/queue.sh <queue file> <gpu> [workers]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
queue="$1"; gpu="$2"; workers="${3:-5}"
export CUDA_VISIBLE_DEVICES="$gpu" nnUNet_n_proc_DA="$workers" nnUNet_def_n_proc=4 OMP_NUM_THREADS=2
status=0
while read -r cfg ds; do
    [[ -z "$cfg" || "$cfg" == \#* ]] && continue
    echo "=== $(date '+%F %T') start $cfg $ds"
    if [[ "$cfg" == nnunet:* ]]; then
        IFS=: read -r _ plan tag <<< "$cfg"
        cmd=(env nnUNet_results="$PWD/results/nnunet_$tag" "$(dirname "$PYTHON")/nnUNetv2_train" "$ds" "$plan" 0 -tr nnUNetTrainer_100epochs)
    else
        cmd=($PYTHON run.py "$cfg" "$ds")
    fi
    if ! "${cmd[@]}"; then
        echo "=== $(date '+%F %T') FAILED $cfg $ds"
        status=1
    fi
    echo "=== $(date '+%F %T') end $cfg $ds"
done < "$queue"
exit $status
