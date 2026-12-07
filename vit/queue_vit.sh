#!/bin/bash
# Run "<dataset id> <config> <hope|random|rbasis|rsel|rheads|rmlp|corr|scratch> [seed]" lines of a queue file one after another on one GPU.
# Usage: bash vit/queue_vit.sh <queue file> <gpu> [workers]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source medseg/env.sh
queue="$1"; gpu="$2"; workers="${3:-3}"
export CUDA_VISIBLE_DEVICES="$gpu" nnUNet_n_proc_DA="$workers" OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../xtinyformer/.venv/bin/python
status=0
while read -r ds cfg init seed; do
    [[ -z "$ds" || "$ds" == \#* ]] && continue
    if [[ "$init" != scratch ]]; then
        # inits are written by make_inits.sh and may still be arriving; wait up to 6 h for this one
        for _ in $(seq 360); do sfx=""; [[ -n "${seed:-}" && "${seed}" != 0 ]] && sfx="_s$seed"; compgen -G "vit/inits/Dataset${ds}_*_${cfg}_${init}${sfx}.pt" > /dev/null && break; sleep 60; done
    fi
    echo "=== $(date '+%F %T') start $ds $cfg $init ${seed:-0}"
    if ! $PY vit/run_vit.py "$ds" "$cfg" "$init" ${seed:-0}; then
        echo "=== $(date '+%F %T') FAILED $ds $cfg $init ${seed:-0}"
        status=1
    fi
    echo "=== $(date '+%F %T') end $ds $cfg $init ${seed:-0}"
done < "$queue"
exit $status
