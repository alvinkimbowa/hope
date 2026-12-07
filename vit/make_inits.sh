#!/bin/bash
# Write every compressed-encoder initialisation the queued ViT runs need, three at a time.
# Usage: bash vit/make_inits.sh "<dataset ids>" "<configs>" "<modes>"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source medseg/env.sh
export CUDA_VISIBLE_DEVICES=
for ds in $1; do for cfg in $2; do for mode in $3; do
    echo "$ds $cfg $mode"
done; done; done | xargs -P 3 -L 1 bash -c '../xtinyformer/.venv/bin/python vit/hope_vit.py $0 $1 --mode $2 --n 128 --check 2>&1 | grep -v Warn | tail -1'
