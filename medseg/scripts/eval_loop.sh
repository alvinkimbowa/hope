#!/bin/bash
# Copy finished runs back from the workers and score them, until killed.
# A run is finished when its validation summary and final checkpoint exist. Runs of the benchmark
# datasets are scored on imagesTs by evaluate.py (their config is found by name under configs/);
# runs trained on a monounetv2 device dataset (08x/09x) are scored in-domain and on the other
# devices by xdev_eval.py. XTinyFormer runs under ../vit/results are only pulled: their validation
# summary is their result. Usage: bash scripts/eval_loop.sh <gpu>
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
export CUDA_VISIBLE_DEVICES="$1"
ROOTS="medseg/results/nnUNet_results medseg/results/nnunet_rep0 medseg/results/nnunet_rep1 medseg/results/nnunet_rep2 vit/results"
while true; do
    for h in pooria agah; do
        for root in $ROOTS; do
            for run in $(ssh -o BatchMode=yes -o ConnectTimeout=10 $h "cd UltrAi/projects/hope/$root 2>/dev/null && ls -d */*/fold_0/validation/summary.json 2>/dev/null" | sed 's#/fold_0/validation/summary.json##'); do
                [[ -f ../$root/$run/fold_0/validation/summary.json ]] && continue
                mkdir -p ../$root/$run
                rsync -a -K --update $h:UltrAi/projects/hope/$root/$run/ ../$root/$run/ && echo "$(date '+%F %T') pulled $h $root/$run"
            done
        done
    done
    for summary in results/nnUNet_results/*/*/fold_0/validation/summary.json results/nnunet_rep*/*/*/fold_0/validation/summary.json; do
        [[ -f $summary ]] || continue
        run_dir=${summary%/fold_0/validation/summary.json}
        [[ -f $run_dir/fold_0/checkpoint_final.pth ]] || continue
        name=$(basename $run_dir); ds=$(basename $(dirname $run_dir)); id=$((10#${ds:7:3}))
        if (( id >= 80 && id < 100 )); then
            [[ -f $run_dir/fold_0/xdev/.done || -f $run_dir/fold_0/xdev/.failed ]] && continue
            echo "$(date '+%F %T') cross-device evaluating $run_dir"
            mkdir -p $run_dir/fold_0/xdev
            if $PYTHON xdev_eval.py "$run_dir" > "$run_dir/fold_0/xdev_eval.log" 2>&1; then
                touch $run_dir/fold_0/xdev/.done
            else
                touch $run_dir/fold_0/xdev/.failed
                echo "$(date '+%F %T') XDEV EVAL FAILED $run_dir"
            fi
            continue
        fi
        [[ $run_dir == results/nnunet_rep* ]] && continue
        [[ -f $run_dir/fold_0/test/results.csv || -f $run_dir/fold_0/test/.failed ]] && continue
        cfg=$(ls configs/*/$name.json 2>/dev/null | head -1)
        [[ -z "$cfg" ]] && continue
        echo "$(date '+%F %T') evaluating $ds $name"
        if ! $PYTHON evaluate.py "$cfg" "$id" > "$run_dir/fold_0/test_eval.log" 2>&1; then
            mkdir -p $run_dir/fold_0/test && touch $run_dir/fold_0/test/.failed
            echo "$(date '+%F %T') EVAL FAILED $ds $name"
        fi
    done
    sleep 120
done
