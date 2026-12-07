#!/bin/bash
# Copy finished runs back from the workers and score each on its test set, until killed.
# A run is finished when its validation summary and final checkpoint exist; its config is
# found by name under configs/. Usage: bash scripts/eval_loop.sh <gpu>
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
export CUDA_VISIBLE_DEVICES="$1"
remote_root=UltrAi/projects/hope/medseg/results/nnUNet_results
while true; do
    for h in pooria agah; do
        for run in $(ssh -o BatchMode=yes -o ConnectTimeout=10 $h "cd $remote_root 2>/dev/null && ls -d */*/fold_0/validation/summary.json 2>/dev/null" | sed 's#/fold_0/validation/summary.json##'); do
            [[ -f results/nnUNet_results/$run/fold_0/validation/summary.json ]] && continue
            mkdir -p results/nnUNet_results/$run
            rsync -a -K --update $h:$remote_root/$run/ results/nnUNet_results/$run/ && echo "$(date '+%F %T') pulled $h $run"
        done
    done
    for summary in results/nnUNet_results/*/*/fold_0/validation/summary.json; do
        run_dir=${summary%/fold_0/validation/summary.json}
        [[ -f $run_dir/fold_0/test/results.csv || -f $run_dir/fold_0/test/.failed ]] && continue
        [[ -f $run_dir/fold_0/checkpoint_final.pth ]] || continue
        name=$(basename $run_dir); ds=$(basename $(dirname $run_dir)); id=$((10#${ds:7:3}))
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
