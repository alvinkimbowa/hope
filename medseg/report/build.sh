#!/bin/bash
# Regather results, refresh thumbnails and assemble the page in results/report/site/.
# Usage: bash report/build.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source env.sh
export CUDA_VISIBLE_DEVICES=
# Training logs of runs still going on the workers, so their curves show before they are collected.
for h in pooria agah; do
    rsync -a -m --include='*/' --include='model_summary.json' --include='training_log_*.txt' --exclude='*' \
        "$h:UltrAi/projects/hope/medseg/results/nnUNet_results/" results/nnUNet_results/ 2>/dev/null || echo "no sync from $h"
    for rep in 0 1 2; do
        rsync -a -m --include='*/' --include='training_log_*.txt' --exclude='*' \
            "$h:UltrAi/projects/hope/medseg/results/nnunet_rep$rep/" results/nnunet_rep$rep/ 2>/dev/null || true
    done
    rsync -a -m --include='*/' --include='training_log_*.txt' --exclude='*' \
        "$h:UltrAi/projects/hope/vit/results/" ../vit/results/ 2>/dev/null || true
done
$PYTHON report/gather.py
$PYTHON report/gather_vit.py
$PYTHON report/thumbs.py
$PYTHON report/experiments.py
site=results/report/site
mkdir -p "$site/thumbs"
cp report/template.html "$site/index.html"
$PYTHON - <<'EOF'
import json
d = json.load(open("results/report/data_full.json"))
for r in d["runs"]:
    r.pop("pred_dir", None)
json.dump(d, open("results/report/site/data.json", "w"), separators=(",", ":"))
v = json.load(open("results/report/vit_full.json"))
for r in v["runs"]:
    r.pop("pred_dir", None)
json.dump(v, open("results/report/site/vit.json", "w"), separators=(",", ":"))
EOF
cp results/report/thumbs/*.json "$site/thumbs/"
cp results/report/log.json "$site/log.json"
ls -la "$site" "$site/thumbs"
