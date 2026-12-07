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
done
$PYTHON report/gather.py
$PYTHON report/thumbs.py
site=results/report/site
mkdir -p "$site/thumbs"
cp report/template.html "$site/index.html"
$PYTHON - <<'EOF'
import json
d = json.load(open("results/report/data_full.json"))
for r in d["runs"]:
    r.pop("pred_dir", None)
json.dump(d, open("results/report/site/data.json", "w"), separators=(",", ":"))
EOF
cp results/report/thumbs/*.json "$site/thumbs/"
ls -la "$site" "$site/thumbs"
