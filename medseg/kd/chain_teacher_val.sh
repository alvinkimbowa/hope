#!/bin/bash
# Wait until the local GPU 1 KD queues have ended, then score the five teachers on GPU 1.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while pgrep -f "queue_kd.sh|after_queue.sh .*kd_ultrai_g1" > /dev/null && pgrep -f "kd_ultrai_g1|kdx_ultrai_g1" > /dev/null; do sleep 60; done
source env.sh
CUDA_VISIBLE_DEVICES=1 nnUNet_n_proc_DA=5 $PYTHON kd/val_teacher.py 301 302 306 309 137
