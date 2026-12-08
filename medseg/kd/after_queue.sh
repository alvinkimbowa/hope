#!/bin/bash
# Wait until the queue_kd.sh run of <first queue> has ended, then run <next queue> on GPU <gpu>.
# Usage: bash medseg/kd/after_queue.sh <first queue> <next queue> <gpu>
while pgrep -f "queue_kd.sh $1" > /dev/null; do sleep 60; done
exec bash "$(dirname "${BASH_SOURCE[0]}")/queue_kd.sh" "$2" "$3" 5
