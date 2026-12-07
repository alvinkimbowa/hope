#!/bin/bash
# Wait until process <pid> exits (0 = start now), then run a queue on <gpu>.
# Usage: bash scripts/chain.sh <pid> <queue file> <gpu> [workers]
pid="$1"; shift
while [[ "$pid" != 0 ]] && kill -0 "$pid" 2>/dev/null; do sleep 30; done
exec bash "$(dirname "${BASH_SOURCE[0]}")/queue.sh" "$@"
