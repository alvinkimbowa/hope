"""Write a round's configs and deal its (config, dataset) jobs into per-GPU-slot queues.

Usage: python scripts/make_round.py <round name> <spec.json>
spec.json: {"epochs": E, "datasets": [ids], "slots": [names],
            "variants": [[name, {config overrides}], ...]}  (variants in priority order)
Every variant starts from the S size (ambient 16-16-24-32, depth 4, width 8, sandwich decoder).
"""
import json
import os
import sys

BASE = {"ambient": [16, 16, 24, 32, 64], "depth": 4, "width": 8, "budget": 10000, "hires": "sand"}

round_name, spec = sys.argv[1], json.load(open(sys.argv[2]))
os.makedirs(f"configs/{round_name}", exist_ok=True)
jobs = []
for name, extra in spec["variants"]:
    cfg = {"name": f"{name}_e{spec['epochs']}", "epochs": spec["epochs"], **BASE, **extra}
    path = f"configs/{round_name}/{cfg['name']}.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    jobs += [(path, ds) for ds in spec["datasets"]]
slots = spec["slots"]
queues = {s: [] for s in slots}
for i, job in enumerate(jobs):
    queues[slots[i % len(slots)]].append(job)
for slot, q in queues.items():
    with open(f"queues/{round_name}_{slot}.txt", "w") as f:
        f.writelines(f"{c} {d}\n" for c, d in q)
    print(slot, [f"{os.path.basename(c)[:-5]}:{d}" for c, d in q])
