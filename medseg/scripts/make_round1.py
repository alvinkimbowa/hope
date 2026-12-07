"""Write the round-1 (100-epoch) configs and deal them into per-GPU-slot queues."""
import json
import os

DATASETS = {301: "Dataset301_busbra", 302: "Dataset302_EchoNet-Dynamic", 309: "Dataset309_FIVES",
            306: "Dataset306_ACDC"}
S = {"ambient": [16, 16, 24, 32, 64], "depth": 4, "width": 8, "budget": 10000}
M = {"ambient": [16, 32, 48, 64, 96], "depth": 4, "width": 16, "budget": 20000}
VARIANTS = [  # in priority order
    ("S_hope_u4_sand", S, {"init": "hope", "uniform_k": 4}),
    ("S_scr_u4_sand", S, {"init": "scratch", "uniform_k": 4}),
    ("S_hope_ev_sand", S, {"init": "hope"}),
    ("S_scr_ev_sand", S, {"init": "scratch"}),
    ("M_hope_u6_sand", M, {"init": "hope", "uniform_k": 6}),
    ("M_scr_u6_sand", M, {"init": "scratch", "uniform_k": 6}),
    ("S_hope_u4_s4", S, {"init": "hope", "uniform_k": 4, "hires": "s4"}),
    ("S_hope_u4_dec", S, {"init": "hope", "uniform_k": 4, "hires": "dec"}),
    ("S_rsel_u4_sand", S, {"init": "random_select", "uniform_k": 4}),
    ("S_hope_u4_sand_lr01", S, {"init": "hope", "uniform_k": 4, "enc_lr_mult": 0.1}),
    ("M_hope_ev_sand", M, {"init": "hope"}),
]
EPOCHS = 100
SLOTS = ["pooria_g1a", "pooria_g1b", "pooria_g0a", "pooria_g0b", "agah_g1a", "agah_g1b", "agah_g0a",
         "agah_g0b", "ultrai_g1a", "ultrai_g1b", "ultrai_g0a", "ultrai_g0b"]

os.makedirs("configs/round1", exist_ok=True)
jobs = []
for name, size, extra in VARIANTS:
    cfg = {"name": f"{name}_e{EPOCHS}", "epochs": EPOCHS, "hires": "sand", **size, **extra}
    path = f"configs/round1/{cfg['name']}.json"
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    for ds in DATASETS:
        jobs.append((path, ds))
queues = {s: [] for s in SLOTS}
for i, job in enumerate(jobs):
    queues[SLOTS[i % len(SLOTS)]].append(job)
for slot, q in queues.items():
    with open(f"queues/round1_{slot}.txt", "w") as f:
        f.writelines(f"{c} {d}\n" for c, d in q)
    print(slot, len(q), [f"{os.path.basename(c)[:-5]}:{d}" for c, d in q])
