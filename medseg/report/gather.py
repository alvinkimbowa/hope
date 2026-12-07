"""Collect everything the results page shows into results/report/data.json.

Per run: test Dice / HD95 (nntinyunet_orig scorer), per-case test Dice, parameters, FLOPs
(torchprofile MACs x 2 at the dataset's 2d patch size, the XTinyU-Net convention), and the
per-epoch training curves parsed from the nnU-Net training logs. XTinyU-Net baselines come from
their own results tree; a 1000-epoch baseline without model_analysis.json takes the parameters
and FLOPs of the same configuration's 100-epoch run.

Usage, from medseg/: $PYTHON report/gather.py
"""

import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MEDSEG = os.path.dirname(HERE)
sys.path.insert(0, MEDSEG)

import aggregate  # noqa: E402

OUT = os.path.join(MEDSEG, "results", "report")
PRE = os.environ["nnUNet_preprocessed"]
BASELINE_CFGS = {"2d_tiny4", "2d_tiny8", "2d_tiny16", "2d_tiny32", "2d_xtiny8"}
# The XTinyU-Net configuration each dataset is judged against (1000 epochs).
REFERENCE = {"Dataset301_busbra": "2d_tiny8", "Dataset302_EchoNet-Dynamic": "2d_tiny8",
             "Dataset309_FIVES": "2d_tiny16", "Dataset306_ACDC": "2d_tiny16",
             "Dataset137_BraTS2021": "2d_tiny16"}
LINE = re.compile(r"^\S+ \S+: (train_loss|val_loss|Pseudo dice|Epoch time):? (.*)$")


def per_case(run_dir, ds):
    """Per-case test Dice; for a run whose image-wise CSV is empty, the rows written by rescore.py."""
    for path in (os.path.join(run_dir, "fold_0", "test", f"image_wise_results_{ds}.csv"),
                 os.path.join(OUT, "rescored", f"{ds}__{os.path.basename(run_dir)}.csv")):
        if os.path.exists(path):
            rows = {r["image_id"]: float(r["dice"]) for r in csv.DictReader(open(path))
                    if r["dice"] not in ("", "nan")}
            if rows:
                return rows
    return None


def curves(run_dir):
    """Per-epoch train/val loss and mean pseudo Dice (with nnU-Net's 0.9 EMA), over every log of the run."""
    epochs = {}
    for log in sorted(glob.glob(os.path.join(run_dir, "fold_0", "training_log_*.txt"))):
        ep = None
        for line in open(log, errors="ignore"):
            if ": Epoch " in line and "time" not in line:
                m = re.search(r": Epoch (\d+)\s*$", line)
                if m:
                    ep = int(m.group(1))
                    epochs[ep] = {}
                continue
            m = LINE.match(line.strip())
            if not m or ep is None:
                continue
            key, val = m.groups()
            if key == "Pseudo dice":
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?|[-+]?\d+(?:e[-+]?\d+)?", val.replace("np.float32", ""))]
                nums = [x for x in nums if x != 32.0]
                if nums:
                    epochs[ep]["dice"] = sum(nums) / len(nums)
            elif key == "Epoch time":
                epochs[ep]["t"] = float(val.split()[0])
            else:
                epochs[ep]["train" if key == "train_loss" else "val"] = float(val)
    out = {"train": [], "val": [], "dice": [], "ema": [], "sec": None}
    ema = None
    done = [e for e in sorted(epochs) if "dice" in epochs[e]]
    for e in done:
        d = epochs[e]
        ema = d["dice"] if ema is None else 0.9 * ema + 0.1 * d["dice"]
        out["train"].append(round(d.get("train", float("nan")), 4))
        out["val"].append(round(d.get("val", float("nan")), 4))
        out["dice"].append(round(100 * d["dice"], 2))
        out["ema"].append(round(100 * ema, 2))
    times = [epochs[e]["t"] for e in done[-20:] if "t" in epochs[e]]
    out["sec"] = round(sum(times) / len(times), 1) if times else None
    return out


def status(run_dir, dice, finished):
    """done / evaluating / training, or stopped when an unfinished run's log has been silent for half an hour."""
    if dice is not None:
        return "done"
    if finished:
        return "evaluating"
    logs = glob.glob(os.path.join(run_dir, "fold_0", "training_log_*.txt"))
    import time
    if not logs or time.time() - max(os.path.getmtime(f) for f in logs) > 1800:
        return "stopped"
    return "training"


def patch_and_channels(ds):
    plans = json.load(open(os.path.join(PRE, ds, "nnUNetPlans.json")))
    dj = json.load(open(os.path.join(PRE, ds, "dataset.json")))
    return plans["configurations"]["2d"]["patch_size"], len(dj["channel_names"]), dj


def our_flops(summary, ds, cache):
    key = f"{ds}/{summary['config']['name']}"
    if key in cache:
        return cache[key]
    import torch
    import torchprofile
    from model import SegNet
    patch, in_ch, dj = patch_and_channels(ds)
    n_out = len(dj["labels"]) - (1 if "regions_class_order" in dj else 0)
    cfg = summary["config"]
    net = SegNet(summary["spec"], in_ch, n_out, cfg["width"], cfg["hires"], deep_supervision=False).eval()
    with torch.no_grad():
        macs = torchprofile.profile_macs(net, torch.randn(1, in_ch, *patch))
    cache[key] = 2 * int(macs)
    return cache[key]


def main():
    os.makedirs(OUT, exist_ok=True)
    cache_path = os.path.join(OUT, "flops_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    data = {"datasets": [], "runs": []}
    for ds in aggregate.DATASETS:
        patch, in_ch, _ = patch_and_channels(ds)
        data["datasets"].append({"id": ds, "patch": patch, "in_ch": in_ch, "reference": f"xtiny:{REFERENCE[ds]}@1000"})
        analysis = {}
        for run_dir in sorted(glob.glob(os.path.join(aggregate.XTINY, ds, "nnUNetTrainer*__nnUNetPlans__2d*"))):
            p = os.path.join(run_dir, "model_analysis.json")
            if os.path.exists(p):
                a = json.load(open(p))
                analysis[os.path.basename(run_dir).split("__")[2]] = (a["parameters"]["total"], a["flops"]["total"])
        for run_dir in sorted(glob.glob(os.path.join(aggregate.XTINY, ds, "nnUNetTrainer*__nnUNetPlans__2d*"))):
            trainer, _, cfg = os.path.basename(run_dir).split("__")
            epochs = {"nnUNetTrainer_100epochs": 100, "nnUNetTrainer": 1000}.get(trainer)
            if epochs is None or cfg not in BASELINE_CFGS:
                continue
            dice, hd95 = aggregate.read_test(run_dir)
            if dice is None:
                continue
            params, flops = analysis.get(cfg, (None, None))
            data["runs"].append({"dataset": ds, "id": f"xtiny:{cfg}@{epochs}", "label": f"XTinyU-Net {cfg[3:]}",
                                 "family": "xtiny", "epochs": epochs, "params": params, "flops": flops,
                                 "dice": dice, "hd95": hd95, "cases": per_case(run_dir, ds),
                                 "curves": curves(run_dir), "status": "done",
                                 "pred_dir": os.path.join(run_dir, "fold_0", "test", ds, "preds")})
        for run_dir in sorted(glob.glob(os.path.join(aggregate.OURS, ds, "*"))):
            sp = os.path.join(run_dir, "model_summary.json")
            if not os.path.exists(sp):
                continue
            s = json.load(open(sp))
            cfg = s["config"]
            dice, hd95 = aggregate.read_test(run_dir)
            finished = os.path.exists(os.path.join(run_dir, "fold_0", "checkpoint_final.pth"))
            data["runs"].append({"dataset": ds, "id": cfg["name"], "label": cfg["name"], "family": "ours",
                                 "init": cfg["init"], "epochs": cfg["epochs"], "params": s["params_total"],
                                 "params_encoder": s["params_encoder"], "flops": our_flops(s, ds, cache),
                                 "config": cfg, "dice": dice, "hd95": hd95, "cases": per_case(run_dir, ds),
                                 "curves": curves(run_dir),
                                 "status": status(run_dir, dice, finished),
                                 "pred_dir": os.path.join(run_dir, "fold_0", "test", "preds")})
    json.dump(cache, open(cache_path, "w"))
    json.dump(data, open(os.path.join(OUT, "data_full.json"), "w"))
    print(f"{len(data['runs'])} runs")


if __name__ == "__main__":
    main()
