"""Collect the XTinyFormer runs of vit/run_vit.py for the page's Transformer tab: results/report/vit.json.

Per run: fold-0 validation Dice (nnU-Net's foreground mean) and per-case Dice (mean over the
classes or regions scored for that case), parameters, FLOPs (2 x torchprofile MACs for one patch of
the dataset's 2d patch size; the init does not change them), and the per-epoch training curves.
A run directory is named nnUNetTrainerXTF_<size>_<init>[_s<seed>][_e<epochs>]__nnUNetPlans__2d.

Usage, from medseg/ after gather.py: $PYTHON report/gather_vit.py
"""

import glob
import json
import os
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
MEDSEG = os.path.dirname(HERE)
HOPE = os.path.dirname(MEDSEG)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HOPE), "xtinyformer", "src"))

import gather  # noqa: E402

OUT = os.path.join(MEDSEG, "results", "report")
VIT = os.path.join(HOPE, "vit", "results")
DATASETS = ["Dataset301_busbra", "Dataset302_EchoNet-Dynamic", "Dataset309_FIVES", "Dataset306_ACDC",
            "Dataset137_BraTS2021"]
NAME = re.compile(r"nnUNetTrainerXTF_(XT-\d+)_([a-z]+)(?:_s(\d+))?(?:_e(\d+))?__nnUNetPlans__2d$")


def vit_flops(ds, size, cache):
    key = f"vit/{ds}/{size}"
    if key in cache:
        return cache[key]
    import torch
    import torchprofile
    from xtf_trainer import CONFIGS
    from vit_seg import ViTSeg
    patch, in_ch, dj = gather.patch_and_channels(ds)
    n_out = len(dj["labels"]) - (1 if "regions_class_order" in dj else 0)
    net = ViTSeg(CONFIGS[size], in_ch, n_out).eval()
    with torch.no_grad():
        macs = torchprofile.profile_macs(net, torch.randn(1, in_ch, *patch))
    cache[key] = 2 * int(macs)
    return cache[key]


def per_case(summary, ending):
    out = {}
    for c in summary["metric_per_case"]:
        vals = [m["Dice"] for m in c["metrics"].values() if m["Dice"] == m["Dice"]]
        if vals:
            out[os.path.basename(c["reference_file"])[: -len(ending)]] = round(100 * sum(vals) / len(vals), 2)
    return out


def main():
    warnings.filterwarnings("ignore", message="No handlers found")
    cache_path = os.path.join(OUT, "flops_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    data = {"datasets": [], "runs": []}
    for ds in DATASETS:
        patch, in_ch, dj = gather.patch_and_channels(ds)
        data["datasets"].append({"id": ds, "patch": patch, "in_ch": in_ch})
        for run_dir in sorted(glob.glob(os.path.join(VIT, ds, "nnUNetTrainerXTF_*"))):
            m = NAME.match(os.path.basename(run_dir))
            if not m:
                continue
            size, init, seed, epochs = m[1], m[2], int(m[3] or 0), int(m[4] or 100)
            sp = os.path.join(run_dir, "fold_0", "validation", "summary.json")
            summary = json.load(open(sp)) if os.path.exists(sp) else None
            stats_p = os.path.join(run_dir, "model_stats.json")
            data["runs"].append({
                "dataset": ds, "id": os.path.basename(run_dir).split("__")[0][len("nnUNetTrainerXTF_"):],
                "size": size, "init": init, "seed": seed, "epochs": epochs,
                "params": json.load(open(stats_p))["params_total"] if os.path.exists(stats_p) else None,
                "flops": vit_flops(ds, size, cache),
                "dice": round(100 * summary["foreground_mean"]["Dice"], 2) if summary else None,
                "cases": per_case(summary, dj["file_ending"]) if summary else None,
                "curves": gather.curves(run_dir),
                "status": "done" if summary else gather.status(run_dir, None, False),
                "pred_dir": os.path.join(run_dir, "fold_0", "validation"),
            })
    json.dump(cache, open(cache_path, "w"))
    json.dump(data, open(os.path.join(OUT, "vit_full.json"), "w"))
    print(f"{len(data['runs'])} transformer runs")


if __name__ == "__main__":
    main()
