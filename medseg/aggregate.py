"""Tabulate HOPE-core runs next to the XTinyU-Net width-scaling baselines.

Baselines are read from the XTinyU-Net results tree: every 2d_tinyN / 2d_xtinyN
run with a test results.csv (written by nntinyunet_orig/inference.py, the same
scorer `evaluate.py` uses). Writes results/summary.csv and prints a table.
"""

import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "results", "nnUNet_results")
XTINY = os.path.join(HERE, "..", "..", "xtinyunet", "data", "nnUNet_results", "nnunet")
DATASETS = ["Dataset301_busbra", "Dataset302_EchoNet-Dynamic", "Dataset309_FIVES", "Dataset306_ACDC",
            "Dataset137_BraTS2021"]


def read_test(run_dir):
    path = os.path.join(run_dir, "fold_0", "test", "results.csv")
    if not os.path.exists(path):
        return None, None
    rows = list(csv.reader(open(path)))
    header, last = rows[0], rows[-1]
    vals = dict(zip(header, last))
    try:
        return float(vals["dice"]), float(vals.get("hd95", "nan"))
    except (KeyError, ValueError):
        # A results.csv whose rows carry an extra "mean" label column.
        nums = [x for x in last if x.replace(".", "", 1).isdigit()]
        return (float(nums[0]), float(nums[2])) if len(nums) >= 3 else (None, None)


def read_val(run_dir):
    path = os.path.join(run_dir, "fold_0", "validation", "summary.json")
    if not os.path.exists(path):
        return None
    return 100 * json.load(open(path))["foreground_mean"]["Dice"]


def baselines(ds):
    out = []
    for run_dir in sorted(glob.glob(os.path.join(XTINY, ds, "nnUNetTrainer*__nnUNetPlans__2d*"))):
        trainer, _, cfg = os.path.basename(run_dir).split("__")
        epochs = 100 if trainer == "nnUNetTrainer_100epochs" else 1000 if trainer == "nnUNetTrainer" else None
        if epochs is None:
            continue
        params = None
        analysis = os.path.join(run_dir, "model_analysis.json")
        if os.path.exists(analysis):
            params = json.load(open(analysis))["parameters"]["total"]
        dice, hd95 = read_test(run_dir)
        if dice is not None:
            out.append({"dataset": ds, "run": f"xtiny:{cfg}", "epochs": epochs, "params": params,
                        "test_dice": dice, "test_hd95": hd95, "val_dice": read_val(run_dir)})
    return out


def ours(ds):
    out = []
    for run_dir in sorted(glob.glob(os.path.join(OURS, ds, "*"))):
        summary = os.path.join(run_dir, "model_summary.json")
        if not os.path.exists(summary):
            continue
        s = json.load(open(summary))
        dice, hd95 = read_test(run_dir)
        out.append({"dataset": ds, "run": os.path.basename(run_dir), "epochs": s["config"]["epochs"],
                    "params": s["params_total"], "test_dice": dice, "test_hd95": hd95,
                    "val_dice": read_val(run_dir)})
    return out


def main():
    rows = []
    for ds in DATASETS:
        rows += baselines(ds) + ours(ds)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def fmt(x, nd=2):
        return "-" if x is None else f"{x:.{nd}f}"

    for ds in DATASETS:
        print(f"\n{ds}")
        for r in sorted((r for r in rows if r["dataset"] == ds), key=lambda r: (r["epochs"], r["params"] or 0)):
            print(f"  {r['run']:<34} ep={r['epochs']:<5} params={r['params'] or '-':<9} "
                  f"test={fmt(r['test_dice'])} hd95={fmt(r['test_hd95'])} val={fmt(r['val_dice'])}")


if __name__ == "__main__":
    main()
