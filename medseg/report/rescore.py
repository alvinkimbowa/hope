"""Per-case test Dice of saved XTinyU-Net predictions whose image-wise CSV holds no rows.

Scores each prediction in <run>/fold_0/test/<dataset>/preds against labelsTs with the same
conversion and MONAI DiceMetric settings as nntinyunet_orig's evaluate_and_save_streaming, and
writes results/report/rescored/<dataset>__<run folder>.csv (image_id,dice).

Usage, from medseg/: $PYTHON report/rescore.py <run folder> [<run folder> ...]
"""

import csv
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "report", "rescored")
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "nntinyunet_orig"))


def load_scorer():
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    for mod, names in (("nnunetv2.inference.variants", ()),
                       ("nnunetv2.inference.variants.MonaiPredictors", ("UNETRPredictor", "UNetPlusPlusPredictor")),
                       ("nnunetv2.inference.variants.UNeXtPredictor", ("UNeXtPredictor",))):
        if mod not in sys.modules:
            stub = types.ModuleType(mod)
            for n in names:
                setattr(stub, n, nnUNetPredictor)
            sys.modules[mod] = stub
    import inference
    return inference


def rescore(xt, run_dir):
    from monai.metrics import DiceMetric
    from nnunetv2.paths import nnUNet_raw
    ds = os.path.basename(os.path.dirname(run_dir.rstrip("/")))
    raw = xt.load_dataset_json(nnUNet_raw, ds)
    multi = xt.infer_multilabel_from_dataset_json(raw)
    regions = xt.build_multilabel_region_defs(raw) if multi else []
    n_cls = len(raw["labels"])
    ending = raw["file_ending"]
    pred_dir = os.path.join(run_dir, "fold_0", "test", ds, "preds")
    metric = DiceMetric(include_background=False, reduction="mean", ignore_empty=False)
    rows = []
    for name in sorted(os.listdir(pred_dir)):
        if not name.endswith(ending):
            continue
        case = name[: -len(ending)]
        pred = np.squeeze(xt.load_label_array(os.path.join(pred_dir, name)))
        label = np.squeeze(xt.load_label_array(os.path.join(nnUNet_raw, ds, "labelsTs", name)))
        if pred.shape != label.shape:
            label = xt.align_label_to_prediction_shape(label, pred)
            if label is None:
                continue
        if multi:
            p, t = xt.convert_to_multilabel_tensors(pred, label, regions, include_background=True)
        else:
            p, t = xt.convert_to_multiclass_onehot_tensors(pred, label, n_cls)
        metric.reset()
        metric(p, t)
        rows.append((case, round(float(metric.aggregate().item() * 100), 2)))
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"{ds}__{os.path.basename(run_dir.rstrip('/'))}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "dice"])
        w.writerows(rows)
    print(f"{out}: {len(rows)} cases, mean {np.mean([r[1] for r in rows]):.2f}")


if __name__ == "__main__":
    scorer = load_scorer()
    for run in sys.argv[1:]:
        rescore(scorer, os.path.abspath(run))
