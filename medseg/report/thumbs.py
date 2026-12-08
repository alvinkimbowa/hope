"""Small per-case test images and masks for the page's case viewer, one JSON file per dataset.

For every test case: the input image, the ground truth and the prediction of every run in
data_full.json that saved its test predictions; for the transformer runs in vit_full.json, the same
for their fold-0 validation cases (from imagesTr / labelsTr) in thumbs/vit_<dataset>.json. Images
are resized to at most SIZE px on the long side.
3D volumes (ACDC, BraTS) show the axial slice with the largest ground-truth area, the same slice
for every mask. Masks are grayscale PNGs holding label * 64, so the page reads labels back exactly
from the red channel. A rebuild only reads the runs a dataset's file does not hold yet.

Usage, from medseg/ after gather.py: $PYTHON report/thumbs.py
"""

import base64
import io
import json
import os

import numpy as np
import SimpleITK as sitk
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(os.path.dirname(HERE), "results", "report")
OUT = os.path.join(REPORT, "thumbs")
RAW = os.environ["nnUNet_raw"]
SIZE = 256
SHOWN_CHANNEL = {"Dataset137_BraTS2021": 3}  # FLAIR


def read(path):
    if path.endswith(".png"):
        return np.asarray(Image.open(path))
    if path.endswith(".npz"):
        return np.load(path)["seg"]
    return sitk.GetArrayFromImage(sitk.ReadImage(path))


def encode(arr, fmt, quality=None):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt, **({"quality": quality} if quality else {"optimize": True}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def to_uint8(x):
    lo, hi = np.percentile(x, (0.5, 99.5))
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def target_size(shape):
    h, w = shape
    s = min(1.0, SIZE / max(h, w))
    return max(1, round(w * s)), max(1, round(h * s))


def mask(arr, size):
    return encode((np.asarray(Image.fromarray(arr.astype(np.uint8)).resize(size, Image.NEAREST)) * 64).astype(np.uint8), "PNG")


def pred_path(pred_dir, case, ending):
    for p in (os.path.join(pred_dir, f"{case}.npz"), os.path.join(pred_dir, f"{case}{ending}")):
        if os.path.exists(p):
            return p
    return None


def build(ds, runs, split="Ts", name=None):
    dj = json.load(open(os.path.join(RAW, ds, "dataset.json")))
    ending, n_ch = dj["file_ending"], len(dj["channel_names"])
    path = os.path.join(OUT, f"{name or ds}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    runs = [r for r in runs if os.path.isdir(r["pred_dir"])]
    if split == "Ts":
        cases = sorted(f[: -len(ending)] for f in os.listdir(os.path.join(RAW, ds, "labelsTs")) if f.endswith(ending))
    else:
        cases = sorted({c for r in runs for c in (r["cases"] or {})})
    todo = [r for r in runs if not all(r["id"] in old.get(c, {}).get("pred", {}) for c in cases)]
    if not todo and old:
        return
    out = {}
    for case in cases:
        gt = read(os.path.join(RAW, ds, f"labels{split}", f"{case}{ending}"))
        z = int(np.argmax((gt > 0).reshape(gt.shape[0], -1).sum(1))) if gt.ndim == 3 else None
        take = (lambda a: np.squeeze(a)[z]) if z is not None else (lambda a: np.squeeze(a))
        g = take(gt)
        size = target_size(g.shape)
        entry = old.get(case)
        if entry is None:
            if n_ch == 3 and ds != "Dataset137_BraTS2021":
                img = np.stack([read(os.path.join(RAW, ds, f"images{split}", f"{case}_{c:04d}{ending}")) for c in range(3)], -1)
                img = np.squeeze(img)
            else:
                ch = SHOWN_CHANNEL.get(ds, 0)
                img = take(read(os.path.join(RAW, ds, f"images{split}", f"{case}_{ch:04d}{ending}")))
            img = img if img.dtype == np.uint8 else to_uint8(img.astype(np.float32))
            if img.ndim == 3 and img.shape[-1] != 3:
                img = img[..., 0]
            entry = {"img": encode(np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR)), "JPEG", 85),
                     "gt": mask(g, size), "slice": z, "pred": {}}
        for r in runs:
            if r["id"] in entry["pred"]:
                continue
            p = pred_path(r["pred_dir"], case, ending)
            if p is not None:
                entry["pred"][r["id"]] = mask(take(read(p)), size)
        out[case] = entry
    os.makedirs(OUT, exist_ok=True)
    tmp = path + ".tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, path)
    print(f"{ds}: {len(out)} cases, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    data = json.load(open(os.path.join(REPORT, "data_full.json")))
    for d in data["datasets"]:
        build(d["id"], [r for r in data["runs"] if r["dataset"] == d["id"]])
    vit = json.load(open(os.path.join(REPORT, "vit_full.json")))
    for d in vit["datasets"]:
        runs = [r for r in vit["runs"] if r["dataset"] == d["id"] and (r["seed"] == 0 or r["epochs"] == 1000)]
        build(d["id"], runs, split="Tr", name=f"vit_{d['id']}")


if __name__ == "__main__":
    main()
