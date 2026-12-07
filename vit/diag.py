"""Score every compressed init in vit/inits against its teacher on images it was not built from.

For each <dataset>_<config>_<mode>.pt, the cosine between the teacher's final normalised tokens and
the student's (mapped back into teacher space by the init's write map), over 8 patches drawn with a
different seed from the 128 the init was built on. Writes vit/inits/diag.json.

Usage: python vit/diag.py
"""
import glob
import json
import os
import re

import torch

from hope_vit import HERE, check, compress, ladder, load_teacher, patches

if __name__ == "__main__":
    torch.set_num_threads(8)
    out_path = os.path.join(HERE, "inits", "diag.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    cfgs = {c.name: c for c in ladder()}
    by_ds = {}
    for p in sorted(glob.glob(os.path.join(HERE, "inits", "Dataset*_XT-*_*.pt"))):
        m = re.match(r"(Dataset(\d+)_.+)_(XT-\d+)_(hope|random|rbasis|rsel|rheads|rmlp|corr)(_s\d+)?\.pt$", os.path.basename(p))
        if m and os.path.basename(p) not in out:
            by_ds.setdefault(m[2], []).append((p, m[3], m[4]))
    for ds, items in by_ds.items():
        name, imgs = patches(ds, None, 8, seed=1)
        t = load_teacher(imgs.shape[1])
        build = None
        for p, cfg, mode in items:
            d = torch.load(p, map_location="cpu", weights_only=False)
            if "write_map" in d:
                M = d["write_map"].double()
            else:
                # inits saved without their write map: rebuild it from the same 128 patches and check
                # that the rebuild reproduces the saved weights
                if build is None:
                    build = patches(ds, None, 128, 0)[1]
                state, _, (M, _) = compress(t, build, cfgs[cfg], mode, 0)
                err = max(float((state[k].float() - v.float()).abs().max()) for k, v in d["state"].items())
                print(os.path.basename(p), "rebuilt write map, max weight difference", err, flush=True)
            cos = check(t, d["state"], cfgs[cfg], imgs, M.double())
            out[os.path.basename(p)] = {"cosine_to_teacher": cos, **{k: v for k, v in d["log"].items() if k == "kept_variance"}}
            print(os.path.basename(p), round(cos, 3), flush=True)
            json.dump(out, open(out_path, "w"), indent=1)
