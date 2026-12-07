"""Compress DINOv3 ViT-S/16 into an XTinyFormer encoder (width d', 3 heads, MLP 4d', 12 blocks).

The compressed encoder is a drop-in initialisation for xtinyformer's `ViTEncoder`; only its weights
differ from a run trained from scratch. Every step keeps as much of the teacher's function, measured
on the target dataset's training patches, as the smaller shapes allow:

  Residual stream. LayerNorm affines are folded into the layers that read them and LayerScale into
  the layers that write, and every write is centred, so the stream has zero channel mean and each
  LayerNorm reduces to x * sqrt(d) / |x|. The stream is then read through the top d'-1 principal
  directions of its second moment (pooled over all blocks), embedded in the d'-dim space orthogonal
  to the all-ones vector. The student's own LayerNorm therefore sees zero-mean input and computes the
  same normalisation, up to the variance the dropped directions held.

  Attention. The 3 heads whose outputs carry the most energy are kept. Query/key dimensions are
  those whose RoPE period the student uses (both families set periods as 100^(2i/(D/2)), so the
  student's periods are a subset of the teacher's) and logits are rescaled for the smaller head
  dimension, so the kept heads' attention patterns are reproduced for the kept dimensions. Each
  head's value-output map is replaced by its best rank-(d'/3) approximation under the input
  covariance; the value bias moves into the output bias (attention rows sum to 1), and the mean
  output of dropped heads goes there too.

  MLP. Hidden neurons are ranked by HOPE's centred capacity, |w_out| * std(GELU(h)), and the top 4d'
  kept; the mean output of the dropped ones is folded into the output bias.

`mode="random"` builds the control: the same shapes with random heads, random neurons and a random
orthonormal residual basis, through the same mapping.

Usage (xtinyformer's venv, nnU-Net paths set):
  python vit/hope_vit.py <dataset id> <config, e.g. XT-24> [--mode hope|random] [--check]
writes vit/inits/<dataset>_<config>_<mode>.pt
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECTS = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PROJECTS, "xtinyformer", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "medseg"))

from vit_ladder import ladder  # noqa: E402
from vit_seg import ViTEncoder  # noqa: E402

TEACHER = os.path.join(PROJECTS, "dinov3", "ckpts", "dinov3_vits16_pretrain_lvd1689m.pth")
D, HEADS, HD, DEPTH, PREFIX = 384, 6, 64, 12, 5
EPS = 1e-5


def load_teacher(in_ch):
    sd = {k: v.double() for k, v in torch.load(TEACHER, map_location="cpu").items()}
    w = sd["patch_embed.proj.weight"].sum(1, keepdim=True).repeat(1, in_ch, 1, 1) / in_ch
    t = {"pe_w": w, "pe_b": sd["patch_embed.proj.bias"],
         "tokens": torch.cat([sd["cls_token"][0], sd["storage_tokens"][0]]),
         "periods": sd["rope_embed.periods"], "norm_w": sd["norm.weight"], "norm_b": sd["norm.bias"]}
    blocks = []
    for i in range(DEPTH):
        p = f"blocks.{i}."
        mask = torch.nan_to_num(sd[p + "attn.qkv.bias_mask"], nan=1.0)
        blocks.append({
            "n1w": sd[p + "norm1.weight"], "n1b": sd[p + "norm1.bias"],
            "qkv_w": sd[p + "attn.qkv.weight"], "qkv_b": sd[p + "attn.qkv.bias"] * mask,
            "o_w": sd[p + "attn.proj.weight"], "o_b": sd[p + "attn.proj.bias"], "ls1": sd[p + "ls1.gamma"],
            "n2w": sd[p + "norm2.weight"], "n2b": sd[p + "norm2.bias"],
            "f1_w": sd[p + "mlp.fc1.weight"], "f1_b": sd[p + "mlp.fc1.bias"],
            "f2_w": sd[p + "mlp.fc2.weight"], "f2_b": sd[p + "mlp.fc2.bias"], "ls2": sd[p + "ls2.gamma"]})
    t["blocks"] = blocks
    return t


def rope(periods, h, w):
    ys = (torch.arange(h, dtype=torch.float64) + 0.5) / h * 2 - 1
    xs = (torch.arange(w, dtype=torch.float64) + 0.5) / w * 2 - 1
    coords = torch.stack(torch.meshgrid(ys, xs, indexing="ij"), -1).reshape(-1, 2)
    ang = (2 * math.pi * coords[:, :, None] / periods[None, None, :]).flatten(1).repeat(1, 2)
    return ang.sin(), ang.cos()


def rot(t, sin, cos):
    pre, pat = t[..., :PREFIX, :], t[..., PREFIX:, :]
    a, b = pat.chunk(2, -1)
    return torch.cat([pre, pat * cos + torch.cat([-b, a], -1) * sin], -2)


def ln(x, w=None, b=None):
    y = F.layer_norm(x, x.shape[-1:], eps=EPS)
    return y if w is None else y * w + b


class Stats:
    """Accumulates first and second moments over tokens."""

    def __init__(self):
        self.n, self.s1, self.s2 = 0, 0, 0

    def add(self, x, second=True):
        x = x.reshape(-1, x.shape[-1])
        self.n += x.shape[0]
        self.s1 = self.s1 + x.sum(0)
        if second:
            self.s2 = self.s2 + x.T @ x

    @property
    def mean(self):
        return self.s1 / self.n

    @property
    def moment(self):
        return self.s2 / self.n


def teacher_forward(t, img, probe=None):
    """DINOv3 ViT-S forward on a batch of images (float64). `probe(i, name, tensor)` sees the residual
    input of block i ("x"), per-head attention outputs before the projection ("heads", B x H x N x 64)
    and MLP hidden activations ("act")."""
    x = F.conv2d(img, t["pe_w"], t["pe_b"], stride=16)
    b, _, h, w = x.shape
    x = torch.cat([t["tokens"][None].expand(b, -1, -1), x.flatten(2).transpose(1, 2)], 1)
    sin, cos = rope(t["periods"], h, w)
    for i, blk in enumerate(t["blocks"]):
        if probe:
            probe(i, "x", x)
        z = ln(x, blk["n1w"], blk["n1b"])
        q, k, v = (z @ blk["qkv_w"].T + blk["qkv_b"]).reshape(b, -1, 3, HEADS, HD).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(rot(q, sin, cos), rot(k, sin, cos), v)
        if probe:
            probe(i, "heads", o)
        x = x + blk["ls1"] * (o.transpose(1, 2).reshape(b, -1, D) @ blk["o_w"].T + blk["o_b"])
        a = F.gelu(ln(x, blk["n2w"], blk["n2b"]) @ blk["f1_w"].T + blk["f1_b"])
        if probe:
            probe(i, "act", a)
        x = x + blk["ls2"] * (a @ blk["f2_w"].T + blk["f2_b"])
    if probe:
        probe(DEPTH, "x", x)
    return x


def patches(dataset, in_ch, n, seed=0):
    from target_bn import _patches
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
    name = maybe_convert_to_dataset_name(int(dataset))
    patch = load_json(os.path.join(nnUNet_preprocessed, name, "nnUNetPlans.json"))["configurations"]["2d"]["patch_size"]
    x = torch.as_tensor(np.asarray(_patches(name, patch, n, seed)), dtype=torch.float64)
    ph, pw = (-x.shape[-2]) % 16, (-x.shape[-1]) % 16
    return name, F.pad(x, (0, pw, 0, ph))


def compress(t, imgs, cfg, mode="hope", seed=0, batch=8):
    """mode picks the residual basis and the head/value/neuron selections: hope (PCA basis, HOPE
    selections), random (both random), rbasis (random basis, HOPE selections), rsel (PCA basis,
    random selections), rheads / rmlp (PCA basis and HOPE selections except random heads with their
    value/output maps, or random MLP neurons) or corr (basis from the PCA of the per-dimension standardised stream, so a few
    very large dimensions cannot take most of the basis; HOPE selections)."""
    d2, h2 = cfg.dim, cfg.dim // cfg.heads
    rand_basis = mode in ("random", "rbasis")
    rand_heads = mode in ("random", "rsel", "rheads")
    rand_mlp = mode in ("random", "rsel", "rmlp")
    n_freq = h2 // 4
    g = torch.Generator().manual_seed(seed)
    P = torch.eye(D, dtype=torch.float64) - 1.0 / D

    # Pass 1: second moment of the centred residual stream, pooled over all block inputs and the output.
    res = Stats()
    for s in range(0, len(imgs), batch):
        teacher_forward(t, imgs[s:s + batch], lambda i, k, v: res.add(v @ P) if k == "x" else None)
    if rand_basis:
        Q = torch.linalg.qr(P @ torch.randn(D, d2 - 1, generator=g, dtype=torch.float64))[0]
    elif mode == "corr":
        sd = res.moment.diagonal().clamp_min(1e-12).sqrt()
        evals, evecs = torch.linalg.eigh(res.moment / sd[:, None] / sd[None, :])
        Q = torch.linalg.qr(P @ evecs[:, torch.argsort(evals, descending=True)[: d2 - 1]])[0]
        kept_var = float((Q.T @ res.moment @ Q).trace() / res.moment.trace())
    else:
        evals, evecs = torch.linalg.eigh(res.moment)
        Q = evecs[:, torch.argsort(evals, descending=True)[: d2 - 1]]
        kept_var = float(evals.sort(descending=True).values[: d2 - 1].sum() / evals.sum())
    ones = torch.ones(d2, 1, dtype=torch.float64) / math.sqrt(d2)
    U = torch.linalg.qr(torch.cat([ones, torch.randn(d2, d2 - 1, generator=g, dtype=torch.float64)], 1))[0][:, 1:]
    M = U @ Q.T @ P                                # writes: teacher residual -> student residual
    R = math.sqrt(D / d2) * Q @ U.T                # reads: student LayerNorm output -> teacher LayerNorm output

    # Pass 2: per-block statistics of what the student will see.
    head_e = torch.zeros(DEPTH, HEADS, dtype=torch.float64)
    head_mean = torch.zeros(DEPTH, HEADS, D, dtype=torch.float64)
    act = [Stats() for _ in range(DEPTH)]
    zin = [Stats() for _ in range(DEPTH)]
    n_tok = [0] * DEPTH

    def probe(i, kind, v):
        if i == DEPTH:
            return
        blk = t["blocks"][i]
        if kind == "x":
            xs = v @ M.T
            zin[i].add(F.layer_norm(xs, (d2,), eps=EPS))
        elif kind == "heads":
            for hh in range(HEADS):
                out = v[:, hh] @ (M @ (blk["ls1"][:, None] * blk["o_w"][:, hh * HD:(hh + 1) * HD])).T
                head_e[i, hh] += out.pow(2).sum()
                head_mean[i, hh] += (v[:, hh].reshape(-1, HD).sum(0) @ blk["o_w"][:, hh * HD:(hh + 1) * HD].T) * blk["ls1"]
            n_tok[i] += v.shape[0] * v.shape[2]
        elif kind == "act":
            act[i].add(v, second=False)
            act[i].s2 = act[i].s2 + v.reshape(-1, v.shape[-1]).pow(2).sum(0)

    for s in range(0, len(imgs), batch):
        teacher_forward(t, imgs[s:s + batch], probe)

    state = {}
    state["patch_embed.weight"] = torch.einsum("od,dchw->ochw", M, t["pe_w"])
    state["patch_embed.bias"] = M @ t["pe_b"]
    tok = t["tokens"] @ M.T
    state["cls_token"], state["reg_tokens"] = tok[None, :1], tok[None, 1:]
    i_freq = [round(j * (HD // 4) / n_freq) for j in range(n_freq)]
    assert torch.allclose(t["periods"][i_freq], 100.0 ** (2 * torch.arange(n_freq, dtype=torch.float64) / (h2 // 2)), rtol=5e-3)
    qk_dims = [16 * blk_ + i for blk_ in range(4) for i in i_freq]
    log = {"kept_variance": None if rand_basis else kept_var, "heads": [], "mlp_capacity_kept": []}
    for i, blk in enumerate(t["blocks"]):
        p = f"blocks.{i}."
        Wq, Wk, Wv = blk["qkv_w"].chunk(3)
        bq, bk, bv = blk["qkv_b"].chunk(3)
        # LayerNorm affine folded into the readers, which then read the student's normalised stream.
        rd = lambda W: W @ torch.diag(blk["n1w"]) @ R  # noqa: E731
        heads = (torch.randperm(HEADS, generator=g)[: cfg.heads] if rand_heads
                 else torch.argsort(head_e[i], descending=True)[: cfg.heads]).sort().values.tolist()
        log["heads"].append(heads)
        scale = math.sqrt(math.sqrt(h2 / HD))     # split between q and k: logits keep the teacher's scale
        cov = zin[i].moment
        evals, evecs = torch.linalg.eigh(cov)
        root = evecs @ torch.diag(evals.clamp_min(1e-12).sqrt()) @ evecs.T
        iroot = evecs @ torch.diag(evals.clamp_min(1e-12).rsqrt()) @ evecs.T
        qw, kw, vw, qb, kb, vb, ow = [], [], [], [], [], [], []
        o_bias = M @ (blk["ls1"] * blk["o_b"])
        for hh in range(HEADS):
            sl = slice(hh * HD, (hh + 1) * HD)
            Wo_h = M @ (blk["ls1"][:, None] * blk["o_w"][:, sl])
            bv_h = Wv[sl] @ blk["n1b"] + bv[sl]
            if hh not in heads:
                o_bias = o_bias + M @ head_mean[i, hh] / max(n_tok[i], 1)
                continue
            dims = [hh * HD + j for j in qk_dims]
            qw.append(scale * rd(Wq[dims]))
            qb.append(scale * (Wq[dims] @ blk["n1b"] + bq[dims]))
            kw.append(scale * rd(Wk[dims]))
            kb.append(scale * (Wk[dims] @ blk["n1b"] + bk[dims]))
            C = Wo_h @ rd(Wv[sl])
            if rand_heads:
                Uc, Sc, Vc = torch.linalg.svd(C)
                pick = torch.randperm(len(Sc), generator=g)[:h2]
                A, B = Uc[:, pick] * Sc[pick], Vc[pick]
            else:
                Uc, Sc, Vc = torch.linalg.svd(C @ root)
                A, B = Uc[:, :h2] * Sc[:h2], Vc[:h2] @ iroot
            vw.append(B)
            vb.append(torch.zeros(h2, dtype=torch.float64))
            ow.append(A)
            o_bias = o_bias + Wo_h @ bv_h
        state[p + "attn.qkv.weight"] = torch.cat(qw + kw + vw)
        state[p + "attn.qkv.bias"] = torch.cat(qb + kb + vb)
        state[p + "attn.proj.weight"] = torch.cat(ow, 1)
        state[p + "attn.proj.bias"] = o_bias
        # MLP: HOPE centred capacity of each hidden neuron in the student's residual basis.
        mean = act[i].mean
        std = (act[i].s2 / act[i].n - mean ** 2).clamp_min(0).sqrt()
        Wout = M @ (blk["ls2"][:, None] * blk["f2_w"])
        cap = Wout.norm(dim=0) * std
        hidden = cfg.ffn_hidden
        keep = (torch.randperm(len(cap), generator=g)[:hidden] if rand_mlp
                else torch.argsort(cap, descending=True)[:hidden]).sort().values
        drop = torch.ones(len(cap), dtype=torch.bool)
        drop[keep] = False
        log["mlp_capacity_kept"].append(float(cap[keep].pow(2).sum() / cap.pow(2).sum()))
        state[p + "mlp.fc1.weight"] = blk["f1_w"][keep] @ torch.diag(blk["n2w"]) @ R
        state[p + "mlp.fc1.bias"] = (blk["f1_w"] @ blk["n2b"] + blk["f1_b"])[keep]
        state[p + "mlp.fc2.weight"] = Wout[:, keep]
        state[p + "mlp.fc2.bias"] = M @ (blk["ls2"] * blk["f2_b"]) + Wout[:, drop] @ mean[drop]
        for nm in ("norm1", "norm2"):
            state[p + nm + ".weight"] = torch.ones(d2, dtype=torch.float64)
            state[p + nm + ".bias"] = torch.zeros(d2, dtype=torch.float64)
        state[p + "ls1.gamma"] = torch.ones(d2, dtype=torch.float64)
        state[p + "ls2.gamma"] = torch.ones(d2, dtype=torch.float64)
    state["norm.weight"] = torch.ones(d2, dtype=torch.float64)
    state["norm.bias"] = torch.zeros(d2, dtype=torch.float64)
    return {k: v.float() for k, v in state.items()}, log, (M, R)


def check(t, state, cfg, imgs, M):
    """Cosine similarity between the teacher's final normalised tokens and the student's, mapped back
    into the teacher's residual space, so variance a residual basis drops counts against it."""
    enc = ViTEncoder(cfg, imgs.shape[1]).double().eval()
    missing, unexpected = enc.load_state_dict({k: v.double() for k, v in state.items()}, strict=False)
    assert not unexpected and all("tap" in k for k in missing), (missing, unexpected)
    with torch.no_grad():
        for blk in enc.blocks:
            blk.norm1.eps = blk.norm2.eps = EPS
        enc.norm.eps = EPS
        x = imgs[:8]
        s = enc(x).flatten(2).transpose(1, 2)
        ref = teacher_forward(t, x)[:, PREFIX:]
        P = torch.eye(D, dtype=torch.float64) - 1.0 / D
        cos = F.cosine_similarity(s @ M, ref @ P, dim=-1)
    return float(cos.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("config")
    ap.add_argument("--mode", default="hope", choices=["hope", "random", "rbasis", "rsel", "rheads", "rmlp", "corr"])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cfg = {c.name: c for c in ladder()}[a.config]
    torch.set_num_threads(8)
    name, imgs = patches(a.dataset, None, a.n, a.seed)
    in_ch = imgs.shape[1]
    t = load_teacher(in_ch)
    state, log, (M, R) = compress(t, imgs, cfg, a.mode, a.seed)
    if a.check:
        log["cosine_to_teacher"] = check(t, state, cfg, imgs, M)
    os.makedirs(os.path.join(HERE, "inits"), exist_ok=True)
    out = os.path.join(HERE, "inits", f"{name}_{a.config}_{a.mode}{'' if a.seed == 0 else f'_s{a.seed}'}.pt")
    torch.save({"state": state, "log": log, "config": a.config, "mode": a.mode, "write_map": M.float()}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(out, {k: v for k, v in log.items() if k != "heads"})


if __name__ == "__main__":
    main()
