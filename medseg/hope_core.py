"""Extract a compact "HOPE core" encoder from a pretrained ResNet-50.

The pipeline has three data-free steps:

1. Residual-stream (ambient) channel selection. HOPE compresses only the
   internal neurons of bottleneck blocks; the stem and the per-stage residual
   streams (64/256/512/1024/2048 channels) are untouched and alone exceed
   2.8M parameters. Each ambient channel is scored with HOPE's centred capacity
   ||f_k|| = ||w_out,k|| sqrt(v_k): v_k is the variance of the channel after its
   ReLU under HOPE's Gaussian surrogate, and w_out,k concatenates every
   pretrained consumer weight that reads the channel. Within a stage the stream
   is shared by all blocks, so the surrogate pre-activation of block b is
   N(mean_{b-1} + beta_3, var_{b-1} + gamma_3^2) (the incoming stream and the
   block's last BN treated as independent), and the stage score sums the
   capacities over the stage's block outputs. The top-k channels are kept and
   the running means of the consumer BNs absorb the removed channels' means,
   as HOPE's prune does.
2. HOPE (`hope.hope_encode`) runs to completion on the restricted network,
   ranking internal neurons, merges and block evictions against the kept
   stream.
3. The curriculum is decoded to the latest step whose compact parameter count
   fits the budget, and the surviving neurons are sliced into dense tensors.

Weights move between torchvision layout (out, in, h, w) and the Keras layout
HOPE reads (h, w, in, out) under Keras ResNet-50 layer names.
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hope  # noqa: E402

BLOCKS_PER_STAGE = {2: 3, 3: 4, 4: 6, 5: 3}
BN_KEYS = (("weight", "gamma"), ("bias", "beta"), ("running_mean", "moving_mean"),
           ("running_var", "moving_variance"))


def torchvision_to_keras(sd):
    """torchvision ResNet-50 state dict -> {Keras weight path: float32 array}."""
    w = {}

    def conv(tname, kname):
        w[f"{kname}/kernel"] = sd[f"{tname}.weight"].permute(2, 3, 1, 0).numpy().astype(np.float32).copy()

    def bn(tname, kname):
        for t, k in BN_KEYS:
            w[f"{kname}/{k}"] = sd[f"{tname}.{t}"].numpy().astype(np.float32).copy()

    conv("conv1", "conv1_conv")
    bn("bn1", "conv1_bn")
    for stage, nblocks in BLOCKS_PER_STAGE.items():
        for b in range(nblocks):
            t = f"layer{stage - 1}.{b}"
            k = f"conv{stage}_block{b + 1}"
            for j in (1, 2, 3):
                conv(f"{t}.conv{j}", f"{k}_{j}_conv")
                bn(f"{t}.bn{j}", f"{k}_{j}_bn")
            if b == 0:
                conv(f"{t}.downsample.0", f"{k}_0_conv")
                bn(f"{t}.downsample.1", f"{k}_0_bn")
    w["predictions/kernel"] = sd["fc.weight"].numpy().T.astype(np.float32).copy()
    return w


def _relu_moments(mean, std):
    std = np.abs(std)
    m = np.array([hope.relu_mean_scalar(s, b) for s, b in zip(std, mean)])
    v = hope.relu_variance(std, mean)
    return m, v


def _consumer_columns(w, stage, block):
    """Pretrained kernels that read the output of (stage, block), as (name, kernel) pairs.

    block 0 denotes the stem output (read by conv2_block1). The output of a stage's
    last block is read by the next stage's first block, and conv5's by the classifier.
    """
    nb = BLOCKS_PER_STAGE.get(stage)
    if block == 0 or block == nb:
        nxt = 2 if block == 0 else stage + 1
        if nxt > 5:
            return [("predictions", w["predictions/kernel"][None, None])]
        return [(f"conv{nxt}_block1_1_conv", w[f"conv{nxt}_block1_1_conv/kernel"]),
                (f"conv{nxt}_block1_0_conv", w[f"conv{nxt}_block1_0_conv/kernel"])]
    return [(f"conv{stage}_block{block + 1}_1_conv", w[f"conv{stage}_block{block + 1}_1_conv/kernel"])]


def _out_norm(cols):
    return np.sqrt(sum(np.sum(k.astype(np.float64) ** 2, axis=(0, 1, 3)) for _, k in cols))


def _save_atomic(obj, path):
    # Concurrent runs share the cache; a reader must never see a half-written file.
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def ambient_scores(w):
    """Capacity score and post-ReLU mean of every ambient channel of the stem and of each stage."""
    scores, means = {}, {}
    g, b = w["conv1_bn/gamma"].astype(np.float64), w["conv1_bn/beta"].astype(np.float64)
    m, v = _relu_moments(b, g)
    scores[1] = _out_norm(_consumer_columns(w, 1, 0)) * np.sqrt(v)
    means[1] = m
    for stage, nb in BLOCKS_PER_STAGE.items():
        k1 = f"conv{stage}_block1"
        mean = w[f"{k1}_0_bn/beta"].astype(np.float64) + w[f"{k1}_3_bn/beta"].astype(np.float64)
        var = w[f"{k1}_0_bn/gamma"].astype(np.float64) ** 2 + w[f"{k1}_3_bn/gamma"].astype(np.float64) ** 2
        total = 0.0
        for blk in range(1, nb + 1):
            if blk > 1:
                kb = f"conv{stage}_block{blk}"
                mean = m + w[f"{kb}_3_bn/beta"].astype(np.float64)
                var = v + w[f"{kb}_3_bn/gamma"].astype(np.float64) ** 2
            m, v = _relu_moments(mean, np.sqrt(var))
            total = total + _out_norm(_consumer_columns(w, stage, blk)) * np.sqrt(v)
        scores[stage] = total
        means[stage] = m
    return scores, means


def _compensate(w, conv, removed, removed_means):
    """Absorb the mean of removed 1x1-consumer inputs into the consumer BN running mean."""
    kernel = w[f"{conv}/kernel"]
    bn = conv.replace("_conv", "_bn")
    shift = np.einsum("k,ko->o", removed_means, kernel[0, 0, removed, :].astype(np.float64))
    w[f"{bn}/moving_mean"] = (w[f"{bn}/moving_mean"] - shift).astype(np.float32)


def restrict_ambient(w, widths, depth, mode="hope", seed=0):
    """Keep `widths[s]` ambient channels of the stem (s=1) and of stages 2..depth.

    mode "hope" keeps the top-capacity channels; "random" keeps a random subset of the
    same size (the selection control). Returns the restricted Keras dict and the kept
    index of every stream.
    """
    scores, means = ambient_scores(w)
    rng = np.random.default_rng(seed)
    keep = {}
    for s in range(1, depth + 1):
        n = len(scores[s])
        if mode == "hope":
            idx = np.sort(np.argsort(-scores[s])[: widths[s]])
        else:
            idx = np.sort(rng.choice(n, widths[s], replace=False))
        keep[s] = idx

    out = {k: v.copy() for k, v in w.items()
           if k.startswith("conv1_") or any(k.startswith(f"conv{s}_") for s in range(2, depth + 1))}

    def removed(s):
        return np.setdiff1d(np.arange(len(scores[s])), keep[s])

    # The consumers' BN means absorb the removed inputs before any slicing.
    for s in range(1, depth + 1):
        r = removed(s)
        if s == 1:
            consumers = ["conv2_block1_1_conv", "conv2_block1_0_conv"]
        else:
            consumers = [f"conv{s}_block{b}_1_conv" for b in range(2, BLOCKS_PER_STAGE[s] + 1)]
            if s + 1 <= depth:
                consumers += [f"conv{s + 1}_block1_1_conv", f"conv{s + 1}_block1_0_conv"]
        for c in consumers:
            _compensate(out, c, r, means[s][r])

    def slice_out(layer, idx):
        out[f"{layer}_conv/kernel"] = out[f"{layer}_conv/kernel"][..., idx].copy()
        for _, k in BN_KEYS:
            out[f"{layer}_bn/{k}"] = out[f"{layer}_bn/{k}"][idx].copy()

    def slice_in(layer, idx):
        out[f"{layer}_conv/kernel"] = out[f"{layer}_conv/kernel"][:, :, idx, :].copy()

    slice_out("conv1", keep[1])
    for s in range(2, depth + 1):
        prev = keep[s - 1]
        for b in range(1, BLOCKS_PER_STAGE[s] + 1):
            p = f"conv{s}_block{b}"
            slice_in(f"{p}_1", prev if b == 1 else keep[s])
            slice_out(f"{p}_3", keep[s])
            if b == 1:
                slice_in(f"{p}_0", prev)
                slice_out(f"{p}_0", keep[s])
    return out, keep


def _alive(w, layer):
    k = w[f"{layer}_conv/kernel"]
    alive = (np.abs(k).reshape(-1, k.shape[-1]).sum(0) > 0)
    for _, key in BN_KEYS:
        alive |= w[f"{layer}_bn/{key}"] != 0
    return np.flatnonzero(alive)


def compact_spec(w, depth):
    """Layer widths of the network held in Keras dict `w`, with dead neurons removed."""
    spec = {"stem": int(w["conv1_conv/kernel"].shape[-1]), "stages": []}
    for s in range(2, depth + 1):
        blocks = []
        for b in range(1, BLOCKS_PER_STAGE[s] + 1):
            p = f"conv{s}_block{b}"
            m1, m2 = len(_alive(w, f"{p}_1")), len(_alive(w, f"{p}_2"))
            blocks.append({"mid1": m1, "mid2": m2, "evicted": bool(m1 == 0 or m2 == 0)})
        spec["stages"].append({"ambient": int(w[f"conv{s}_block1_3_conv/kernel"].shape[-1]),
                               "blocks": blocks})
    return spec


def encoder_params(spec, in_ch=1):
    """Trainable parameters (conv weights + BN affine) of the compact encoder."""
    c0 = spec["stem"]
    n = 49 * in_ch * c0 + 2 * c0
    a_prev = c0
    for st in spec["stages"]:
        a = st["ambient"]
        n += a_prev * a + 2 * a
        for blk in st["blocks"]:
            if blk["evicted"]:
                n += a
            else:
                m1, m2 = blk["mid1"], blk["mid2"]
                n += (a_prev if blk is st["blocks"][0] else a) * m1 + 2 * m1
                n += 9 * m1 * m2 + 2 * m2 + m2 * a + 2 * a
        a_prev = a
    return n


def to_torch_state(w, spec, depth):
    """Dense torch tensors of the compact encoder, named as in `model.CompactResNet`."""
    sd = {}

    def put_conv(name, kernel):
        sd[f"{name}.weight"] = torch.from_numpy(np.ascontiguousarray(kernel.transpose(3, 2, 0, 1)))

    def put_bn(name, layer, idx):
        for t, k in BN_KEYS:
            sd[f"{name}.{t}"] = torch.from_numpy(w[f"{layer}_bn/{k}"][idx].copy())

    stem_idx = np.arange(spec["stem"])
    put_conv("stem.conv", w["conv1_conv/kernel"])
    put_bn("stem.bn", "conv1", stem_idx)
    for si, s in enumerate(range(2, depth + 1)):
        amb = np.arange(spec["stages"][si]["ambient"])
        for b in range(1, BLOCKS_PER_STAGE[s] + 1):
            p, name = f"conv{s}_block{b}", f"stages.{si}.{b - 1}"
            blk = spec["stages"][si]["blocks"][b - 1]
            if b == 1:
                put_conv(f"{name}.proj.conv", w[f"{p}_0_conv/kernel"])
                put_bn(f"{name}.proj.bn", f"{p}_0", amb)
            g, beta = w[f"{p}_3_bn/gamma"], w[f"{p}_3_bn/beta"]
            mu, var = w[f"{p}_3_bn/moving_mean"], w[f"{p}_3_bn/moving_variance"]
            if blk["evicted"]:
                sd[f"{name}.bias"] = torch.from_numpy(
                    (beta - g * mu / np.sqrt(np.maximum(var, 0) + hope.BN_EPSILON)).astype(np.float32))
                continue
            i1, i2 = _alive(w, f"{p}_1"), _alive(w, f"{p}_2")
            put_conv(f"{name}.conv1", w[f"{p}_1_conv/kernel"][..., i1])
            put_bn(f"{name}.bn1", f"{p}_1", i1)
            put_conv(f"{name}.conv2", w[f"{p}_2_conv/kernel"][:, :, i1][..., i2])
            put_bn(f"{name}.bn2", f"{p}_2", i2)
            put_conv(f"{name}.conv3", w[f"{p}_3_conv/kernel"][:, :, i2, :])
            put_bn(f"{name}.bn3", f"{p}_3", amb)
    return sd


def random_internal_subset(w_restricted, spec, depth, seed):
    """Pretrained weights of randomly chosen internal neurons with the widths of `spec` (no merges)."""
    rng = np.random.default_rng(seed)
    w = {k: v.copy() for k, v in w_restricted.items()}
    for si, s in enumerate(range(2, depth + 1)):
        for b in range(1, BLOCKS_PER_STAGE[s] + 1):
            p = f"conv{s}_block{b}"
            blk = spec["stages"][si]["blocks"][b - 1]
            for j, width in ((1, blk["mid1"]), (2, blk["mid2"])):
                n = w[f"{p}_{j}_conv/kernel"].shape[-1]
                width = 0 if blk["evicted"] else width
                drop = np.setdiff1d(np.arange(n), rng.choice(n, width, replace=False))
                w[f"{p}_{j}_conv/kernel"][..., drop] = 0
                for _, k in BN_KEYS:
                    w[f"{p}_{j}_bn/{k}"][drop] = 0
            if blk["evicted"]:
                for j in (1, 2, 3):
                    w[f"{p}_{j}_conv/kernel"][:] = 0
                for _, k in BN_KEYS:
                    if k != "beta":
                        w[f"{p}_3_bn/{k}"][:] = 0
    return w


def uniform_core(w_restricted, depth, k):
    """Keep the k highest-capacity neurons of every internal layer (HOPE's prune score, no global greedy).

    Unlike the curriculum, which evicts whole blocks first, this keeps every block at width k, so the
    network keeps its depth and receptive field.
    """
    w = {key: v.copy() for key, v in w_restricted.items()}
    for quad in hope.find_bottleneck_quadruplets(list(w.keys())):
        joint, fan_in, bn = hope.read_quadruplet(w, quad)
        cap = hope.neuron_capacities(joint, fan_in, bn)
        drop = np.argsort(-cap)[k:]
        layer = quad[0][: -len("_conv")]
        w[f"{quad[0]}/kernel"][..., drop] = 0
        for _, key in BN_KEYS:
            w[f"{layer}_bn/{key}"][drop] = 0
    return w


def build_core(ambient, depth, budget, mode="hope", seed=0, in_ch=1, cache_dir=None, weights_path=None,
               evict=True, uniform_k=None, target_dataset=None):
    """Returns (spec, torch state dict, info) of the largest HOPE core within `budget` encoder params.

    With evict=False HOPE may only prune and merge: blocks thin out instead of disappearing.
    With `target_dataset`, the BN running statistics are first re-measured on that dataset's
    training images (see `target_bn`), so every capacity is evaluated on target data.
    """
    weights_path = weights_path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "resnet50_imagenet1k_v1.pth")
    sd = torch.load(weights_path, map_location="cpu")
    if target_dataset:
        stats_cache = os.path.join(cache_dir, f"bnstats_{target_dataset}_in{in_ch}.pt") if cache_dir else None
        if stats_cache and os.path.exists(stats_cache):
            sd = torch.load(stats_cache)
        else:
            from target_bn import target_bn_state
            sd = target_bn_state(weights_path, target_dataset, in_ch)
            if stats_cache:
                os.makedirs(cache_dir, exist_ok=True)
                _save_atomic(sd, stats_cache)
    w = torchvision_to_keras(sd)
    widths = {s: ambient[s - 1] for s in range(1, depth + 1)}
    amb_mode = "random" if mode == "random" else "hope"
    wr, keep = restrict_ambient(w, widths, depth, mode=amb_mode, seed=seed)
    quads = hope.find_bottleneck_quadruplets(list(wr.keys()))
    if uniform_k:
        w_t = uniform_core(wr, depth, uniform_k)
        spec = compact_spec(w_t, depth)
        if mode == "random":
            w_t = random_internal_subset(wr, spec, depth, seed)
        info = {"steps": 0, "total_steps": 0, "actions": {}, "tag": f"uniform{uniform_k}",
                "encoder_params": encoder_params(spec, in_ch),
                "ambient_kept": {str(k): v.tolist() for k, v in keep.items()}}
        return spec, to_torch_state(w_t, spec, depth), info

    tag = f"a{'-'.join(map(str, ambient[:depth]))}_d{depth}_{amb_mode}{seed if amb_mode == 'random' else ''}"
    tag += "" if evict else "_noevict"
    tag += f"_t{target_dataset}" if target_dataset else ""
    cache = os.path.join(cache_dir, f"curriculum_{tag}.pt") if cache_dir else None
    if cache and os.path.exists(cache):
        blob = torch.load(cache, weights_only=False)
        compressed, curriculum = blob["compressed"], blob["curriculum"]
    else:
        t0 = time.time()
        original_evict = hope._evict_candidate
        if not evict:
            hope._evict_candidate = lambda state, layer: None
        try:
            compressed, curriculum, _ = hope.hope_encode(wr, quads, eval_stride=0)
        finally:
            hope._evict_candidate = original_evict
        logging.info("HOPE encode %s: %d steps in %.1fs", tag, len(curriculum), time.time() - t0)
        if cache:
            os.makedirs(cache_dir, exist_ok=True)
            _save_atomic({"compressed": compressed, "curriculum": curriculum}, cache)

    total = len(curriculum)

    def state_after(t):
        return hope.hope_decode(compressed, curriculum, num_steps=total - t)

    def params_after(t):
        return encoder_params(compact_spec(state_after(t), depth), in_ch)

    lo, hi = 0, total
    if params_after(0) <= budget:
        hi = 0
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            if params_after(mid) <= budget:
                hi = mid
            else:
                lo = mid + 1
    w_t = state_after(hi)
    spec = compact_spec(w_t, depth)
    if mode == "random":
        w_t = random_internal_subset(wr, spec, depth, seed)
    state = to_torch_state(w_t, spec, depth)
    actions = {}
    for packet in curriculum[total - hi:]:
        actions[packet.action] = actions.get(packet.action, 0) + 1
    info = {"steps": hi, "total_steps": total, "actions": actions, "tag": tag,
            "encoder_params": encoder_params(spec, in_ch),
            "ambient_kept": {str(k): v.tolist() for k, v in keep.items()}}
    return spec, state, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ambient", type=int, nargs="+", required=True)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--mode", default="hope", choices=["hope", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--in_ch", type=int, default=1)
    p.add_argument("--no_evict", action="store_true")
    p.add_argument("--cache_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cores"))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    spec, state, info = build_core(args.ambient, args.depth, args.budget, args.mode, args.seed,
                                   args.in_ch, args.cache_dir,
                                   evict=not args.no_evict)
    print(json.dumps(spec))
    print(json.dumps({k: v for k, v in info.items() if k != "ambient_kept"}))


if __name__ == "__main__":
    main()
