"""Re-express the pretrained ResNet-50's BatchNorms in target-image statistics.

HOPE's Gaussian surrogate reads each neuron's pre-activation as N(beta, gamma^2),
which holds for the images the running statistics were measured on (ImageNet).
`target_bn_state` rewrites every BN so that the same function is computed while
its statistics are those of the target's training images. Only images of the
fold-0 training split are read; no labels.
"""

import os

import numpy as np
import torch
import torchvision
from batchgenerators.utilities.file_and_folder_operations import join, load_json


def _patches(dataset_name, patch_size, n_patches, seed):
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    base = join(nnUNet_preprocessed, dataset_name)
    folder = join(base, "nnUNetPlans_2d")
    train_ids = load_json(join(base, "splits_final.json"))[0]["train"]
    ds = infer_dataset_class(folder)(folder, train_ids)
    rng = np.random.default_rng(seed)
    ph, pw = patch_size
    out = []
    for _ in range(n_patches):
        data = np.asarray(ds.load_case(train_ids[rng.integers(len(train_ids))])[0])
        z = rng.integers(data.shape[1])
        img = data[:, z]
        pad_h, pad_w = max(ph - img.shape[1], 0), max(pw - img.shape[2], 0)
        img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)))
        y, x = rng.integers(img.shape[1] - ph + 1), rng.integers(img.shape[2] - pw + 1)
        out.append(img[:, y:y + ph, x:x + pw].astype(np.float32))
    return np.stack(out)


@torch.no_grad()
def target_bn_state(weights_path, dataset_name, in_ch, n_patches=512, batch=32, seed=0):
    """torchvision ResNet-50 state dict with every BN re-expressed in target statistics.

    In eval mode each BN input is measured on target training patches (mean mu_t, variance
    var_t per channel), then the BN is rewritten as (gamma', beta', mu_t, var_t) with
    gamma' = gamma sqrt(var_t + eps) / sqrt(var_s + eps) and
    beta' = beta + gamma (mu_t - mu_s) / sqrt(var_s + eps). The network computes exactly the
    same function, but HOPE's surrogate N(beta', gamma'^2) now describes target activations,
    and a BN normalising with target batch statistics during training starts out computing
    the pretrained function. The stem is mapped to `in_ch` channels as `model.load_core`
    maps it for the measurement and returned in RGB form.
    """
    from nnunetv2.paths import nnUNet_preprocessed

    sd = torch.load(weights_path, map_location="cpu")
    net = torchvision.models.resnet50()
    net.load_state_dict(sd)
    rgb_stem = net.conv1.weight.data.clone()
    if in_ch != 3:
        net.conv1 = torch.nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        net.conv1.weight.data = rgb_stem.sum(1, keepdim=True).repeat(1, in_ch, 1, 1) / in_ch
    stats = {}

    def hook(name):
        def fn(module, inputs):
            x = inputs[0].double()
            s = stats.setdefault(name, [0.0, 0.0, 0])
            s[0] = s[0] + x.sum((0, 2, 3))
            s[1] = s[1] + (x * x).sum((0, 2, 3))
            s[2] += x.numel() // x.shape[1]
        return fn

    for name, m in net.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.register_forward_pre_hook(hook(name))
    plans = load_json(join(nnUNet_preprocessed, dataset_name, "nnUNetPlans.json"))
    patch_size = plans["configurations"]["2d"]["patch_size"]
    x = torch.from_numpy(_patches(dataset_name, patch_size, n_patches, seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device).eval()
    for i in range(0, len(x), batch):
        net(x[i:i + batch].to(device))
    out = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    for name, (s1, s2, n) in stats.items():
        mu_t = (s1 / n).cpu()
        var_t = (s2 / n).cpu() - mu_t ** 2
        g, b = out[f"{name}.weight"].double(), out[f"{name}.bias"].double()
        mu_s, var_s = out[f"{name}.running_mean"].double(), out[f"{name}.running_var"].double()
        eps = 1e-5
        out[f"{name}.weight"] = (g * torch.sqrt(var_t + eps) / torch.sqrt(var_s + eps)).float()
        out[f"{name}.bias"] = (b + g * (mu_t - mu_s) / torch.sqrt(var_s + eps)).float()
        out[f"{name}.running_mean"] = mu_t.float()
        out[f"{name}.running_var"] = var_t.float()
    out["conv1.weight"] = rgb_stem
    return out
