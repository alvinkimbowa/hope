"""Compact ResNet encoder (any per-block widths) with a scaled UperNet decoder.

The encoder follows torchvision's ResNet-50 v1.5 layout (stride on the 3x3
conv), so weights sliced out of the pretrained network by `hope_core` load by
name. A block whose residual branch was evicted keeps only its shortcut and a
per-channel bias, the constant its branch contributed.

The decoder is UperNet (PPM on the deepest level, FPN top-down path, 3x3
fusion of all levels at stride 4) with every width scaled down. PPM branches
are a_last/4 wide each, as in PSPNet. `hires` picks how logits reach stride 1:
  "s4":   bilinear upsampling of the stride-4 logits (plain UperNet);
  "dec":  two learned x2 decoder stages without image skips;
  "sand": two learned x2 decoder stages whose skips come from a small conv
          branch over the image at strides 1 and 2, beside the pretrained trunk
          (the fm_adaptation "sandwich").
With deep supervision the network returns logits finest first, one per output
stride listed in `output_strides`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class ConvBN(nn.Module):
    def __init__(self, cin, cout, k=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class Bottleneck(nn.Module):
    def __init__(self, cin, mid1, mid2, cout, stride, proj):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, mid1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid1)
        self.conv2 = nn.Conv2d(mid1, mid2, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid2)
        self.conv3 = nn.Conv2d(mid2, cout, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)
        self.proj = ConvBN(cin, cout, 1, stride) if proj else None

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = F.relu(self.bn2(self.conv2(y)), inplace=True)
        y = self.bn3(self.conv3(y))
        return F.relu(y + (x if self.proj is None else self.proj(x)), inplace=True)


class EvictedBlock(nn.Module):
    def __init__(self, cin, cout, stride, proj):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(cout))
        self.proj = ConvBN(cin, cout, 1, stride) if proj else None

    def forward(self, x):
        x = x if self.proj is None else self.proj(x)
        return F.relu(x + self.bias[None, :, None, None], inplace=True)


class Stem(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 7, 2, 3, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class CompactResNet(nn.Module):
    def __init__(self, spec, in_ch):
        super().__init__()
        self.stem = Stem(in_ch, spec["stem"])
        stages, a_prev = [], spec["stem"]
        for si, st in enumerate(spec["stages"]):
            a, blocks = st["ambient"], []
            for b, blk in enumerate(st["blocks"]):
                stride = 2 if (b == 0 and si > 0) else 1
                cin = a_prev if b == 0 else a
                if blk["evicted"]:
                    blocks.append(EvictedBlock(cin, a, stride, b == 0))
                else:
                    blocks.append(Bottleneck(cin, blk["mid1"], blk["mid2"], a, stride, b == 0))
            stages.append(nn.Sequential(*blocks))
            a_prev = a
        self.stages = nn.ModuleList(stages)
        self.channels = [st["ambient"] for st in spec["stages"]]

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 3, 2, 1)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


def _ds_size(image, stride):
    # nnU-Net downsamples deep-supervision targets to round(size / stride) with Python's round.
    return [round(s / stride) for s in image.shape[-2:]]


def _up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class TinyUperNet(nn.Module):
    def __init__(self, in_channels, width, num_classes, hires="s4", image_channels=1, deep_supervision=True):
        super().__init__()
        top = in_channels[-1]
        branch = max(top // 4, 1)
        self.scales = (1, 2, 3, 6)
        self.ppm = nn.ModuleList([conv_bn(top, branch, 1) for _ in self.scales])
        self.ppm_bottleneck = conv_bn(top + 4 * branch, width, 3)
        self.laterals = nn.ModuleList([conv_bn(c, width, 1) for c in in_channels[:-1]])
        self.fpn_convs = nn.ModuleList([conv_bn(width, width, 3) for _ in in_channels[:-1]])
        self.fuse = conv_bn(len(in_channels) * width, width, 3)
        self.hires = hires
        self.deep_supervision = deep_supervision
        if hires == "s4":
            self.cls = nn.Conv2d(width, num_classes, 1)
            ds_widths = [width] * (len(in_channels) - 1)
        else:
            half, full = width, max(width // 2, 4)
            skip_half, skip_full = (max(width // 2, 4), max(width // 4, 4)) if hires == "sand" else (0, 0)
            if hires == "sand":
                self.skip_full = nn.Sequential(conv_bn(image_channels, skip_full), conv_bn(skip_full, skip_full))
                self.skip_half = nn.Sequential(conv_bn(skip_full, skip_half, 3, 2), conv_bn(skip_half, skip_half))
            self.fuse_half = nn.Sequential(conv_bn(width + skip_half, half), conv_bn(half, half))
            self.fuse_full = nn.Sequential(conv_bn(half + skip_full, full), conv_bn(full, full))
            self.cls = nn.Conv2d(full, num_classes, 1)
            ds_widths = [half, width] + [width] * (len(in_channels) - 1)
        self.ds_heads = nn.ModuleList([nn.Conv2d(c, num_classes, 1) for c in ds_widths])
        n_levels = len(in_channels)
        if hires == "s4":
            self.output_strides = [1] + [4 * 2 ** i for i in range(1, n_levels)]
        else:
            self.output_strides = [1, 2, 4] + [4 * 2 ** i for i in range(1, n_levels)]

    def forward(self, feats, image):
        top = feats[-1]
        pooled = [_up(m(F.adaptive_avg_pool2d(top, s)), top) for m, s in zip(self.ppm, self.scales)]
        lat = [l(f) for l, f in zip(self.laterals, feats[:-1])] + [self.ppm_bottleneck(torch.cat([top] + pooled, 1))]
        for i in range(len(lat) - 1, 0, -1):
            lat[i - 1] = lat[i - 1] + _up(lat[i], lat[i - 1])
        outs = [c(l) for c, l in zip(self.fpn_convs, lat[:-1])] + [lat[-1]]
        fused = self.fuse(torch.cat([outs[0]] + [_up(o, outs[0]) for o in outs[1:]], 1))
        coarse = outs[1:]
        if self.hires == "s4":
            main = F.interpolate(self.cls(fused), size=image.shape[-2:], mode="bilinear", align_corners=False)
            if not self.deep_supervision:
                return main
            heads = [h(o) for h, o in zip(self.ds_heads, coarse)]
            return [main] + self._match(heads, image, self.output_strides[1:])
        half_size = [(s + 1) // 2 for s in image.shape[-2:]]
        x = F.interpolate(fused, size=half_size, mode="bilinear", align_corners=False)
        if self.hires == "sand":
            skip_full = self.skip_full(image)
            skip_half = self.skip_half(skip_full)
            half = self.fuse_half(torch.cat([x, skip_half], 1))
            full = self.fuse_full(torch.cat([_up(half, skip_full), skip_full], 1))
        else:
            half = self.fuse_half(x)
            full = self.fuse_full(F.interpolate(half, size=image.shape[-2:], mode="bilinear", align_corners=False))
        main = self.cls(full)
        if not self.deep_supervision:
            return main
        heads = [h(o) for h, o in zip(self.ds_heads, [half, fused] + coarse)]
        return [main] + self._match(heads, image, self.output_strides[1:])

    @staticmethod
    def _match(heads, image, strides):
        out = []
        for h, s in zip(heads, strides):
            size = _ds_size(image, s)
            out.append(h if list(h.shape[-2:]) == size else
                       F.interpolate(h, size=size, mode="bilinear", align_corners=False))
        return out


class SegNet(nn.Module):
    def __init__(self, spec, in_ch, num_classes, width, hires="s4", deep_supervision=True):
        super().__init__()
        self.encoder = CompactResNet(spec, in_ch)
        self.decoder = TinyUperNet(self.encoder.channels, width, num_classes, hires, in_ch, deep_supervision)

    def forward(self, x):
        return self.decoder(self.encoder(x), x)


def init_random(module):
    """torchvision ResNet initialisation: He-normal (fan_out) convs, unit-scale BN."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def load_core(encoder, state, in_ch):
    """Load a `hope_core` state dict, mapping the RGB stem onto `in_ch` input channels.

    For in_ch != 3 every input channel gets the RGB filters' sum divided by in_ch, so an
    input whose channels are all equal produces the pretrained response to grey.
    """
    state = dict(state)
    stem = state["stem.conv.weight"]
    if in_ch != 3:
        state["stem.conv.weight"] = stem.sum(1, keepdim=True).repeat(1, in_ch, 1, 1) / in_ch
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"core does not match encoder: missing={missing} unexpected={unexpected}")


def count_params(module, exclude_ds=False):
    return sum(p.numel() for n, p in module.named_parameters() if not (exclude_ds and "ds_heads" in n))
