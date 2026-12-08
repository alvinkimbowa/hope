"""A DINOv3 ConvNeXt segmentation teacher, fine-tuned in nnU-Net.

Network: the DINOv3 ConvNeXt backbone (features at strides 4, 8, 16, 32) under a U-Net decoder that
goes back to full resolution, with two small convolutional paths on the image itself feeding the
stride-2 and stride-1 decoder stages (the backbone has no features finer than stride 4). The
backbone's stem takes the dataset's channel count: every input channel starts from the mean of the
pretrained RGB filters, scaled by 3 / channels so a constant image gives the same response.

Training: nnU-Net's data pipeline, loss and schedule length, without deep supervision; AdamW with
nnU-Net's poly decay, the backbone at a tenth of the decoder's learning rate.

Run directory: nnUNet_results/<dataset>/Teacher_ConvNeXt<size>_2d[_e<epochs>]/

Usage: python kd/convnext_teacher.py <dataset id> [tiny|small|base|large]   (epochs from KD_EPOCHS, default 100)
"""

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

PROJECTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DINOV3 = os.path.join(PROJECTS, "dinov3")
CKPT = {s: os.path.join(DINOV3, "ckpts", f"dinov3_convnext{s[0]}_pretrain_lvd1689m.pth")
        for s in ("tiny", "small", "base", "large")}
DECODER = [256, 128, 64, 32, 32]


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.InstanceNorm2d(c_out, affine=True), nn.LeakyReLU(0.01, inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.InstanceNorm2d(c_out, affine=True), nn.LeakyReLU(0.01, inplace=True))


class _Decoder(nn.Module):
    """Holds nnU-Net's deep_supervision switch; this network always returns one full-resolution output."""

    def __init__(self):
        super().__init__()
        self.deep_supervision = False


class ConvNeXtSeg(nn.Module):
    def __init__(self, size, in_channels, num_classes, pretrained=True, drop_path_rate=0.1):
        super().__init__()
        if DINOV3 not in sys.path:
            sys.path.insert(0, DINOV3)
        from dinov3.models.convnext import ConvNeXt, convnext_sizes
        self.backbone = ConvNeXt(in_chans=3, drop_path_rate=drop_path_rate, **convnext_sizes[size])
        if pretrained:
            sd = torch.load(CKPT[size], map_location="cpu")
            missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
            if [k for k in missing if not k.startswith("norm")]:
                raise RuntimeError(f"ConvNeXt weights missing: {missing}")
        stem = self.backbone.downsample_layers[0][0]
        w = stem.weight.data.mean(1, keepdim=True) * 3 / in_channels
        new = nn.Conv2d(in_channels, stem.out_channels, 4, stride=4)
        new.weight.data.copy_(w.repeat(1, in_channels, 1, 1))
        new.bias.data.copy_(stem.bias.data)
        self.backbone.downsample_layers[0][0] = new
        dims = convnext_sizes[size]["dims"]
        self.img2 = conv_block(in_channels, DECODER[3])
        self.img1 = conv_block(in_channels, DECODER[4])
        self.decoder = _Decoder()
        ins = [dims[3]] + DECODER[:4]
        skips = [dims[2], dims[1], dims[0], DECODER[3], DECODER[4]]
        self.ups = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(ins, DECODER))
        self.blocks = nn.ModuleList(conv_block(b + s, b) for b, s in zip(DECODER, skips))
        self.head = nn.Conv2d(DECODER[-1], num_classes, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))
        feats, y = [], x
        for down, stage in zip(self.backbone.downsample_layers, self.backbone.stages):
            y = stage(down(y))
            feats.append(y)
        skips = [feats[2], feats[1], feats[0], self.img2(F.avg_pool2d(x, 2)), self.img1(x)]
        y = feats[3]
        for up, block, s in zip(self.ups, self.blocks, skips):
            y = block(torch.cat([up(y), s], 1))
        return self.head(y)[..., :h, :w]


def make_trainer(size, epochs):
    from batchgenerators.utilities.file_and_folder_operations import join
    from nnunetv2.paths import nnUNet_results
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    class ConvNeXtTeacherTrainer(nnUNetTrainer):
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.enable_deep_supervision = False
            self.num_epochs = epochs
            self.initial_lr = 3e-4
            self.weight_decay = 0.05
            label = f"Teacher_ConvNeXt{size[0].upper()}_2d" + (f"_e{epochs}" if epochs != 100 else "")
            self.output_folder_base = join(nnUNet_results, self.plans_manager.dataset_name, label)
            self.output_folder = join(self.output_folder_base, f"fold_{fold}")
            os.makedirs(self.output_folder, exist_ok=True)
            self.log_file = join(self.output_folder, os.path.basename(self.log_file))

        @staticmethod
        def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                       num_output_channels, enable_deep_supervision=False):
            return ConvNeXtSeg(size, num_input_channels, num_output_channels)

        def set_deep_supervision_enabled(self, enabled):
            pass

        def configure_optimizers(self):
            net = self.network.module if self.is_ddp else self.network
            net = getattr(net, "_orig_mod", net)
            back = list(net.backbone.parameters())
            ids = {id(p) for p in back}
            rest = [p for p in net.parameters() if id(p) not in ids]
            opt = torch.optim.AdamW([{"params": back, "lr": self.initial_lr / 10},
                                     {"params": rest, "lr": self.initial_lr}], weight_decay=self.weight_decay)
            return opt, _GroupPoly(opt, self.num_epochs)

        def plot_network_architecture(self):
            pass

    class _GroupPoly(PolyLRScheduler):
        def __init__(self, optimizer, max_steps):
            self.base = [g["lr"] for g in optimizer.param_groups]
            super().__init__(optimizer, self.base[-1], max_steps)

        def step(self, current_step=None):
            if current_step is None or current_step == -1:
                current_step = self.ctr
                self.ctr += 1
            f = (1 - current_step / self.max_steps) ** self.exponent
            for g, b in zip(self.optimizer.param_groups, self.base):
                g["lr"] = b * f

    ConvNeXtTeacherTrainer.__name__ = f"ConvNeXtTeacherTrainer_{size}"
    return ConvNeXtTeacherTrainer


def main():
    from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

    dataset = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else "tiny"
    epochs = int(os.environ.get("KD_EPOCHS", 100))
    name = maybe_convert_to_dataset_name(int(dataset))
    plans = load_json(join(nnUNet_preprocessed, name, "nnUNetPlans.json"))
    dataset_json = load_json(join(nnUNet_preprocessed, name, "dataset.json"))
    trainer = make_trainer(size, epochs)(dict(plans, continue_training=False), "2d", 0, dataset_json,
                                         torch.device("cuda"))
    final = join(trainer.output_folder, "checkpoint_final.pth")
    latest = join(trainer.output_folder, "checkpoint_latest.pth")
    if isfile(final):
        trainer.load_checkpoint(final)
    else:
        if isfile(latest):
            trainer.load_checkpoint(latest)
        trainer.run_training()
    trainer.perform_actual_validation(False)


if __name__ == "__main__":
    main()
