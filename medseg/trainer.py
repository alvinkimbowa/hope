"""nnU-Net trainer for the HOPE-core segmentation networks.

Everything except the network, its deep-supervision scales and the optional
encoder learning-rate multiplier is nnU-Net's default trainer, so a run differs
from an XTinyU-Net run only in the architecture and its initialisation.

The run is described by a JSON config whose path is in HOPE_RUN_CONFIG:
  name        run directory name under nnUNet_results/<dataset>/
  init        "hope" (pretrained HOPE core), "random_select" (pretrained weights
              of randomly chosen neurons with the HOPE core's widths) or
              "scratch" (same architecture, random initialisation)
  ambient     residual-stream widths of the stem and stages 2..5
  depth       last ResNet stage kept (4 -> strides 4..16, 5 -> 4..32)
  budget      encoder parameter budget handed to `hope_core.build_core`
  evict       allow HOPE's block evictions
  uniform_k   instead of the curriculum, keep the k highest-capacity neurons of every block
  target_bn   measure the BN statistics HOPE reads on this dataset's training images
  width       decoder width
  hires       "s4", "dec" or "sand" (see `model.TinyUperNet`)
  epochs      training epochs
  enc_lr_mult learning-rate multiplier of the encoder (1.0 = same as decoder)
"""

import json
import os

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, save_json
from nnunetv2.paths import nnUNet_results
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

import hope_core
from model import SegNet, count_params, init_random, load_core

CORE_DIR = join(os.path.dirname(os.path.abspath(__file__)), "cores")


def load_run_config():
    with open(os.environ["HOPE_RUN_CONFIG"]) as f:
        cfg = json.load(f)
    cfg.setdefault("evict", True)
    cfg.setdefault("enc_lr_mult", 1.0)
    cfg.setdefault("hires", "sand")
    cfg.setdefault("seed", 0)
    return cfg


class EncoderAwarePolyLR(torch.optim.lr_scheduler._LRScheduler):
    """nnU-Net's poly schedule, applied per parameter group times the group's `lr_mult`."""

    def __init__(self, optimizer, initial_lr, max_steps, exponent=0.9):
        self.initial_lr, self.max_steps, self.exponent, self.ctr = initial_lr, max_steps, exponent, 0
        super().__init__(optimizer, -1)

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        self._last_lr = [g["lr"] for g in self.optimizer.param_groups]


class HopeCoreTrainer(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.run_cfg = load_run_config()
        self.num_epochs = int(self.run_cfg["epochs"])
        default_folder = self.output_folder
        self.output_folder_base = join(nnUNet_results, self.plans_manager.dataset_name, self.run_cfg["name"])
        self.output_folder = join(self.output_folder_base, f"fold_{fold}")
        os.makedirs(self.output_folder, exist_ok=True)
        self.log_file = join(self.output_folder, os.path.basename(self.log_file))
        # nnU-Net's constructor creates a folder named after the trainer class; drop it while still empty.
        for folder in (default_folder, os.path.dirname(default_folder)):
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
        self._output_strides = None

    def build_network_architecture(self, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        cfg = self.run_cfg
        mode = "random" if cfg["init"] == "random_select" else "hope"
        spec, state, info = hope_core.build_core(
            cfg["ambient"], cfg["depth"], cfg["budget"], mode=mode, seed=cfg["seed"],
            in_ch=num_input_channels, cache_dir=CORE_DIR, evict=cfg["evict"],
            uniform_k=cfg.get("uniform_k"),
            target_dataset=self.plans_manager.dataset_name if cfg.get("target_bn") else None)
        torch.manual_seed(cfg["seed"])
        net = SegNet(spec, num_input_channels, num_output_channels, cfg["width"], cfg["hires"],
                     enable_deep_supervision)
        init_random(net)
        if cfg["init"] in ("hope", "random_select"):
            load_core(net.encoder, state, num_input_channels)
        self._output_strides = net.decoder.output_strides
        summary = {"config": cfg, "spec": spec, "core": {k: v for k, v in info.items() if k != "ambient_kept"},
                   "params_total": count_params(net), "params_encoder": count_params(net.encoder),
                   "params_decoder": count_params(net.decoder),
                   "params_no_ds_heads": count_params(net, exclude_ds=True)}
        os.makedirs(self.output_folder_base, exist_ok=True)
        save_json(summary, join(self.output_folder_base, "model_summary.json"), sort_keys=False)
        self.print_to_log_file(json.dumps(summary))
        return net

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        return [[1.0 / s, 1.0 / s] for s in self._output_strides]

    def set_deep_supervision_enabled(self, enabled: bool):
        net = self.network.module if self.is_ddp else self.network
        net = getattr(net, "_orig_mod", net)
        net.decoder.deep_supervision = enabled

    def configure_optimizers(self):
        mult = float(self.run_cfg["enc_lr_mult"])
        enc = list(self.network.encoder.parameters())
        enc_ids = {id(p) for p in enc}
        dec = [p for p in self.network.parameters() if id(p) not in enc_ids]
        groups = [{"params": enc, "lr_mult": mult}, {"params": dec, "lr_mult": 1.0}]
        optimizer = torch.optim.SGD(groups, self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        return optimizer, EncoderAwarePolyLR(optimizer, self.initial_lr, self.num_epochs)
