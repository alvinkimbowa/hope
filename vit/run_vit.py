#!/usr/bin/env python3
"""Train and validate one XTinyFormer config whose encoder starts from a compressed DINOv3 ViT-S.

Same trainer, recipe and decoder as xtinyformer's own runs (src/train.py); only the encoder's
initial weights differ, loaded from vit/inits/<dataset>_<config>_<mode>[_s<seed>].pt (written by
hope_vit.py). init "scratch" keeps xtinyformer's random initialisation. Runs go to
vit/results/<dataset>/nnUNetTrainerXTF_<config>_<init>[_s<seed>][_e<epochs>]__nnUNetPlans__2d/ (epochs from
XTF_EPOCHS, named only when not 100) and resume
from their latest checkpoint.

Usage: python vit/run_vit.py <dataset id> <config> <hope|random|rbasis|rsel|rheads|rmlp|corr|scratch> [seed]
"""
import os
import sys
from os.path import isfile, join

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "xtinyformer", "src"))

import torch  # noqa: E402
from batchgenerators.utilities.file_and_folder_operations import load_json  # noqa: E402
from nnunetv2.paths import nnUNet_preprocessed  # noqa: E402
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name  # noqa: E402

from xtf_trainer import XTFTrainer  # noqa: E402

RESULTS = join(HERE, "results")


def make_trainer(config, init, seed):
    epochs = int(os.environ.get("XTF_EPOCHS", 100))
    label = f"{config}_{init}" + (f"_s{seed}" if seed else "") + (f"_e{epochs}" if epochs != 100 else "")
    init_file = None
    if init != "scratch":
        init_file = f"{config}_{init}" + (f"_s{seed}" if seed else "") + ".pt"

    class Trainer(XTFTrainer):
        vit_config_name = config
        run_label = label

        def __init__(self, plans, configuration, fold, dataset_json, device=None):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.output_folder_base = join(RESULTS, self.plans_manager.dataset_name,
                                           f"nnUNetTrainerXTF_{label}__nnUNetPlans__{configuration}")
            self.output_folder = join(self.output_folder_base, f"fold_{fold}")
            os.makedirs(self.output_folder, exist_ok=True)
            self.log_file = join(self.output_folder, os.path.basename(self.log_file))

        def initialize(self):
            super().initialize()
            if init_file is None:
                return
            path = join(HERE, "inits", f"{self.plans_manager.dataset_name}_{init_file}")
            blob = torch.load(path, map_location="cpu")
            net = self.network.module if self.is_ddp else self.network
            net = getattr(net, "_orig_mod", net)
            missing, unexpected = net.encoder.load_state_dict(blob["state"], strict=False)
            missing = [k for k in missing if "tap" not in k]
            if missing or unexpected:
                raise RuntimeError(f"init does not match encoder: missing={missing} unexpected={unexpected}")
            self.print_to_log_file(f"encoder initialised from {path}: {blob['log'].get('kept_variance')}")

    Trainer.__name__ = f"nnUNetTrainerXTF_{label}"
    return Trainer


def main():
    dataset, config, init = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    name = maybe_convert_to_dataset_name(int(dataset))
    base = join(nnUNet_preprocessed, name)
    plans = load_json(join(base, "nnUNetPlans.json"))
    dataset_json = load_json(join(base, "dataset.json"))
    cls = make_trainer(config, init, seed)
    folder = join(RESULTS, name, f"{cls.__name__}__nnUNetPlans__2d", "fold_0")
    final, latest = join(folder, "checkpoint_final.pth"), join(folder, "checkpoint_latest.pth")
    plans["continue_training"] = isfile(final) or isfile(latest)
    torch.manual_seed(seed)
    trainer = cls(plans, "2d", 0, dataset_json, torch.device("cuda"))
    if isfile(final):
        trainer.load_checkpoint(final)
    elif isfile(latest):
        trainer.load_checkpoint(latest)
    torch.backends.cudnn.benchmark = True
    if not isfile(final):
        trainer.run_training()
    trainer.perform_actual_validation(False)


if __name__ == "__main__":
    main()
