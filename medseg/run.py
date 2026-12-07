"""Train and validate one HOPE-core run with nnU-Net (fold 0, 2d configuration).

Usage: python run.py <run_config.json> <dataset_id>
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    cfg_path, dataset_id = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    os.environ["HOPE_RUN_CONFIG"] = cfg_path
    from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
    from trainer import HopeCoreTrainer

    name = maybe_convert_to_dataset_name(dataset_id)
    plans = load_json(join(nnUNet_preprocessed, name, "nnUNetPlans.json"))
    dataset_json = load_json(join(nnUNet_preprocessed, name, "dataset.json"))
    trainer = HopeCoreTrainer(plans=dict(plans, continue_training=False), configuration="2d", fold=0,
                              dataset_json=dataset_json, device=torch.device("cuda"))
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
