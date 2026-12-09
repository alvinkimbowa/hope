"""Train and validate one XTinyU-Net student (fold 0) with kd_trainer, resuming from its latest checkpoint.

Usage: python kd/run_kd.py <dataset id> <configuration, e.g. 2d_xtiny4> <scratch|prune> <kd weight> [seed] [teacher]
Epochs come from KD_EPOCHS (default 100); KD_LR sets the initial learning rate (default nnU-Net's).
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    dataset, configuration, init, kd = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    teacher = sys.argv[6] if len(sys.argv) > 6 else "nnunet"
    epochs = int(os.environ.get("KD_EPOCHS", 100))
    lr = float(os.environ["KD_LR"]) if os.environ.get("KD_LR") else None
    from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json
    from nnunetv2.paths import nnUNet_preprocessed
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

    from kd_trainer import make_trainer

    name = maybe_convert_to_dataset_name(int(dataset))
    plans = load_json(join(nnUNet_preprocessed, name, "nnUNetPlans.json"))
    dataset_json = load_json(join(nnUNet_preprocessed, name, "dataset.json"))
    torch.manual_seed(seed)
    cls = make_trainer(init, kd, seed, epochs, teacher=teacher, lr=lr)
    trainer = cls(dict(plans, continue_training=False), configuration, 0, dataset_json, torch.device("cuda"))
    final = join(trainer.output_folder, "checkpoint_final.pth")
    latest = join(trainer.output_folder, "checkpoint_latest.pth")
    if epochs == 0:
        if isfile(join(trainer.output_folder, "validation", "summary.json")):
            return
        trainer.initialize()
    elif isfile(final):
        trainer.load_checkpoint(final)
    else:
        if isfile(latest):
            trainer.load_checkpoint(latest)
        trainer.run_training()
    trainer.perform_actual_validation(False)


if __name__ == "__main__":
    main()
