"""Score a trained full 2d nnU-Net teacher on its fold-0 validation split.

Writes nnUNet_results/<dataset>/Teacher_nnUNet_2d/fold_0/validation/ in this project, leaving the teacher's
own run directory untouched.

Usage: python kd/val_teacher.py <dataset id> [<dataset id> ...]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from batchgenerators.utilities.file_and_folder_operations import isfile, join, load_json
    from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

    from kd_trainer import teacher_checkpoint

    class TeacherVal(nnUNetTrainer):
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.output_folder_base = join(nnUNet_results, self.plans_manager.dataset_name, "Teacher_nnUNet_2d")
            self.output_folder = join(self.output_folder_base, f"fold_{fold}")
            os.makedirs(self.output_folder, exist_ok=True)
            self.log_file = join(self.output_folder, os.path.basename(self.log_file))

    for dataset in sys.argv[1:]:
        name = maybe_convert_to_dataset_name(int(dataset))
        plans = load_json(join(nnUNet_preprocessed, name, "nnUNetPlans.json"))
        dataset_json = load_json(join(nnUNet_preprocessed, name, "dataset.json"))
        trainer = TeacherVal(dict(plans, continue_training=False), "2d", 0, dataset_json, torch.device("cuda"))
        if isfile(join(trainer.output_folder, "validation", "summary.json")):
            continue
        trainer.load_checkpoint(teacher_checkpoint(name))
        trainer.perform_actual_validation(False)


if __name__ == "__main__":
    main()
