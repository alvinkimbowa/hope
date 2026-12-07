"""Test-set evaluation of a finished run with the XTinyU-Net paper's own metrics code.

Predicts imagesTs with nnU-Net's sliding-window predictor (tile step 0.5, Gaussian
weighting, mirroring, checkpoint_final.pth: the settings of the XTinyU-Net
evaluation) and scores the predictions with `evaluate_and_save_streaming` from
nntinyunet_orig/inference.py, which wrote the XTinyU-Net numbers. Writes
<run>/fold_0/test/results.csv and per-image metrics beside it, and every predicted
label map to <run>/fold_0/test/preds/<case>.npz (key "seg", uint8). Stock nnU-Net
returns arrays only when it writes no files itself, so the maps are saved here.

Usage: python evaluate.py <run_config.json> <dataset_id>
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "nntinyunet_orig"))


def main():
    cfg_path, dataset_id = os.path.abspath(sys.argv[1]), int(sys.argv[2])
    os.environ["HOPE_RUN_CONFIG"] = cfg_path
    from batchgenerators.utilities.file_and_folder_operations import join, load_json
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw
    from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
    from nnunetv2.utilities.utils import create_lists_from_splitted_dataset_folder
    # inference.py imports predictor variants of the authors' nnU-Net fork, which only its own
    # loaders use; stand-ins let the metric code import against stock nnU-Net.
    import types
    for mod, names in (("nnunetv2.inference.variants", ()),
                       ("nnunetv2.inference.variants.MonaiPredictors", ("UNETRPredictor", "UNetPlusPlusPredictor")),
                       ("nnunetv2.inference.variants.UNeXtPredictor", ("UNeXtPredictor",))):
        if mod not in sys.modules:
            stub = types.ModuleType(mod)
            for n in names:
                setattr(stub, n, nnUNetPredictor)
            sys.modules[mod] = stub
    import inference as xt
    from trainer import HopeCoreTrainer

    name = maybe_convert_to_dataset_name(dataset_id)
    plans = load_json(join(nnUNet_preprocessed, name, "nnUNetPlans.json"))
    dataset_json = load_json(join(nnUNet_preprocessed, name, "dataset.json"))
    device = torch.device("cuda")
    trainer = HopeCoreTrainer(plans=dict(plans, continue_training=False), configuration="2d", fold=0,
                              dataset_json=dataset_json, device=device)
    trainer.enable_deep_supervision = False
    trainer.initialize()
    trainer.load_checkpoint(join(trainer.output_folder, "checkpoint_final.pth"))
    trainer.set_deep_supervision_enabled(False)
    trainer.network.eval()

    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True, device=device, verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    predictor.manual_initialization(trainer.network, trainer.plans_manager, trainer.configuration_manager,
                                    [trainer.network.state_dict()], trainer.dataset_json,
                                    trainer.__class__.__name__, trainer.inference_allowed_mirroring_axes)

    raw_json = xt.load_dataset_json(nnUNet_raw, name)
    source = join(nnUNet_raw, name, "imagesTs")
    cases = create_lists_from_splitted_dataset_folder(source, raw_json["file_ending"])
    pred_dir = join(trainer.output_folder, "test", "preds")
    os.makedirs(pred_dir, exist_ok=True)
    suffix = "_0000" + raw_json["file_ending"]
    predict = predictor.predict_from_files

    def predict_and_save(list_of_lists, *args, **kwargs):
        preds = predict(list_of_lists, *args, **kwargs)
        for files, seg in zip(list_of_lists, preds):
            if seg is not None:
                case = os.path.basename(files[0])[: -len(suffix)]
                np.savez_compressed(join(pred_dir, f"{case}.npz"), seg=np.asarray(seg).astype(np.uint8))
        return preds

    predictor.predict_from_files = predict_and_save
    xt.evaluate_and_save_streaming(
        predictor=predictor, input_cases=cases, output_targets=None, test_dataset_name=name,
        dataset_json=raw_json, split="Ts", mini_batch_size=int(trainer.configuration_manager.batch_size),
        largest_component=False, num_classes=len(raw_json["labels"]),
        multi_label=xt.infer_multilabel_from_dataset_json(raw_json),
        results_csv_path=join(trainer.output_folder, "test", "results.csv"), overwrite=True)


if __name__ == "__main__":
    main()
