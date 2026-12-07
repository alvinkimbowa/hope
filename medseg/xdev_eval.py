"""Cross-device evaluation of runs trained on one device of a monounetv2 dataset family.

Predicts the training device's fold-0 validation split (in-domain) and every image of each held-out
device (imagesTr of its own dataset id) with nnU-Net's sliding window (step 0.5, Gaussian, mirroring),
and scores them with nntinyunet_orig's evaluate_and_save_streaming. Following monounetv2's protocol,
each prediction is reduced to its largest connected component per class before scoring. Writes
<run>/fold_0/xdev/<test dataset>/results.csv and image_wise_results_<test dataset>.csv.

Usage: python xdev_eval.py <run folder>
A run folder is either one of ours (results/nnUNet_results/<dataset>/<config name>) or a stock
nnU-Net run (results/nnunet_<tag>/<dataset>/<trainer>__<plans>__<configuration>).
"""

import glob
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECTS = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ["nnUNet_raw"] = os.path.join(PROJECTS, "monounetv2", "data", "nnUNet_raw")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECTS, "nntinyunet_orig"))

import torch  # noqa: E402

FAMILIES = {"Dataset081_BUSBRA_GE_Logiq_7": ["Dataset080_BUSBRA_GE_Logiq_5", "Dataset082_BUSBRA_Toshiba_Aplio_300",
                                             "Dataset083_BUSBRA_U_Systems"],
            "Dataset089_Echo_CardiacUDA": ["Dataset093_Echo_CardiacNet", "Dataset090_Echo_EchoCP"]}


def scorer():
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    for mod, names in (("nnunetv2.inference.variants", ()),
                       ("nnunetv2.inference.variants.MonaiPredictors", ("UNETRPredictor", "UNetPlusPlusPredictor")),
                       ("nnunetv2.inference.variants.UNeXtPredictor", ("UNeXtPredictor",))):
        if mod not in sys.modules:
            stub = types.ModuleType(mod)
            for n in names:
                setattr(stub, n, nnUNetPredictor)
            sys.modules[mod] = stub
    import inference
    return inference


def predictor_for(run_dir, dataset):
    from batchgenerators.utilities.file_and_folder_operations import join, load_json
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.paths import nnUNet_preprocessed
    device = torch.device("cuda")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True, device=device, verbose=False,
                                verbose_preprocessing=False, allow_tqdm=False)
    if os.path.exists(join(run_dir, "model_summary.json")):
        cfg = load_json(join(run_dir, "model_summary.json"))["config"]
        cfg_path = (glob.glob(join(HERE, "configs", "*", f"{cfg['name']}.json")) or [None])[0]
        os.environ["HOPE_RUN_CONFIG"] = cfg_path
        from trainer import HopeCoreTrainer
        plans = load_json(join(nnUNet_preprocessed, dataset, "nnUNetPlans.json"))
        dj = load_json(join(nnUNet_preprocessed, dataset, "dataset.json"))
        trainer = HopeCoreTrainer(plans=dict(plans, continue_training=False), configuration="2d", fold=0,
                                  dataset_json=dj, device=device)
        trainer.enable_deep_supervision = False
        trainer.initialize()
        trainer.load_checkpoint(join(trainer.output_folder, "checkpoint_final.pth"))
        trainer.set_deep_supervision_enabled(False)
        trainer.network.eval()
        predictor.manual_initialization(trainer.network, trainer.plans_manager, trainer.configuration_manager,
                                        [trainer.network.state_dict()], trainer.dataset_json,
                                        trainer.__class__.__name__, trainer.inference_allowed_mirroring_axes)
        batch = int(trainer.configuration_manager.batch_size)
    else:
        predictor.initialize_from_trained_model_folder(run_dir, (0,), "checkpoint_final.pth")
        batch = int(predictor.configuration_manager.batch_size)
    return predictor, batch


def main():
    from batchgenerators.utilities.file_and_folder_operations import join, load_json
    from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw
    run_dir = os.path.abspath(sys.argv[1])
    dataset = os.path.basename(os.path.dirname(run_dir))
    xt = scorer()
    predictor, batch = predictor_for(run_dir, dataset)
    val_ids = set(load_json(join(nnUNet_preprocessed, dataset, "splits_final.json"))[0]["val"])
    for test in [dataset] + FAMILIES[dataset]:
        out = join(run_dir, "fold_0", "xdev", test, "results.csv")
        if os.path.exists(out):
            continue
        raw_json = xt.load_dataset_json(nnUNet_raw, test)
        ending = raw_json["file_ending"]
        images = sorted(glob.glob(join(nnUNet_raw, test, "imagesTr", f"*_0000{ending}")))
        if test == dataset:
            images = [p for p in images if os.path.basename(p)[: -len("_0000" + ending)] in val_ids]
        cases = [[p] for p in images]
        xt.evaluate_and_save_streaming(
            predictor=predictor, input_cases=cases, output_targets=None, test_dataset_name=test,
            dataset_json=raw_json, split="Tr", mini_batch_size=batch, largest_component=True,
            num_classes=len(raw_json["labels"]), multi_label=xt.infer_multilabel_from_dataset_json(raw_json),
            results_csv_path=out, overwrite=True)


if __name__ == "__main__":
    main()
