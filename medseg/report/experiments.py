"""The experiment log as data, and the gatherer that fills its run tables: writes results/report/log.json.

Each entry is one batch of runs launched to test one idea: why (`background`), what it was expected
to show (`hypotheses`, each with a verdict of holds / fails / mixed / pending and a one-line note),
the setup, run tables, `result` and `decision` bullets. Entries are listed oldest first; the page
shows them newest first. Setup says the entry's defaults once; row labels name only what differs.

A table is {"title", "metric", "cols": [column keys], "rows": [...]}; a row names where its values
come from:
    bench(label, config)            our run on the benchmark datasets: test Dice from data_full.json
    xtiny(label, config, epochs)    XTinyU-Net baseline on the benchmark datasets, from data_full.json
    xdev(label, root, run)          a cross-device run: <root>/<train dataset>/<run>/fold_0/xdev/<test>/results.csv
    xdev_ref(label, run)            a monounetv2-era XTinyU-Net run scored by xtinyunet: fold_0/test/<test>/metrics.csv
    vit(label, cfg, init)           a vit/run_vit.py run: fold-0 validation Dice
    xtf(label, cfg)                 an XTinyFormer scratch run from xtinyformer/results/comparison.csv
    init_diag(label, cfg, mode)     diagnostics of a compressed ViT init, from vit/inits/diag.json
"""

import csv
import glob
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
MEDSEG = os.path.dirname(HERE)
HOPE = os.path.dirname(MEDSEG)
PROJECTS = os.path.dirname(HOPE)
OUT = os.path.join(MEDSEG, "results", "report")
OURS = os.path.join(MEDSEG, "results", "nnUNet_results")
XT_NN = os.path.join(PROJECTS, "xtinyunet", "data", "nnUNet_results", "nnunet")
VIT = os.path.join(HOPE, "vit", "results")

BENCH = ["Dataset301_busbra", "Dataset302_EchoNet-Dynamic", "Dataset309_FIVES", "Dataset306_ACDC"]
VIT_DS = ["Dataset306_ACDC", "Dataset309_FIVES", "Dataset301_busbra", "Dataset302_EchoNet-Dynamic"]
XTF_NAME = {"Dataset137_BraTS2021": "BraTS2021", "Dataset306_ACDC": "ACDC", "Dataset309_FIVES": "FIVES", "Dataset301_busbra": "BUS-BRA",
            "Dataset302_EchoNet-Dynamic": "EchoNet-Dynamic"}
FAMILIES = {"Dataset081_BUSBRA_GE_Logiq_7": ["Dataset081_BUSBRA_GE_Logiq_7", "Dataset080_BUSBRA_GE_Logiq_5",
                                             "Dataset082_BUSBRA_Toshiba_Aplio_300", "Dataset083_BUSBRA_U_Systems"],
            "Dataset089_Echo_CardiacUDA": ["Dataset089_Echo_CardiacUDA", "Dataset093_Echo_CardiacNet",
                                           "Dataset090_Echo_EchoCP"]}
SHORT = {"Dataset301_busbra": "BUS-BRA", "Dataset302_EchoNet-Dynamic": "Echo", "Dataset309_FIVES": "FIVES",
         "Dataset306_ACDC": "ACDC", "Dataset137_BraTS2021": "BraTS",
         "Dataset081_BUSBRA_GE_Logiq_7": "GE Logiq 7", "Dataset080_BUSBRA_GE_Logiq_5": "GE Logiq 5",
         "Dataset082_BUSBRA_Toshiba_Aplio_300": "Toshiba", "Dataset083_BUSBRA_U_Systems": "U-Systems",
         "Dataset089_Echo_CardiacUDA": "CardiacUDA", "Dataset093_Echo_CardiacNet": "CardiacNet",
         "Dataset090_Echo_EchoCP": "EchoCP"}


def bench(label, config, ref=False):
    return {"kind": "bench", "label": label, "config": config, "ref": ref}


def xtiny(label, config, epochs, ref=True):
    return {"kind": "bench", "label": label, "config": f"xtiny:{config}@{epochs}", "ref": ref}


def xdev(label, roots, run, ref=False):
    return {"kind": "xdev", "label": label, "roots": roots, "run": run, "ref": ref}


def xdev_ref(label, run):
    return {"kind": "xdev_ref", "label": label, "run": run, "ref": True}


def vit(label, cfg, init):
    return {"kind": "vit", "label": label, "cfg": cfg, "init": init}


def xtf(label, cfg):
    return {"kind": "xtf", "label": label, "cfg": cfg, "ref": True}


def init_diag(label, cfg, mode):
    return {"kind": "init", "label": label, "cfg": cfg, "mode": mode}


def kd(label, run):
    return {"kind": "kd", "label": label, "run": run}


def teacher(label):
    return {"kind": "teacher", "label": label, "ref": True}


def orig(label, run, ref=False):
    return {"kind": "orig", "label": label, "run": run, "ref": ref}


SEEDS = lambda name: [name.replace("_e100", s + "_e100") for s in ("", "_s1", "_s2")]  # noqa: E731
OURS_REPS = lambda name: [(OURS, n) for n in SEEDS(name)]  # noqa: E731
NN_REPS = [(os.path.join(MEDSEG, "results", f"nnunet_rep{i}"), "nnUNetTrainer_100epochs__nnUNetPlans__2d_xtiny8")
           for i in range(3)]

EXPERIMENTS = [
    {
        "id": 1, "date": "2026-12-06", "title": "HOPE-chosen cores from an ImageNet CNN vs the same cores from scratch",
        "background": [
            "**Question.** Can HOPE turn a pretrained ImageNet CNN into a compact encoder that beats XTinyU-Net "
            "at a smaller or equal size on BUS-BRA, Echo, FIVES, ACDC and BraTS?",
            "**Method.** HOPE scores each neuron by `‖w_out‖·√v` (v from BN statistics), keeps a core per block, "
            "and folds the mean of removed neurons into biases. The core feeds a tiny UperNet-style decoder.",
        ],
        "hypotheses": [
            {"verdict": "mixed", "text": "A HOPE core beats the same architecture trained from scratch.",
             "note": "Better on FIVES and ACDC, level on Echo, worse on BUS-BRA."},
            {"verdict": "fails", "text": "Letting HOPE evict whole channels (budget-driven) beats keeping k per block.",
             "note": "Eviction is lower on BUS-BRA, FIVES and ACDC, level on Echo."},
            {"verdict": "mixed", "text": "A ~20k HOPE core beats XTinyU-Net tiny8 (100 ep) at matched size.",
             "note": "Above on ACDC, below on BUS-BRA, Echo and FIVES."},
            {"verdict": "holds", "text": "A medium (~65k) core gains over the small one.",
             "note": "Higher on BUS-BRA, Echo and FIVES; ACDC still training."},
            {"verdict": "holds", "text": "Full-resolution stages matter for thin structures (sandwich vs stride-4 logits upsampled).",
             "note": "FIVES falls steeply without them; small loss elsewhere."},
            {"verdict": "holds", "text": "The high-resolution stages need skips from the image itself (sandwich vs decoder-only stages).",
             "note": "On FIVES, decoder-only stages recover part of the gap to the sandwich, not all of it."},
        ],
        "setup": [
            "100 epochs, nnU-Net v2 SGD recipe, fold 0, test-split Dice (imagesTs). BraTS runs were 1000-epoch only "
            "(exp 3), so it has no column here. FLOPs for one patch of each model's BUS-BRA input.",
            "Small (S): ~20k params, width 8; medium (M): ~65k, width 16. `sand` = the fm_adaptation sandwich "
            "high-resolution path; `u4`/`u6` = keep the top 4/6 neurons per block; `ev` = budget eviction.",
        ],
        "tables": [{
            "title": "Test Dice (%)", "cols": BENCH,
            "rows": [
                xtiny("XTinyU-Net tiny8", "2d_tiny8", 100), xtiny("XTinyU-Net tiny16", "2d_tiny16", 100),
                bench("S, HOPE, u4", "S_hope_u4_sand_e100"), bench("S, scratch, u4", "S_scr_u4_sand_e100"),
                bench("S, HOPE, eviction", "S_hope_ev_sand_e100"), bench("S, scratch, eviction", "S_scr_ev_sand_e100"),
                bench("S, HOPE, u4, decoder-only hi-res", "S_hope_u4_dec_e100"),
                bench("S, HOPE, u4, stride-4 stem", "S_hope_u4_s4_e100"),
                bench("S, HOPE, u4, encoder lr ×0.1", "S_hope_u4_sand_lr01_e100"),
                bench("M, HOPE, u6", "M_hope_u6_sand_e100"), bench("M, scratch, u6", "M_scr_u6_sand_e100"),
            ]}],
        "result": [
            "**HOPE init is not a consistent win at this size.** The pretrained core helps on the two datasets "
            "with the most texture (FIVES vessels, ACDC), and is neutral or worse on the ultrasound sets.",
            "**Uniform-k beats eviction.** Keeping a few neurons in every block preserves the pretrained "
            "hierarchy; eviction empties whole stages.",
            "**The sandwich high-resolution path is what makes FIVES work.** Upsampling stride-4 logits loses "
            "most thin vessels; full-resolution decoder stages without image skips recover only part of them.",
        ],
        "decision": [
            "**CNN cores are near XTinyU-Net, not past it.** XTinyU-Net already shows tiny CNNs work, so "
            "the CNN path has little headroom (the user's steer); the next effort goes to transformers "
            "and cross-device tests.",
        ],
    },
    {
        "id": 2, "date": "2026-12-06", "title": "Repeat seed and target-dataset BN statistics",
        "background": ["**Back to exp 1.** The S HOPE/scratch gap is about one point, near seed noise for 100-epoch runs."],
        "hypotheses": [
            {"verdict": "pending", "text": "The exp 1 gap between HOPE and scratch survives a second seed.",
             "note": "Seed-1 runs on benchmark datasets cancelled in favour of the cross-device runs (exp 4)."},
            {"verdict": "pending", "text": "Choosing the core from BN statistics measured on the target data (tbn) beats ImageNet BN statistics.",
             "note": "Runs cancelled; config kept for later."},
        ],
        "setup": ["As exp 1; `tbn` re-estimates every BN layer's mean and variance on target patches before scoring."],
        "tables": [{
            "title": "Test Dice (%)", "cols": BENCH,
            "rows": [bench("S, HOPE, u4", "S_hope_u4_sand_e100"),
                     bench("S, HOPE, u4, target BN", "S_tbn_u4_sand_e100"),
                     bench("M, HOPE, u6, target BN", "M_tbn_u6_sand_e100")]}],
        "result": ["**Not run to completion.** Cancelled when the user redirected the work."],
        "decision": ["**Seeds move to exp 4,** where repeats are needed anyway for the cross-device spread."],
    },
    {
        "id": 3, "date": "2026-12-06", "title": "1000-epoch finals of the CNN cores (paused)",
        "background": ["**Back to exp 1.** Planned as the paper-length runs for the four core sizes."],
        "hypotheses": [],
        "setup": ["1000 epochs; XS, S, M and M15 cores, HOPE and scratch. Paused after a few epochs: only the final "
                  "method gets a 1000-epoch run, and none is final yet."],
        "tables": [],
        "result": ["**Paused, not finished.** No checkpoint was kept; a restart begins from scratch."],
        "decision": ["**Restart only for the method that wins exp 4 or exp 5.**"],
    },
    {
        "id": 4, "date": "2026-12-07", "title": "Cross-device generalisation: train on one device, test on the others",
        "background": [
            "**Why.** XTinyU-Net still loses many points on unseen ultrasound devices (monounetv2's datasets). "
            "A core taken from a network pretrained on a million natural images might carry features that "
            "transfer across devices better than features learned from one device.",
        ],
        "hypotheses": [
            {"verdict": "fails", "text": "A HOPE core loses less Dice on held-out devices than the same core from scratch.",
             "note": "Level on most held-out devices; behind on U-Systems."},
            {"verdict": "fails", "text": "A HOPE core beats stock XTinyU-Net xtiny8 (100 ep) on the held-out devices.",
             "note": "Behind on Toshiba and U-Systems (BUS-BRA) and on EchoCP (Echo)."},
        ],
        "setup": [
            "100 epochs, fold 0. Train on GE Logiq 7 (BUS-BRA) or CardiacUDA (Echo). In-domain = the training "
            "device's fold-0 validation split (shaded); the rest are every image of the other devices.",
            "Scored as in monounetv2: largest connected component per class, sliding window with mirroring. "
            "Each value is the mean over the seeds finished so far; the run count is in the Runs column.",
            "S core = exp 1's S, HOPE, u4 (~20k params).",
        ],
        "tables": [
            {"title": "BUS-BRA, trained on GE Logiq 7: Dice (%)", "cols": FAMILIES["Dataset081_BUSBRA_GE_Logiq_7"],
             "train": "Dataset081_BUSBRA_GE_Logiq_7", "runs_col": True,
             "rows": [xdev_ref("XTinyU-Net xtiny8, 1000 ep (monounetv2 run)", "nnUNetTrainer__nnUNetPlans__2d_xtiny8"),
                      xdev("XTinyU-Net xtiny8", NN_REPS, None),
                      xdev("S core, HOPE", OURS_REPS("S_hope_u4_sand_e100"), None),
                      xdev("S core, scratch", OURS_REPS("S_scr_u4_sand_e100"), None)]},
            {"title": "Echo, trained on CardiacUDA: Dice (%)", "cols": FAMILIES["Dataset089_Echo_CardiacUDA"],
             "train": "Dataset089_Echo_CardiacUDA", "runs_col": True,
             "rows": [xdev_ref("XTinyU-Net xtiny8, 1000 ep (monounetv2 run)", "nnUNetTrainer__nnUNetPlans__2d_xtiny8"),
                      xdev("XTinyU-Net xtiny8", NN_REPS, None),
                      xdev("S core, HOPE", OURS_REPS("S_hope_u4_sand_e100"), None),
                      xdev("S core, scratch", OURS_REPS("S_scr_u4_sand_e100"), None)]},
        ],
        "result": [
            "**On BUS-BRA the HOPE/UperNet cores generalise much worse than XTinyU-Net.** Both the HOPE and the "
            "scratch core fall far behind on Toshiba and U-Systems, so the cause is the architecture (decoder and "
            "sandwich path), not the initialisation.",
            "**HOPE and scratch cores are level on held-out devices,** each ahead on some and behind on others "
            "by less than the spread across seeds.",
            "**On Echo the cores are level with XTinyU-Net in domain and on CardiacNet.**",
            "**On Echo the cores trail XTinyU-Net on EchoCP** by more than they did with fewer seeds.",
        ],
        "decision": [
            "**The cross-device gain has to come from inside XTinyU-Net,** not from replacing it with an "
            "ImageNet-derived encoder and UperNet decoder. Open question for review.",
        ],
    },
    {
        "id": 5, "date": "2026-12-07", "title": "HOPE for transformers: compress DINOv3 ViT-S/16 into XTinyFormer",
        "background": [
            "**Why.** XTinyFormer (XTinyU-Net's transformer sibling) drops steeply as it shrinks: XT-12 is far below "
            "XT-48, while tiny CNNs hold up. A good initialisation is where a pretrained model could help most.",
            "**Method.** Fold LayerNorm and LayerScale into the linear layers and centre every residual write, so "
            "the residual stream can be rotated freely (SliceGPT). Read it through its top PCA directions on target "
            "patches, keep the 3 heads with the most output energy (each value/output map cut to its best "
            "low-rank fit under the input covariance), and keep the MLP neurons with the highest HOPE capacity "
            "`‖w_out‖·std(GELU(h))`, folding the mean of everything dropped into biases. RoPE periods are kept "
            "exactly by choosing a subset of the teacher's frequencies.",
        ],
        "hypotheses": [
            {"verdict": "fails", "text": "A HOPE-compressed init beats XTinyFormer from scratch at every size.",
             "note": "Level or slightly ahead at XT-24 except FIVES, where it is behind; behind at XT-12."},
            {"verdict": "fails", "text": "The HOPE choice of directions, heads and neurons matters, not only the pretrained weights.",
             "note": "It matters, but in the wrong direction: random choices through the same mapping beat HOPE's."},
            {"verdict": "holds", "text": "Pretrained DINOv3 weights, mapped into the small model, help training.",
             "note": "The random-choice init beats scratch at XT-24 on ACDC, BUS-BRA and Echo."},
        ],
        "setup": [
            "XTinyFormer recipe unchanged (AdamW 3e-4, warmup, drop path 0.2, 100 epochs); only the encoder's "
            "initial weights differ. Fold-0 validation Dice, as XTinyFormer reports.",
            "Inits use 128 training images per dataset. Teacher: DINOv3 ViT-S/16 (21.6M params).",
        ],
        "tables": [
            {"title": f"{size}: validation Dice (%)", "cols": VIT_DS,
             "rows": [xtf("Scratch (XTinyFormer's run)", size), vit("Scratch (rerun)", size, "scratch"),
                      vit("HOPE init", size, "hope"), vit("Random-choice init", size, "random")]}
            for size in ("XT-12", "XT-24", "XT-48")
        ] + [
            {"title": "Init diagnostics: cosine between student and teacher final features, 8 held-out patches", "cols": VIT_DS,
             "metric": "cos", "rows": [init_diag(f"{size}, {mode}", size, mode)
                                        for size in ("XT-12", "XT-24", "XT-48") for mode in ("hope", "random")]},
        ],
        "result": [
            "**HOPE inits stay close to the teacher at XT-48 and XT-24; random choices do not.** Through the same "
            "mapping, random directions, heads and neurons keep little of the teacher's final features.",
            "**At XT-12 little of the teacher survives either way.** Eleven residual directions cannot carry "
            "DINOv3's features, so XT-12 tests whether a weak start still helps training.",
            "**Rebuilding an init reproduces its saved weights exactly.**",
            "**Closeness to the teacher does not predict the trained result.** The init closest to the teacher "
            "(HOPE) trains worse than one that keeps little of the teacher's final features (random choice).",
            "**HOPE's choices write much more strongly into the residual stream.** Its kept MLP neurons and "
            "heads have several times the output norm of random ones, consistent with the PCA basis and "
            "capacity scores following DINOv3's few very large activation directions.",
        ],
        "decision": [
            "**Find which HOPE choice hurts (exp 6)** before changing the method.",
        ],
    },
]


EXPERIMENTS.append({
    "id": 6, "date": "2026-12-07", "title": "Which HOPE choice makes the ViT init train worse than random?",
    "background": [
        "**Back to exp 5.** Random directions, heads and neurons beat HOPE's at XT-24. HOPE makes two kinds of "
        "choice: the residual basis (top PCA directions) and the selections inside each block (heads by output "
        "energy with whitened low-rank value/output maps, MLP neurons by capacity).",
    ],
    "hypotheses": [
        {"verdict": "mixed", "text": "The PCA basis is what hurts: it spends most of the student's few residual "
         "directions on DINOv3's very large activation directions.",
         "note": "On ACDC a random basis alone recovers the random-choice score; on BUS-BRA every variant is within noise."},
        {"verdict": "mixed", "text": "HOPE's selections inside blocks are not what hurts.",
         "note": "PCA basis with random selections lands between HOPE and random choice on ACDC, level with HOPE on BUS-BRA."},
    ],
    "setup": ["As exp 5, XT-24 on ACDC and BUS-BRA (the two largest gaps between HOPE and random choice)."],
    "tables": [
        {"title": "XT-24: validation Dice (%)", "cols": ["Dataset306_ACDC", "Dataset301_busbra"],
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-24"), vit("Scratch (rerun)", "XT-24", "scratch"),
                  vit("PCA basis, HOPE selections (HOPE init)", "XT-24", "hope"),
                  vit("Random basis, HOPE selections", "XT-24", "rbasis"),
                  vit("PCA basis, random selections", "XT-24", "rsel"),
                  vit("Random basis, random selections (random init), draw 1", "XT-24", "random"),
                  vit("Random basis, random selections (random init), draw 2", "XT-24", "random_s1")]},
    ],
    "result": [
        "**The noise is as large as the effects.** Two draws of the random-choice init differ by several points on "
        "ACDC, as much as the gap between HOPE and random choice.",
        "**On ACDC the evidence points at the basis;** on BUS-BRA nothing separates the variants.",
        "**Every compressed init is at or above scratch on ACDC and BUS-BRA.**",
    ],
    "decision": [
        "**Measure training noise directly (exp 8)** before reading single-run differences: retrain the HOPE init "
        "and scratch with a second training seed.",
    ],
})

EXPERIMENTS.append({
    "id": 7, "date": "2026-12-07", "title": "Seed spread of the random-choice init, and a basis that ignores dimension scale",
    "background": [
        "**Back to exp 5.** The random-choice init's lead over HOPE is a few points from one draw. A second draw "
        "of random directions, heads and neurons shows how much of the lead is luck.",
        "**Back to exp 5.** If the PCA basis is spent on DINOv3's few very large residual dimensions, taking the "
        "basis from the correlation matrix (each dimension standardised first) should keep HOPE's closeness to "
        "the teacher without that bias. Queued before exp 6 reports, so GPUs do not idle.",
    ],
    "hypotheses": [
        {"verdict": "pending", "text": "The random-choice init beats HOPE for a second random draw too.",
         "note": "XT-24, all four datasets."},
        {"verdict": "pending", "text": "A correlation-matrix basis with HOPE selections trains at least as well as the random-choice init.",
         "note": "XT-24, ACDC and BUS-BRA."},
    ],
    "setup": ["As exp 5. Scratch reruns fill in datasets where only XTinyFormer's own scratch run exists."],
    "tables": [
        {"title": "XT-24: validation Dice (%)", "cols": VIT_DS,
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-24"), vit("Scratch (rerun)", "XT-24", "scratch"),
                  vit("HOPE init", "XT-24", "hope"), vit("Correlation basis, HOPE selections", "XT-24", "corr"),
                  vit("Random-choice init, draw 1", "XT-24", "random"),
                  vit("Random-choice init, draw 2", "XT-24", "random_s1")]},
        {"title": "XT-12: validation Dice (%)", "cols": VIT_DS,
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-12"), vit("Scratch (rerun)", "XT-12", "scratch"),
                  vit("HOPE init", "XT-12", "hope"), vit("Random-choice init", "XT-12", "random")]},
    ],
    "result": ["**Running.**"],
    "decision": [],
})

EXPERIMENTS.append({
    "id": 8, "date": "2026-12-07", "title": "Training-seed noise of the XT-24 runs",
    "background": [
        "**Back to exp 6.** Single-run differences of a few points cannot be read without knowing the run-to-run spread.",
        "**A second init seed of the HOPE init changes only the rotation of the student's residual basis,** which "
        "leaves the network's function unchanged; any difference comes from training.",
    ],
    "hypotheses": [
        {"verdict": "fails", "text": "Two training seeds of the same init differ by less than the HOPE vs random-choice gap.",
         "note": "On ACDC one init's three training seeds span more than the gap between any two arms."},
        {"verdict": "mixed", "text": "With three runs per arm, some compressed init beats scratch on ACDC and BUS-BRA by more than the spread.",
         "note": "On BUS-BRA random choice does; on ACDC no arm separates from scratch."},
    ],
    "setup": ["As exp 5, XT-24. Three runs per arm on ACDC and BUS-BRA: scratch, HOPE init, correlation basis "
              "(exp 7) and random choice (a new random draw per run). Seed 1 of the HOPE init also on Echo and FIVES."],
    "tables": [
        {"title": "XT-24: validation Dice (%)", "cols": VIT_DS,
         "rows": [vit(f"Scratch, seed {k}", "XT-24", "scratch" + (f"_s{k}" if k else "")) for k in range(3)]
                 + [vit(f"HOPE init, seed {k}", "XT-24", "hope" + (f"_s{k}" if k else "")) for k in range(3)]
                 + [vit(f"Correlation basis, HOPE selections, seed {k}", "XT-24", "corr" + (f"_s{k}" if k else "")) for k in range(3)]
                 + [vit(f"Random-choice init, draw {k + 1}", "XT-24", "random" + (f"_s{k}" if k else "")) for k in range(3)]},
    ],
    "result": [
        "**ACDC at XT-24 is too noisy to rank inits with three runs.** One init's training seeds span several points.",
        "**On BUS-BRA, random choice is the only arm clearly above scratch:** all three of its runs beat the best "
        "scratch run, and they are the tightest of any arm.",
        "**HOPE's own choice is level with scratch on both datasets;** the correlation basis lands between.",
        "**Echo is flat:** every init and scratch within about a point.",
    ],
    "decision": [],
})

EXPERIMENTS.append({
    "id": 9, "date": "2026-12-07", "title": "Does the random-choice gain on BUS-BRA hold at XT-12 and XT-48, and on BraTS?",
    "background": [
        "**Back to exp 8.** On BUS-BRA at XT-24, three random-choice runs all beat the best of three scratch runs; "
        "HOPE's own choice is level with scratch. The ACDC spread is too wide to separate any arm.",
    ],
    "hypotheses": [
        {"verdict": "holds", "text": "A random-choice compressed DINOv3 init beats scratch on BUS-BRA at XT-12 and XT-48 too.",
         "note": "Every compressed-init run beats every scratch run at both sizes."},
        {"verdict": "fails", "text": "The same holds on BraTS at XT-24.",
         "note": "Three runs each: the init's runs scatter around a tight scratch cluster, same mean."},
    ],
    "setup": ["As exp 5. Each random-choice run uses a new random draw."],
    "tables": [
        {"title": "XT-48: validation Dice (%)", "cols": ["Dataset301_busbra"],
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-48")]
                 + [vit(f"Scratch, seed {k}", "XT-48", "scratch" + (f"_s{k}" if k else "")) for k in range(2)]
                 + [vit(f"HOPE init, seed {k}", "XT-48", "hope" + (f"_s{k}" if k else "")) for k in range(2)]
                 + [vit(f"Random-choice init, draw {k + 1}", "XT-48", "random" + (f"_s{k}" if k else "")) for k in range(2)]},
        {"title": "XT-12: validation Dice (%)", "cols": ["Dataset306_ACDC", "Dataset301_busbra"],
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-12")]
                 + [vit(f"Scratch, seed {k}", "XT-12", "scratch" + (f"_s{k}" if k else "")) for k in range(2)]
                 + [vit("HOPE init", "XT-12", "hope")]
                 + [vit(f"Random-choice init, draw {k + 1}", "XT-12", "random" + (f"_s{k}" if k else "")) for k in range(3)]},
        {"title": "XT-24: validation Dice (%)", "cols": ["Dataset309_FIVES", "Dataset302_EchoNet-Dynamic"],
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-24")]
                 + [vit(f"Scratch, seed {k}", "XT-24", "scratch" + (f"_s{k}" if k else "")) for k in range(2)]
                 + [vit(f"HOPE init, seed {k}", "XT-24", "hope" + (f"_s{k}" if k else "")) for k in range(2)]
                 + [vit(f"Random-choice init, draw {k + 1}", "XT-24", "random" + (f"_s{k}" if k else "")) for k in range(2)]},
        {"title": "BraTS, XT-24: validation Dice (%)", "cols": ["Dataset137_BraTS2021"],
         "rows": [xtf("Scratch (XTinyFormer's run)", "XT-24")]
                 + [vit(f"Scratch, seed {k}", "XT-24", "scratch" + (f"_s{k}" if k else "")) for k in range(3)]
                 + [vit(f"Random-choice init, draw {k + 1}", "XT-24", "random" + (f"_s{k}" if k else "")) for k in range(3)]},
    ],
    "result": [
        "**On BUS-BRA the compressed init beats scratch at all three sizes,** by a margin larger than the spread "
        "of either arm.",
        "**At XT-48 HOPE's choice and random choice are level;** at XT-12 HOPE's choice falls below scratch.",
        "**ACDC at XT-12 shows no separation;** FIVES is worse with any pretrained init at XT-24 (both scratch "
        "runs above all four pretrained runs); Echo is flat; BraTS shows no gain.",
    ],
    "decision": [
        "**Candidate method: compress DINOv3 into XTinyFormer with a random choice.** Check that its gain "
        "survives 1000 epochs (exp 10) before calling it the method.",
    ],
})

EXPERIMENTS.append({
    "id": 10, "date": "2026-12-07", "title": "Does the compressed-init gain survive 1000 epochs?",
    "background": [
        "**Back to exps 8 and 9.** At 100 epochs a compressed DINOv3 init (random choice) beats scratch on BUS-BRA "
        "at every size tried and leads on ACDC. An init's gain often shrinks with longer training; only the "
        "candidate method gets the full schedule.",
    ],
    "hypotheses": [
        {"verdict": "holds", "text": "The random-choice compressed init still beats scratch after 1000 epochs.",
         "note": "Ahead on both datasets; one run per arm, so the size of the gap is uncertain."},
    ],
    "setup": ["As exp 5 with 1000 epochs (warmup scaled with it). Random-choice init: draw 1 of exp 8."],
    "tables": [
        {"title": "XT-24, 1000 epochs: validation Dice (%)", "cols": ["Dataset306_ACDC", "Dataset301_busbra"],
         "rows": [vit("Scratch", "XT-24", "scratch_e1000"), vit("Random-choice init", "XT-24", "random_e1000")]},
    ],
    "result": [
        "**The gain survives full training on both datasets.** On BUS-BRA it shrinks from its 100-epoch size; on "
        "ACDC, where 100 epochs could not separate the arms, it is larger at 1000.",
        "**Longer training matters far more than the init:** both arms gain several times more from 1000 epochs "
        "than the init adds. XT-24 still trails XTinyU-Net tiny8 on ACDC.",
    ],
    "decision": [
        "**Open for review:** repeat the 1000-epoch pair (one run each so far), and whether to extend it to XT-12 "
        "and XT-48 or to the cross-device datasets.",
    ],
})


TEACHERS = os.path.join(os.path.dirname(os.path.dirname(MEDSEG)), "nntinyunet_orig", "data", "nnUNet_results", "nnunet")
KD_DS = ["Dataset301_busbra", "Dataset302_EchoNet-Dynamic", "Dataset306_ACDC", "Dataset309_FIVES", "Dataset137_BraTS2021"]

EXPERIMENTS.append({
    "id": 11, "date": "2026-12-08", "title": "How small can a pruned or distilled nnU-Net go?",
    "background": [
        "**Back to exps 4 to 10.** Neither HOPE's choice of what to keep nor a pretrained start moved the tiny "
        "models much. Before looking for a better way to use pretrained models, find the reference a tiny model "
        "can reach at all: prune and distil a full trained nnU-Net down to XTinyU-Net's own widths.",
        "**Reading it.** If pruning or distillation keeps the teacher's Dice at a size, that size can do it and "
        "XTinyU-Net from scratch has room to improve. If neither does, that size is probably near its limit for "
        "this architecture (a failure of two methods, not a proof).",
    ],
    "hypotheses": [
        {"verdict": "fails", "text": "Distillation from the full nnU-Net lifts xtiny4 and xtiny8 above the same model from scratch."},
        {"verdict": "fails", "text": "Starting from the pruned teacher lifts them above scratch."},
        {"verdict": "fails", "text": "Pruning plus distillation closes most of the gap to the full nnU-Net at xtiny8."},
        {"verdict": "fails", "text": "A stronger pretrained teacher (DINOv3 ConvNeXt-T, fine-tuned) distils better than the nnU-Net."},
    ],
    "setup": [
        "Teacher: the full 2d nnU-Net of each dataset trained for 100 epochs (the xtinyunet project's runs; its "
        "1000-epoch checkpoints are unfinished on four of the five datasets and are not used). Students: "
        "XTinyU-Net xtiny8 and xtiny4 (the same network with every width capped at 8 or 4), fold 0, nnU-Net's "
        "recipe, 100 epochs unless the row says otherwise; validation Dice.",
        "Pruned: every layer of the teacher cut to the student's widths, keeping the channels with the largest "
        "normalisation scale; a skip connection's channels are chosen once for both ends. \"No training\" scores "
        "the cut network as it is; the short rows fine-tune it for 10 or 25 epochs (learning rate 1e-2 or 1e-3).",
        "Distilled: nnU-Net's loss plus the per-pixel KL divergence to the teacher's outputs at every "
        "deep-supervision scale (weight 1, temperature 1; cross-entropy to the teacher's probabilities on BraTS). "
        "The ConvNeXt-T teacher is the DINOv3 ConvNeXt-T under a U-Net decoder, fine-tuned 100 epochs per dataset; "
        "its full-resolution output is average-pooled to each student scale.",
        "From scratch: the same students with neither, run in this project with the same software.",
    ],
    "tables": [
        {"title": "Pruned from the full nnU-Net with no training, by width: validation Dice (%)", "cols": KD_DS,
         "rows": [orig("Full nnU-Net (100 ep)", "nnUNetTrainer_100epochs__nnUNetPlans__2d", ref=True)]
                 + [kd(f"Cut to xtiny{c}", f"KD_2d_xtiny{c}_prune_kd0_e0") for c in (512, 256, 128, 64, 32, 16, 8, 4)]},
    ] + [
        {"title": f"{size}: validation Dice (%)", "cols": KD_DS,
         "rows": [orig("Full nnU-Net (teacher, 100 ep)", "nnUNetTrainer_100epochs__nnUNetPlans__2d", ref=True),
                  kd("DINOv3 ConvNeXt-T (teacher, 100 ep)", "Teacher_ConvNeXtT_2d"),
                  kd("From scratch", f"KD_2d_{size}_scratch_kd0"),
                  kd("Pruned, 10 ep", f"KD_2d_{size}_prune_kd0_e10"),
                  kd("Pruned, 10 ep, lr 1e-3", f"KD_2d_{size}_prune_kd0_e10_lr0.001"),
                  kd("Pruned, 25 ep, lr 1e-3", f"KD_2d_{size}_prune_kd0_e25_lr0.001"),
                  kd("Pruned", f"KD_2d_{size}_prune_kd0"),
                  kd("Distilled from nnU-Net", f"KD_2d_{size}_scratch_kd1"),
                  kd("Pruned + distilled from nnU-Net", f"KD_2d_{size}_prune_kd1"),
                  kd("Distilled from ConvNeXt-T", f"KD_2d_{size}_scratch_kd1_tconvnext_tiny")]}
        for size in ("xtiny8", "xtiny4")
    ],
    "result": [
        "**Neither pruning nor distillation beats training from scratch at xtiny8 or xtiny4.** Averaged over the "
        "five datasets, against the same model from scratch, the pruned start is +0.0 points at xtiny8 and -0.2 at "
        "xtiny4, distillation from the nnU-Net -0.2 and -0.5, pruning plus distillation -0.2 and -0.6, and "
        "distillation from the stronger ConvNeXt-T teacher +0.1 and -0.2. All of it is within the spread of a "
        "single seed; no dataset gains more than 1 point.",
        "**The gap to the teachers stays.** Even the best of the five ways of starting or teaching it leaves "
        "xtiny8 0.5 to 2.6 points below the full nnU-Net and xtiny4 2.2 to 5.6 points below (from scratch: 0.5 to "
        "2.6 and 2.3 to 5.8).",
        "**Pruning is not quick here.** Cut straight to a small width, the network loses almost everything: "
        "halving the deep stages alone (xtiny256) already drops BUS-BRA to 18.6% and ACDC to 41.4%, and at xtiny8 "
        "every dataset is below 35%. Fine-tuned for 25 epochs, the pruned xtiny8 is still 1 to 4 points below "
        "scratch; only the full 100 epochs bring it level.",
    ],
    "decision": ["**Conclusion:** with nnU-Net's recipe, xtiny8 and xtiny4 reach what this architecture can "
                 "reach at these widths: two methods that use a trained full model, including a stronger "
                 "pretrained one, end where training from scratch ends. Gains have to come from the architecture "
                 "itself, not from the start or the teacher (a failure of these methods, not a proof)."],
})

def kd_params(ds, run):
    """Parameters of an XTinyU-Net width on one dataset, read from that width's untrained pruned run, so every
    row of a table counts the same dataset's input channels and classes."""
    if run.startswith("Teacher_ConvNeXt"):
        import torch
        cp = os.path.join(OURS, ds, run, "fold_0", "checkpoint_final.pth")
        if not os.path.exists(cp):
            return None
        return sum(v.numel() for v in torch.load(cp, map_location="cpu", weights_only=False)["network_weights"].values())
    m = re.search(r"xtiny(\d+)", run)
    sp = os.path.join(OURS, ds, f"KD_2d_xtiny{m[1]}_prune_kd0_e0", "model_stats.json") if m else None
    return json.load(open(sp))["params_total"] if sp and os.path.exists(sp) else None


def mean_dice_csv(path, col="dice"):
    vals = []
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                v = float(r[col])
            except (TypeError, ValueError):
                continue
            if v == v:
                vals.append(v)
    return 100 * statistics.mean(vals) if vals else None


def xdev_value(run_dir, test):
    p = os.path.join(run_dir, "fold_0", "xdev", test, "results.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        for r in csv.DictReader(f):
            if r["class_name"] == "mean":
                return float(r["dice"])  # this scorer already writes percent
    return None


def run_status(run_dir, epochs=100):
    """'queued', 'evaluating' or 'training… <time left>' from the run's newest training log."""
    if not os.path.isdir(run_dir):
        return "queued"
    if os.path.exists(os.path.join(run_dir, "fold_0", "checkpoint_final.pth")):
        return "evaluating"
    logs = sorted(glob.glob(os.path.join(run_dir, "fold_0", "training_log_*.txt")))
    if not logs:
        return "queued"
    text = open(logs[-1]).read()
    done = len(re.findall(r"Epoch time", text))
    times = [float(t) for t in re.findall(r"Epoch time: ([\d.]+) s", text)]
    if not times:
        return "training…"
    left = (epochs - done) * statistics.mean(times[-10:]) / 3600
    return f"training… {left:.1f} h left" if left >= 1 else f"training… {left * 60:.0f} min left"


def best_status(dirs):
    """Status of the repeat nearest to finishing."""
    states = [run_status(d) for d in dirs]
    for prefix in ("evaluating", "training… ", "training…"):
        hits = [s for s in states if s.startswith(prefix)]
        if hits:
            if prefix == "training… ":
                return min(hits, key=lambda s: float(s.split()[1]) * (60 if s.endswith("h left") else 1))
            return hits[0]
    return "queued"


def xtiny_params(train):
    p = os.path.join(XT_NN, train, "nnUNetTrainer__nnUNetPlans__2d_xtiny8", "model_stats.json")
    return json.load(open(p))["num_parameters"] if os.path.exists(p) else None


def vit_dir(ds, cfg, init):
    return os.path.join(VIT, ds, f"nnUNetTrainerXTF_{cfg}_{init}__nnUNetPlans__2d")


def init_diags():
    out = {}
    p = os.path.join(HOPE, "vit", "inits", "diag.json")
    for name, d in (json.load(open(p)) if os.path.exists(p) else {}).items():
        m = re.match(r"(Dataset\d+_.+)_(XT-\d+)_(hope|random)\.pt$", name)
        if m:
            out[(m[1], m[2], m[3])] = d
    return out


def fill_row(row, table, data, xtf_rows, diags):
    cells, n_runs, params, flops = {}, None, None, None
    kind = row["kind"]
    if kind == "bench":
        for ds in table["cols"]:
            r = next((r for r in data["runs"] if r["dataset"] == ds and r["id"] == row["config"]), None)
            if r is None:
                cells[ds] = {"text": "–"}
            elif r["dice"] is not None:
                cells[ds] = {"v": r["dice"]}
            else:
                cells[ds] = {"text": {"training": "training…", "stopped": "stopped"}.get(r["status"], r["status"])}
            if r is not None and ds == table["cols"][0]:
                params, flops = r.get("params"), r.get("flops")
    elif kind == "xdev":
        train = table["train"]
        dirs = [os.path.join(root, train, name) for root, name in row["roots"]]
        done = [d for d in dirs if os.path.exists(os.path.join(d, "fold_0", "xdev", ".done"))]
        n_runs = len(done)
        for test in table["cols"]:
            vals = [v for v in (xdev_value(d, test) for d in done) if v is not None]
            cells[test] = {"v": statistics.mean(vals)} if vals else {"text": "–" if done else best_status(dirs)}
        sp = next((os.path.join(d, "model_summary.json") for d in dirs if os.path.exists(os.path.join(d, "model_summary.json"))), None)
        if sp:
            params = json.load(open(sp))["params_total"]
        if params is None:
            params = xtiny_params(table["train"])
    elif kind == "xdev_ref":
        params = xtiny_params(table["train"])
        run_dir = os.path.join(XT_NN, table["train"], row["run"])
        for test in table["cols"]:
            p = os.path.join(run_dir, "fold_0", "test", test, "metrics.csv")
            v = mean_dice_csv(p) if os.path.exists(p) else None
            cells[test] = {"v": v} if v is not None else {"text": "–"}
        n_runs = 1
    elif kind == "vit":
        for ds in table["cols"]:
            d = vit_dir(ds, row["cfg"], row["init"])
            p = os.path.join(d, "fold_0", "validation", "summary.json")
            if os.path.exists(p):
                cells[ds] = {"v": 100 * json.load(open(p))["foreground_mean"]["Dice"]}
            else:
                m = re.search(r"_e(\d+)$", row["init"])
                cells[ds] = {"text": run_status(d, int(m[1]) if m else 100)}
    elif kind == "xtf":
        for ds in table["cols"]:
            r = xtf_rows.get((XTF_NAME.get(ds), row["cfg"]))
            cells[ds] = {"v": 100 * float(r["dice"])} if r else {"text": "–"}
            if r and params is None:
                params = int(r["params_total"])
    elif kind == "kd":
        for ds in table["cols"]:
            d = os.path.join(OURS, ds, row["run"])
            p = os.path.join(d, "fold_0", "validation", "summary.json")
            cells[ds] = ({"v": 100 * json.load(open(p))["foreground_mean"]["Dice"]} if os.path.exists(p)
                         else {"text": run_status(d)})
        params = kd_params(table["cols"][0], row["run"])
    elif kind in ("teacher", "orig"):
        for ds in table["cols"]:
            d = (os.path.join(OURS, ds, "Teacher_nnUNet_2d") if kind == "teacher"
                 else os.path.join(TEACHERS, ds, row["run"]))
            p = os.path.join(d, "fold_0", "validation", "summary.json")
            cells[ds] = ({"v": 100 * json.load(open(p))["foreground_mean"]["Dice"]} if os.path.exists(p)
                         else {"text": "queued" if kind == "teacher" else "–"})
        if kind == "orig" and row["run"].endswith("__2d"):
            params = kd_params(table["cols"][0], "KD_2d_xtiny512")
    elif kind == "init":
        for ds in table["cols"]:
            d = diags.get((ds, row["cfg"], row["mode"]))
            c = d.get("cosine_to_teacher") if d else None
            cells[ds] = {"v": c, "fmt": "2"} if c is not None else {"text": "–"}
    return {"label": row["label"], "ref": row.get("ref", False), "params": params, "flops": flops,
            "n_runs": n_runs, "cells": cells}


def main():
    data = json.load(open(os.path.join(OUT, "data_full.json")))
    xtf_rows = {}
    with open(os.path.join(PROJECTS, "xtinyformer", "results", "comparison.csv")) as f:
        for r in csv.DictReader(f):
            xtf_rows[(r["dataset"], r["config"])] = r
    diags = init_diags()
    entries = []
    for exp in EXPERIMENTS:
        tables = []
        for t in exp["tables"]:
            rows = [fill_row(r, t, data, xtf_rows, diags) for r in t["rows"]]
            tables.append({"title": t["title"], "cols": [SHORT.get(c, c) for c in t["cols"]],
                           "keys": t["cols"], "in_domain": t.get("train"), "metric": t.get("metric", "dice"),
                           "runs_col": t.get("runs_col", False), "rows": rows})
        entries.append({**{k: exp[k] for k in ("id", "date", "title", "background", "hypotheses", "setup",
                                                 "result", "decision")}, "tables": tables})
    json.dump({"entries": entries}, open(os.path.join(OUT, "log.json"), "w"))
    print(f"{len(entries)} log entries")


if __name__ == "__main__":
    main()
