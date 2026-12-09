"""nnU-Net trainer for XTinyU-Net students that start from a pruned teacher, learn from a teacher, or both.

The student is the plain nnU-Net network of a 2d_xtiny<N> configuration; the teacher is the full 2d
nnU-Net of the same plans trained for 100 epochs, loaded from its checkpoint. Apart from the two options below, the
recipe is nnU-Net's default trainer with the epoch count of the run.

  init "scratch"  nnU-Net's random initialisation
       "prune"    every layer of the teacher cut to the student's widths, keeping the channels whose
                  normalisation scale |gamma| is largest (filter L1 norm for transposed convolutions,
                  which have no normalisation). A channel group shared by an encoder stage's output and
                  the decoder stage it feeds through the skip connection is chosen once.
  kd    > 0       adds kd * T^2 * KL(teacher || student) per pixel to the loss at every deep-supervision
                  output, weighted as nnU-Net weights the segmentation loss there. With regions (sigmoid
                  outputs) the term is the binary cross-entropy to the teacher's probabilities.

  teacher "nnunet"         the full 2d nnU-Net of the same plans (trained in the xtinyunet project)
          "convnext_<size>" the DINOv3 ConvNeXt teacher of convnext_teacher.py, trained in this project;
                            its single full-resolution output is average-pooled to each student scale.
                            Distillation only: its layers do not map onto the student's.

  lr                       the initial learning rate, when not nnU-Net's 1e-2 (short fine-tunes of a pruned start);
                           0 epochs scores the pruned network as it is.

Run directory: nnUNet_results/<dataset>/KD_<configuration>_<init>_kd<kd>[_t<teacher>][_s<seed>][_e<epochs>][_lr<lr>]/
(the teacher is named only when it is not "nnunet")
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from batchgenerators.utilities.file_and_folder_operations import join, save_json
from nnunetv2.paths import nnUNet_results
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context
from torch import autocast

PROJECTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TEACHERS = join(PROJECTS, "nntinyunet_orig", "data", "nnUNet_results", "nnunet")


def run_name(configuration, init, kd, seed, epochs, teacher="nnunet", lr=None):
    return (f"KD_{configuration}_{init}_kd{kd:g}" + (f"_t{teacher}" if teacher != "nnunet" else "")
            + (f"_s{seed}" if seed else "") + (f"_e{epochs}" if epochs != 100 else "")
            + (f"_lr{lr:g}" if lr is not None else ""))


def convnext_checkpoint(dataset_name, size):
    p = join(nnUNet_results, dataset_name, f"Teacher_ConvNeXt{size[0].upper()}_2d", "fold_0", "checkpoint_final.pth")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return p


def teacher_checkpoint(dataset_name):
    """The full 2d nnU-Net trained for 100 epochs, the same schedule as the students. The 1000-epoch
    run directories of the xtinyunet project are not used: on most datasets their checkpoint_final.pth
    is an unfinished epoch-1 save or unreadable."""
    p = join(TEACHERS, dataset_name, "nnUNetTrainer_100epochs__nnUNetPlans__2d", "fold_0", "checkpoint_final.pth")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    if torch.load(p, map_location="cpu", weights_only=False)["current_epoch"] < 100:
        raise RuntimeError(f"{p} is not a finished 100-epoch run")
    return p


def _top(score, k):
    return torch.sort(torch.argsort(score, descending=True)[:k]).values


def prune_state(teacher_sd, student_sd):
    """Teacher weights cut to the student's shapes; both are PlainConvUNet state dicts of the same plans."""
    n = 1 + max(int(k.split(".")[2]) for k in teacher_sd if k.startswith("encoder.stages."))

    def width(key):
        return student_sd[key].shape[0]

    def gamma(prefix):
        return teacher_sd[prefix + ".norm.weight"].abs().float()

    idx = {}
    for s in range(n):
        p = f"encoder.stages.{s}.0.convs"
        idx[("A", s)] = _top(gamma(p + ".0"), width(p + ".0.conv.weight"))
        idx[("S", s)] = _top(gamma(p + ".1"), width(p + ".1.conv.weight"))
    for d in range(n - 1):
        w = teacher_sd[f"decoder.transpconvs.{d}.weight"]
        idx[("U", d)] = _top(w.abs().float().sum(dim=(0, 2, 3)), student_sd[f"decoder.transpconvs.{d}.weight"].shape[1])
        p = f"decoder.stages.{d}.convs"
        idx[("B", d)] = _top(gamma(p + ".0"), width(p + ".0.conv.weight"))
        idx[("D", d)] = _top(gamma(p + ".1"), width(p + ".1.conv.weight"))

    def conv_io(key):
        """(output index, input index) of the layer a parameter belongs to; None keeps every channel."""
        parts = key.split(".")
        if parts[0] == "decoder" and parts[1] == "encoder":
            parts = parts[1:]
        if parts[0] == "encoder":
            s, c = int(parts[2]), int(parts[5])
            out = idx[("A", s)] if c == 0 else idx[("S", s)]
            inp = (idx[("S", s - 1)] if s else None) if c == 0 else idx[("A", s)]
            return out, inp
        if parts[1] == "transpconvs":
            d = int(parts[2])
            return idx[("U", d)], (idx[("S", n - 1)] if d == 0 else idx[("D", d - 1)])
        if parts[1] == "stages":
            d, c = int(parts[2]), int(parts[4])
            if c == 0:
                s = n - 2 - d
                n_up = teacher_sd[f"decoder.transpconvs.{d}.weight"].shape[1]
                return idx[("B", d)], torch.cat([idx[("U", d)], n_up + idx[("S", s)]])
            return idx[("D", d)], idx[("B", d)]
        if parts[1] == "seg_layers":
            return None, idx[("D", int(parts[2]))]
        raise KeyError(key)

    out_sd = {}
    for key, t in teacher_sd.items():
        o, i = conv_io(key)
        transposed = ".transpconvs." in key and key.endswith(".weight")
        if transposed:
            o, i = i, o
        v = t
        if o is not None:
            v = v.index_select(0, o)
        if i is not None and v.dim() > 1:
            v = v.index_select(1, i)
        if v.shape != student_sd[key].shape:
            raise RuntimeError(f"{key}: pruned {tuple(v.shape)} != student {tuple(student_sd[key].shape)}")
        out_sd[key] = v.clone()
    return out_sd


def make_trainer(init, kd, seed, epochs, temperature=1.0, teacher="nnunet", lr=None):
    if init == "prune" and teacher != "nnunet":
        raise ValueError("pruning needs the nnU-Net teacher, whose layers map onto the student's")

    class KDTrainer(nnUNetTrainer):
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = max(epochs, 1)
            if lr is not None:
                self.initial_lr = lr
            self.run_label = run_name(configuration, init, kd, seed, epochs, teacher, lr)
            self.output_folder_base = join(nnUNet_results, self.plans_manager.dataset_name, self.run_label)
            self.output_folder = join(self.output_folder_base, f"fold_{fold}")
            os.makedirs(self.output_folder, exist_ok=True)
            self.log_file = join(self.output_folder, os.path.basename(self.log_file))
            self.teacher = None

        def initialize(self):
            super().initialize()
            from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
            path = None
            if init == "prune" or (kd > 0 and teacher == "nnunet"):
                path = teacher_checkpoint(self.plans_manager.dataset_name)
                sd = torch.load(path, map_location="cpu", weights_only=False)["network_weights"]
            student = self.network.module if self.is_ddp else self.network
            student = getattr(student, "_orig_mod", student)
            if init == "prune":
                student.load_state_dict(prune_state(sd, student.state_dict()))
                self.print_to_log_file(f"student initialised by pruning {path}")
            if kd > 0:
                if teacher == "nnunet":
                    cm = self.plans_manager.get_configuration("2d")
                    t_net = get_network_from_plans(
                        cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import,
                        self.num_input_channels, self.label_manager.num_segmentation_heads,
                        allow_init=False, deep_supervision=True)
                    t_net.load_state_dict(sd)
                else:
                    from convnext_teacher import ConvNeXtSeg
                    size = teacher.split("_", 1)[1]
                    path = convnext_checkpoint(self.plans_manager.dataset_name, size)
                    t_net = ConvNeXtSeg(size, self.num_input_channels, self.label_manager.num_segmentation_heads,
                                        pretrained=False)
                    t_net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["network_weights"])
                self.teacher = t_net.to(self.device).eval()
                for p in self.teacher.parameters():
                    p.requires_grad_(False)
                self.print_to_log_file(f"teacher for distillation: {path}")
            n_params = sum(p.numel() for p in student.parameters())
            os.makedirs(self.output_folder_base, exist_ok=True)
            save_json({"params_total": n_params, "init": init, "kd": kd, "teacher": path},
                      join(self.output_folder_base, "model_stats.json"), sort_keys=False)

        def _kd_loss(self, student_out, teacher_out):
            outs_s = student_out if isinstance(student_out, (list, tuple)) else [student_out]
            if isinstance(teacher_out, (list, tuple)):
                outs_t = teacher_out
            else:
                outs_t = [teacher_out if o.shape[-2:] == teacher_out.shape[-2:]
                          else F.adaptive_avg_pool2d(teacher_out.float(), o.shape[-2:]) for o in outs_s]
            w = np.array([1 / (2 ** i) for i in range(len(outs_s))])
            if len(w) > 1:
                w[-1] = 0
            w = w / w.sum()
            total = 0.0
            for wi, s, t in zip(w, outs_s, outs_t):
                if wi == 0:
                    continue
                s, t = s.float() / temperature, t.float() / temperature
                if self.label_manager.has_regions:
                    term = F.binary_cross_entropy_with_logits(s, torch.sigmoid(t))
                else:
                    term = F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True,
                                    reduction="none").sum(1).mean()
                total = total + wi * term
            return total * temperature ** 2

        def train_step(self, batch):
            if self.teacher is None:
                return super().train_step(batch)
            data = batch["data"].to(self.device, non_blocking=True)
            target = batch["target"]
            target = ([i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list)
                      else target.to(self.device, non_blocking=True))
            self.optimizer.zero_grad(set_to_none=True)
            ctx = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
            with ctx:
                with torch.no_grad():
                    t_out = self.teacher(data)
                output = self.network(data)
                l = self.loss(output, target) + kd * self._kd_loss(output, t_out)
            if self.grad_scaler is not None:
                self.grad_scaler.scale(l).backward()
                self.grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
            else:
                l.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.optimizer.step()
            return {"loss": l.detach().cpu().numpy()}

    KDTrainer.__name__ = f"KDTrainer_{init}_kd{kd:g}_{teacher}"
    return KDTrainer
