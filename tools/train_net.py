#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates.
"""
A main training script.

This scripts reads a given config file and runs the training or evaluation.
It is an entry point that is made to train standard models in detectron2.

In order to let one script support training of many models,
this script contains logic that are specific to these built-in models and therefore
may not be suitable for your own project.
For example, your research project perhaps only needs a single "evaluator".

Therefore, we recommend you to use detectron2 as an library and take
this file as an example of how to use the library.
You may want to write your own script with your datasets and other customizations.
"""
import sys
import os
import re
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Suppress known third-party/performance-only warnings that otherwise repeat in
# every data-loader worker. Checkpoint compatibility warnings remain visible.
warnings.filterwarnings(
    "ignore",
    message="Creating a tensor from a list of numpy.ndarrays is extremely slow.*",
)
warnings.filterwarnings(
    "ignore",
    message="torch.meshgrid: in an upcoming release.*",
)
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
)

import logging
from collections import OrderedDict
import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, hooks, launch
from detectron2.evaluation import (
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator,
    COCOEvaluator,
    COCOPanopticEvaluator,
    DatasetEvaluators,
    LVISEvaluator,
    PascalVOCDetectionEvaluator,
    SemSegEvaluator,
    verify_results,
)
from detectron2.modeling import GeneralizedRCNNWithTTA

#os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import torch.multiprocessing
import torch.nn.functional as F
torch.multiprocessing.set_sharing_strategy('file_system')


import lib.data.fewshot
import lib.data.ovdshot
from lib.categories import SEEN_CLS_DICT, ALL_CLS_DICT

from collections import defaultdict

import numpy as np

from detectron2.evaluation.evaluator import DatasetEvaluator
from detectron2.data.datasets.coco_zeroshot_categories import COCO_SEEN_CLS, \
    COCO_UNSEEN_CLS, COCO_OVD_ALL_CLS
    
from sklearn.metrics import precision_recall_curve
from sklearn import metrics as sk_metrics


class _QuietStartupFilter(logging.Filter):
    """Drop verbose Detectron2 startup records while preserving run logs."""

    _PREFIXES = (
        "Environment info:",
        "Command line arguments:",
        "Contents of args.config_file=",
        "Full config saved to",
    )

    def filter(self, record):
        message = record.getMessage()
        return not any(message.startswith(prefix) for prefix in self._PREFIXES)


class _ExpectedPretrainedWeightFilter(logging.Filter):
    """Hide expected initialization warnings from the generic few-shot weights."""

    _MISSING_PREFIX = "Some model parameters or buffers are not found in the checkpoint:"
    _UNUSED_PREFIX = "The checkpoint state_dict contains keys that are not used by the model:"
    _EXPECTED_MISSING_PREFIXES = (
        "adapter.proto_center_attn.",
        "bg_tokens.",
        "class_weights.",
        "domain_prompter.",
        "proto_freq_enhance.",
        "prototype_classifier.",
        "roi_freq_enhance.",
        "test_class_weight",
    )
    _SHAPE_WARNING = re.compile(
        r"^Skip loading parameter 'test_class_weight' to the model due to "
        r"incompatible shapes: \(\d+, (\d+)\) in the checkpoint but "
        r"\(\d+, (\d+)\) in the model!"
    )

    @staticmethod
    def _listed_keys(message, prefix):
        return [line.strip() for line in message[len(prefix):].splitlines() if line.strip()]

    def filter(self, record):
        message = record.getMessage()
        shape_warning = self._SHAPE_WARNING.match(message)
        if shape_warning and shape_warning.group(1) == shape_warning.group(2):
            return False  # The class count changed; the embedding size did not.
        if message.startswith(self._MISSING_PREFIX):
            keys = self._listed_keys(message, self._MISSING_PREFIX)
            return not (keys and all(
                key.startswith(self._EXPECTED_MISSING_PREFIXES) for key in keys
            ))
        if message.startswith(self._UNUSED_PREFIX):
            keys = self._listed_keys(message, self._UNUSED_PREFIX)
            return not (keys and set(keys) == {"train_class_weight"})
        return True


def _enable_quiet_startup_logging(initial_weights, resume):
    quiet = os.environ.get("DETECTRON2_QUIET_STARTUP", "1").lower()
    if quiet not in {"1", "true", "yes"}:
        return
    # default_setup also reads this variable before printing environment details.
    os.environ["DETECTRON2_QUIET_STARTUP"] = "1"
    logging.getLogger("detectron2").addFilter(_QuietStartupFilter())

    pretrained_names = {
        "vits_0089999.pth", "vitb_0089999.pth", "vitl_0089999.pth"
    }
    if not resume and os.path.basename(initial_weights) in pretrained_names:
        logging.getLogger("fvcore.common.checkpoint").addFilter(
            _ExpectedPretrainedWeightFilter()
        )



class Trainer(DefaultTrainer):
    """
    We use the "DefaultTrainer" which contains pre-defined default logic for
    standard training workflow. They may not work for you, especially if you
    are working on a new research project. In that case you can write your
    own training loop. You can use "tools/plain_train_net.py" as an example.
    """

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each builtin dataset.
        For your own dataset, you can simply create an evaluator manually in your
        script and do not have to worry about the hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []

        if 'OpenSet' in cfg.MODEL.META_ARCHITECTURE:
            if 'lvis' in dataset_name:
                evaluator_list.append(LVISEvaluator(dataset_name, output_dir=output_folder))
            else:
                dtrain_name = cfg.DATASETS.TRAIN[0]
                # for coco14 FSOD benchmark
                if 'coco' in dataset_name:
                    seen_cnames = SEEN_CLS_DICT['fs_coco14_base_train']
                else:
                    seen_cnames = SEEN_CLS_DICT[dtrain_name]
                all_cnames = ALL_CLS_DICT[dtrain_name]
                unseen_cnames = [c for c in all_cnames if c not in seen_cnames]
                evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder, few_shot_mode=True,
                                                seen_cnames=seen_cnames, unseen_cnames=unseen_cnames,
                                                all_cnames=all_cnames))
            return DatasetEvaluators(evaluator_list)
    

        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
            evaluator_list.append(
                SemSegEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                )
            )
        if evaluator_type in ["coco", "coco_panoptic_seg"]:
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type == "coco_panoptic_seg":
            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if evaluator_type == "cityscapes_instance":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesInstanceEvaluator(dataset_name)
        if evaluator_type == "cityscapes_sem_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesSemSegEvaluator(dataset_name)
        elif evaluator_type == "pascal_voc":
            return PascalVOCDetectionEvaluator(dataset_name)
        elif evaluator_type == "lvis":
            return LVISEvaluator(dataset_name, output_dir=output_folder)
        
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA
        # Only support some R-CNN models.
        logger.info("Running inference with test-time augmentation ...")
        model = GeneralizedRCNNWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()

    # Register the frequency-ablation options at the executable
    # boundary as well.  Some environments may import a cached/base
    # detectron2 default config before this project's extended defaults are
    # loaded; explicit registration here keeps CLI overrides reliable.
    frequency_defaults = {
        "ROI_FREQ_ENABLED": True,
        "ROI_FREQ_KEEP_RATIO": 0.8,
        "ROI_FREQ_REDUCTION": 4,
        "ROI_FREQ_VARIANT": "full",
        "ROI_RANDOM_FREQUENCY_SEED": 0,
        "ROI_RESIDUAL_SCALE": 1.0,
        "PROTO_FREQ_ENABLED": True,
        "PROTO_FREQ_REDUCTION": 4,
        "PROTO_FREQ_VARIANT": "full",
        "PROTO_STABILITY_LOG": False,
        "PROTO_CHANNEL_PERMUTE": False,
        "PROTO_CHANNEL_PERM_SEED": 0,
    }
    for key, value in frequency_defaults.items():
        if key not in cfg.DE:
            cfg.DE[key] = value

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.DE.CONTROLLER = args.controller

    cfg.freeze()
    _enable_quiet_startup_logging(cfg.MODEL.WEIGHTS, args.resume)
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    """
    If you'd like to do anything fancier than the standard training logic,
    consider writing your own training loop (see plain_train_net.py) or
    subclassing the trainer.
    """
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    if cfg.TEST.AUG.ENABLED:
        trainer.register_hooks(
            [hooks.EvalHook(0, lambda: trainer.test_with_TTA(cfg, trainer.model))]
        )
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
