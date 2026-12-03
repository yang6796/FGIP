# FGIP: Frequency-Guided Instance and Prototype Refinement

This repository provides the inference code and selected checkpoints for our cross-domain few-shot object detection experiments. Our method introduces ROI frequency-guided recalibration and frequency-aware prototype refinement into [CD-ViTO](https://github.com/lovelyqian/CDFSOD-benchmark). The current release focuses on reproducing the reported evaluation results. Training instructions will be provided in a future update.

## Datasets

We use COCO as the source domain and ArTaxOr, Clipart1k, DIOR, DeepFish, NEU-DET, and UODD as target domains. Following CD-ViTO, our experiments adopt a pre-training, fine-tuning, and testing pipeline, with the COCO-pretrained weights obtained from [DE-ViT](https://github.com/mlzxy/devit). Therefore, only the target-domain datasets are required to conduct our experiments.
The target datasets are available through the following links. 
 [Google Drive](https://drive.google.com/drive/folders/16SDv_V7RDjTKDk8uodL2ubyubYTMdd5q?usp=drive_link)
 [Baidu Netdisk](https://pan.baidu.com/s/1MpTwmJQF6GtmnxauVUPNAw?pwd=ni5j) (access code: ni5j)
Organize the datasets in COCO format under the datasets/ directory. The dataset directory names are ArTaxOr, clipart1k, DIOR, FISH, NEUDET, and UODD, with the following structure:

datasets/<dataset>/
├── train/
├── test/
└── annotations/
    ├── train.json
    ├── test.json
    ├── 1_shot.json
    ├── 5_shot.json
    └── 10_shot.json

Please retain the annotation files for all six datasets, including when running evaluation only. 
For further details on dataset preparation and custom datasets, please refer to DATASETS.md provided by [CD-ViTO](https://github.com/lovelyqian/CDFSOD-benchmark/blob/main/DATASETS.md).

## Setup

Our experiments used Linux, Python 3.9, PyTorch 2.1.0+cu121, and torchvision 0.16.0+cu121. Clone this repository and run the following commands from its root. A compatible CUDA toolkit with `nvcc` is needed to build the Detectron2 CUDA extension.

conda create -n cdfsod python=3.9 -y
conda activate cdfsod
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-inference.txt
python -m pip install -e .


If your CUDA version differs, install a matching PyTorch/torchvision build before the remaining dependencies. Use [requirements-inference.txt].

## Checkpoints and evaluation

Checkpoint download:
[vitl] https://pan.quark.cn/s/90fa4cf196de or https://pan.baidu.com/s/1-UN0lZBY5O24OMxuI5HRTw?pwd=rcnt 
[weights] https://pan.quark.cn/s/66db5ce94233 or https://pan.baidu.com/s/1E11J2umGhMPYKRaaJuRRwQ?pwd=ygsk
The download must include the 18 final checkpoints, the ViT-L background prototype, and the matching class prototypes. Extract the folders into the repository root without changing their names:

FGIP/
── output/vitl/<dataset>_<shot>shot/model_final.pth
── weights/initial/background/background_prototypes.vitl14.pth

output/vitl/ contains the trained models; weights/ contains the background prototype needed during model construction. The base YAML for each run points to its class-prototype file in prototypes_init/.

From the repository root, run the corresponding copyable command in [EVAL_18_MODELS.md]. It gives the config, checkpoint path, frequency-module switches, and test settings for all six datasets at 1, 5, and 10 shots. Use --num-gpus 1 with CUDA_VISIBLE_DEVICES set to the desired GPU. The reported metric is COCO-style bbox AP (IoU 0.50:0.95). 

## Acknowledgements

Our work is built upon [CD-ViTO] and [DE-ViT](https://github.com/mlzxy/devit). We also use code from ViTDet and Detic for evaluation under this benchmark. We thank their authors for their work.
