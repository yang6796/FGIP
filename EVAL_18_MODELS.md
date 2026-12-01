# Evaluation commands for the 18 selected checkpoints

Run each command independently from the repository root, with the evaluation data, class prototypes, background prototypes, and selected checkpoint files in the paths shown below. These commands evaluate existing checkpoints only; they do not train or overwrite the checkpoint directories. Each evaluation writes to a new timestamped directory under output/reviewer_eval/.

Use CUDA_VISIBLE_DEVICES=1 to select GPU 1 and keep --num-gpus 1. All reported values are bbox AP (IoU 0.50:0.95). Results are taken from the original logs and may vary with code or environment changes.

The base YAMLs point to the dataset-specific DE.CLASS_PROTOTYPES files. All commands also use configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml and weights/initial/background/background_prototypes.vitl14.pth. Both frequency modules are enabled in every command. 

## ArTaxOr

### 1-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/artaxor/vitl_shot1_artaxor_finetune.yaml \
  MODEL.WEIGHTS output/vitl/artaxor_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.5 DE.MULTIPLY_RPN_SCORE False SEED 4 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/artaxor_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot

CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/artaxor/vitl_shot5_artaxor_finetune.yaml \
  MODEL.WEIGHTS output/vitl/artaxor_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.7 DE.MULTIPLY_RPN_SCORE False SEED 6 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/artaxor_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/artaxor/vitl_shot10_artaxor_finetune.yaml \
  MODEL.WEIGHTS output/vitl/artaxor_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.7 DE.MULTIPLY_RPN_SCORE False SEED 6 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/artaxor_10shot_$(date +%Y%m%d_%H%M%S)"


## Clipart1k

### 1-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/clipart1k/vitl_shot1_clipart1k_finetune.yaml \
  MODEL.WEIGHTS output/vitl/clipart1k_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 SEED 4 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/clipart1k_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot — expected AP 42.1945


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/clipart1k/vitl_shot5_clipart1k_finetune.yaml \
  MODEL.WEIGHTS output/vitl/clipart1k_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.7 DE.MULTIPLY_RPN_SCORE False SEED 8 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/clipart1k_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/clipart1k/vitl_shot10_clipart1k_finetune.yaml \
  MODEL.WEIGHTS output/vitl/clipart1k_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.7 DE.MULTIPLY_RPN_SCORE False SEED 3 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/clipart1k_10shot_$(date +%Y%m%d_%H%M%S)"


## DIOR

### 1-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/dior/vitl_shot1_dior_finetune.yaml \
  MODEL.WEIGHTS output/vitl/dior_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 SEED 1 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/dior_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/dior/vitl_shot5_dior_finetune.yaml \
  MODEL.WEIGHTS output/vitl/dior_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.OFFLINE_RPN_NMS_THRESH 0.8 DE.OFFLINE_RPN_POST_NMS_TOPK_TEST 1400 \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 DE.ATTN_FUSE_RATIO 0.7 DE.MULTIPLY_RPN_SCORE False \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/dior_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/dior/vitl_shot10_dior_finetune.yaml \
  MODEL.WEIGHTS output/vitl/dior_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 SEED 0 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/dior_10shot_$(date +%Y%m%d_%H%M%S)"


## DeepFish 

### 1-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/fish/vitl_shot1_fish_finetune.yaml \
  MODEL.WEIGHTS output/vitl/fish_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 1 SEED 0 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/fish_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/fish/vitl_shot5_fish_finetune.yaml \
  MODEL.WEIGHTS output/vitl/fish_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.OFFLINE_RPN_NMS_THRESH 0.8 DE.OFFLINE_RPN_POST_NMS_TOPK_TEST 1500 \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 0.5 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 1 SEED 3 \
  MODEL.ROI_HEADS.NMS_THRESH_TEST 0.5 \
  INPUT.MIN_SIZE_TEST 768 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/fish_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/fish/vitl_shot10_fish_finetune.yaml \
  MODEL.WEIGHTS output/vitl/fish_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 1 SEED 3 \
  MODEL.ROI_HEADS.NMS_THRESH_TEST 0.25 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/fish_10shot_$(date +%Y%m%d_%H%M%S)"


## NEU-DET

### 1-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/neu-det/vitl_shot1_neu-det_finetune.yaml \
  MODEL.WEIGHTS output/vitl/neu-det_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.5 DE.ROI_RESIDUAL_SCALE 0.5 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 \
  INPUT.MIN_SIZE_TEST 736 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/neu_det_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/neu-det/vitl_shot5_neu-det_finetune.yaml \
  MODEL.WEIGHTS output/vitl/neu-det_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/neu_det_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/neu-det/vitl_shot10_neu-det_finetune.yaml \
  MODEL.WEIGHTS output/vitl/neu-det_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 5 SEED 3 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/neu_det_10shot_$(date +%Y%m%d_%H%M%S)"


## UODD

### 1-shot


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/uodd/vitl_shot1_uodd_finetune.yaml \
  MODEL.WEIGHTS output/vitl/uodd_1shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 1.0 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 3 SEED 4 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/uodd_1shot_$(date +%Y%m%d_%H%M%S)"


### 5-shot 

CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/uodd/vitl_shot5_uodd_finetune.yaml \
  MODEL.WEIGHTS output/vitl/uodd_5shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.8 DE.ROI_RESIDUAL_SCALE 0.25 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 3 SEED 3 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/uodd_5shot_$(date +%Y%m%d_%H%M%S)"


### 10-shot 


CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
  --eval-only --num-gpus 1 \
  --config-file configs/uodd/vitl_shot10_uodd_finetune.yaml \
  MODEL.WEIGHTS output/vitl/uodd_10shot/model_final.pth \
  DE.OFFLINE_RPN_CONFIG configs/RPN/mask_rcnn_R_50_C4_1x_ovd_FSD.yaml \
  DE.BG_PROTOTYPES weights/initial/background/background_prototypes.vitl14.pth \
  DE.ROI_FREQ_ENABLED True DE.ROI_FREQ_VARIANT full \
  DE.ROI_FREQ_KEEP_RATIO 0.5 DE.ROI_RESIDUAL_SCALE 0.17 \
  DE.PROTO_FREQ_ENABLED True DE.PROTO_FREQ_VARIANT full \
  DE.TOPK 3 SEED 0 \
  INPUT.MIN_SIZE_TEST 800 INPUT.MAX_SIZE_TEST 1333 \
  OUTPUT_DIR "output/reviewer_eval/uodd_10shot_$(date +%Y%m%d_%H%M%S)"
