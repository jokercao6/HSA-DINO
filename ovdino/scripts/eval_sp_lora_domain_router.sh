#!/bin/bash

CHECKPOINT_ROOT="/data/weihao/HSA-DINO-main/inits/hsadino"
EVAL_SCRIPT="scripts/eval_sp_lora_router.sh"

ROUTER_MODES=("asar")
ROUTER_THRESHOLDS=(0.039)
# DATASETS=("artaxor" "dior" "uodd")
DATASETS=("artaxor")

for router in "${ROUTER_MODES[@]}"; do
    for threshold in "${ROUTER_THRESHOLDS[@]}"; do
        OUTPUT_ROOT="../wkdrs/aa_final_result/ablation_test/sp_w${router}/threshold_${threshold}"

        for dataset in "${DATASETS[@]}"; do
            ckpt_path="$CHECKPOINT_ROOT/${dataset}/model_final.pth"

            if [[ ! -f "$ckpt_path" ]]; then
                echo "Checkpoint not found: $ckpt_path"
                continue
            fi

            # 1. Evaluate on the corresponding downstream dataset
            DATASET_CONFIG="projects/ovdino/configs/24ep/eval/ovdino_swin_tiny224_bert_base_eval_${dataset}_router.py"
            DATASET_OUTPUT="$OUTPUT_ROOT/eval_sp_lora_on_${dataset}_w${router}_thr${threshold}"

            echo "=================================================="
            echo "Evaluating checkpoint on ${dataset}"
            echo "Router:     $router"
            echo "Threshold:  $threshold"
            echo "Checkpoint: $ckpt_path"
            echo "=================================================="

            bash "$EVAL_SCRIPT" \
                "$DATASET_CONFIG" \
                "$threshold" \
                "$router" \
                "$dataset" \
                "$ckpt_path" \
                "$DATASET_OUTPUT"

            # 2. Evaluate the same checkpoint on COCO
            COCO_CONFIG="projects/ovdino/configs/24ep/eval/ovdino_swin_tiny224_bert_base_eval_coco_router.py"
            COCO_OUTPUT="$OUTPUT_ROOT/eval_sp_lora_on_coco_${dataset}_w${router}_thr${threshold}"

            echo "=================================================="
            echo "Evaluating ${dataset} checkpoint on COCO"
            echo "Router:     $router"
            echo "Threshold:  $threshold"
            echo "Checkpoint: $ckpt_path"
            echo "=================================================="

            bash "$EVAL_SCRIPT" \
                "$COCO_CONFIG" \
                "$threshold" \
                "$router" \
                "$dataset" \
                "$ckpt_path" \
                "$COCO_OUTPUT"
        done
    done
done