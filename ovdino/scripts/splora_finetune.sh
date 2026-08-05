#!/bin/bash

# 初始化路径
INIT_WEIGHTS="../inits/ovdino/ovdino_swint_og-coco50.6_lvismv39.4_lvis32.2.pth"

# Artaxor
bash scripts/sp_lora_finetune.sh projects/ovdino/configs/24ep/train/ovdino_swin_tiny224_bert_base_ft_artaxor_24ep.py $INIT_WEIGHTS

# Dior
bash scripts/sp_lora_finetune.sh projects/ovdino/configs/24ep/train/ovdino_swin_tiny224_bert_base_ft_dior_24ep.py $INIT_WEIGHTS

# UODD
bash scripts/sp_lora_finetune.sh projects/ovdino/configs/24ep/train/ovdino_swin_tiny224_bert_base_ft_uodd_24ep.py $INIT_WEIGHTS

