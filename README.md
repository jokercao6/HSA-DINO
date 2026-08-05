<div align="center">

# Parameter-Efficient Semantic Augmentation for Enhancing Open-Vocabulary Object Detection

**Weihao Cao, Runqi Wang, Xiaoyue Duan, Jinchao Zhang, Ang Yang, and Liping Jing**

Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026

[[`Paper`](https://openaccess.thecvf.com/content/CVPR2026/papers/Cao_Parameter-Efficient_Semantic_Augmentation_for_Enhancing_Open-Vocabulary_Object_Detection_CVPR_2026_paper.pdf)] [[`BibTeX`](#citation)]

</div>

## Introduction

This repository contains the implementation of **Parameter-Efficient Semantic Augmentation for Enhancing Open-Vocabulary Object Detection**. The model is implemented on the OV-DINO codebase and initialized from OV-DINO pretrained weights.

The code uses several abbreviated module names that differ slightly from the terminology in the paper. The following table provides their correspondence. All paths are relative to the repository root.

| Paper module | Code identifier | Implementation |
| --- | --- | --- |
| Multi-Scale Prompt Bank (MSPB) | `SP` (Scale Prompt) | `ovdino/projects/ovdino/modeling/ovdino_spbank.py` |
| Semantic-Aware Router (SAR) | `asar` (Adaptive Semantic-Aware Router) | `ovdino/asar.py` |

## Overview

<p align="center">
  <img src="./pic/hsa_dino_overview.png" alt="HSA-DINO overview" width="100%">
</p>

## 1. Installation

```bash
# 1. Enter the project directory.
cd HSA-DINO
export root_dir=$(realpath ./)
cd "$root_dir/ovdino"

# 2. Optional: set CUDA_HOME if your CUDA installation is not CUDA 11.6.
export CUDA_HOME="your_cuda11.6_path"
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
echo -e "CUDA version:\n$(nvcc -V)"

# 3. Create and activate the conda environment.
conda create -n ovdino python=3.9 -y
conda activate ovdino

# 4. Install PyTorch with CUDA 11.6.
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia -y

# 5. Optional: install GCC 9 for compatibility.
conda install gcc=9 gxx=9 -c conda-forge -y

# 6. Install Detectron2.
python -m pip install -e detectron2-717ab9

# 7. Install the project.
pip install -e ./
```

## 2. Data Preparation

### COCO Dataset

Download COCO from the official website and place it under `datas/coco`:

```bash
cd "$root_dir"
mkdir -p datas/coco

wget http://images.cocodataset.org/zips/train2017.zip -O datas/coco/train2017.zip
wget http://images.cocodataset.org/zips/val2017.zip -O datas/coco/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O datas/coco/annotations_trainval2017.zip

unzip datas/coco/train2017.zip -d datas/coco
unzip datas/coco/val2017.zip -d datas/coco
unzip datas/coco/annotations_trainval2017.zip -d datas/coco

rm datas/coco/train2017.zip
rm datas/coco/val2017.zip
rm datas/coco/annotations_trainval2017.zip
```

### Target Datasets

The additional target datasets can be downloaded from either of the following sources:

- [Google Drive](https://drive.google.com/drive/folders/16SDv_V7RDjTKDk8uodL2ubyubYTMdd5q?usp=drive_link)
- [Baidu Netdisk](https://pan.baidu.com/s/1MpTwmJQF6GtmnxauVUPNAw?pwd=ni5j) (access code: `ni5j`)

> **Note:** Please cite the corresponding dataset papers when using these datasets.

## 3. Model Weights

Our model is initialized from the OV-DINO checkpoint pretrained on Objects365, GoldG, and CC1M. Download the required checkpoints and place them under `inits/ovdino`, or update the checkpoint paths in the evaluation scripts.

- [OV-DINO initialization checkpoint](https://huggingface.co/hao9610/OV-DINO/resolve/main/ovdino_swint_og-coco50.6_lvismv39.4_lvis32.2.pth)
- [HSA-DINO evaluation checkpoint](https://pan.baidu.com/s/1jhQ9Ult8pAjtPd4FtglcxA?pwd=da8d) (access code: `da8d`)

## 4. Evaluation

Run the following scripts from the `ovdino` directory:

```bash
cd "$root_dir/ovdino"

bash scripts/eval_sp_lora_domain_router.sh
bash scripts/eval_sp_lora_coco_router.sh
```

## Acknowledgements

This implementation builds on the [OV-DINO](https://github.com/wanghao9610/OV-DINO) codebase and pretrained weights. We thank the OV-DINO authors for making their work publicly available.

## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{Cao_2026_CVPR,
    author    = {Cao, Weihao and Wang, Runqi and Duan, Xiaoyue and Zhang, Jinchao and Yang, Ang and Jing, Liping},
    title     = {Parameter-Efficient Semantic Augmentation for Enhancing Open-Vocabulary Object Detection},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {20367-20376}
}
```
