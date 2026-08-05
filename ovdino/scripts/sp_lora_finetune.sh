#!/usr/bin/env bash
# set -x

# project config
root_dir="$(realpath $(dirname $0)/../../)"
code_dir=$root_dir/ovdino
time=$(date "+%Y%m%d-%H%M%S")

config_file=$1
init_ckpt=$(realpath $2)
config_name=$(basename $config_file .py)
output_dir="$root_dir/wkdrs/hsadino_$config_name"
version=1

while [ -d "$output_dir" ]; do
    version=$((version+1))
    output_dir="${root_dir}/wkdrs/hsadino_${config_name}_V${version}"
done

# env config
export DETECTRON2_DATASETS="$root_dir/datas/"
export MODEL_ROOT="$root_dir/inits/"
export HF_HOME="$root_dir/inits/huggingface"
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_VERBOSITY=error
export TOKENIZERS_PARALLELISM=false
export TORCH_DISTRIBUTED_DEBUG=DETAIL

echo "Distributed Fine-Tuning with $config_name"
evaluation_dir="$output_dir/eval_coco_$time"
mkdir -p $evaluation_dir
cd $code_dir
PYTHONPATH="$(dirname $0)":$PYTHONPATH \
    python ./tools/train_net_sp_lora.py \
    --config-file $config_file \
    --resume \
    train.init_checkpoint=$init_ckpt \
    train.output_dir=$output_dir \
    dataloader.evaluator.output_dir="$evaluation_dir" | tee $output_dir/train_$time.log
    