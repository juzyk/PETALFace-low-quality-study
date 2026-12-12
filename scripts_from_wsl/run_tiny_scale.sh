#!/bin/bash
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
mkdir -p ~/tiny_logs
M=~/PETALface/runs/arcface_tinyface_aligned
for s in 0.5 0.75; do
  [ -s ~/tiny_logs/scale$s.csv ] && { echo "skip $s"; continue; }
  echo "run $s"
  CUDA_VISIBLE_DEVICES=0 python validation_lq/validate_tinyface_iqa_float.py \
    --data_root ~/PETALface/data --batch_size 16 --model_load_path $M/model.pt \
    --model_type swin_256new_iqa --image_size 120 --lora_rank 8 --use_lora \
    --iqa cnniqa --threshold 0.5 --lora_scale $s > ~/tiny_logs/scale$s.log 2>&1 \
  && cp $M/results/tinyface_pre_norm_vector_add.csv ~/tiny_logs/scale$s.csv
done
echo ALL DONE
