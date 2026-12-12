#!/bin/bash
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
mkdir -p ~/hq_logs
PET=~/PETALface/runs/arcface_tinyface_aligned/model.pt

run() {
  name=$1; shift
  [ -s ~/hq_logs/$name.log ] && { echo "skip $name"; return; }
  echo "run $name"
  "$@" > ~/hq_logs/$name.tmp 2>&1 && mv ~/hq_logs/$name.tmp ~/hq_logs/$name.log
}

petal_scale() {
  CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq_iqa_float.py --model_load_path $PET \
    --data_root ~/PETALface/data/HQ_val --model_type swin_256new_iqa --image_size 120 \
    --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 --lora_scale $1
}

run petal_scale0    petal_scale 0
run petal_scale0.5  petal_scale 0.5
run petal_scale0.75 petal_scale 0.75
echo ALL DONE
