#!/bin/bash
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
mkdir -p ~/hq_logs
PET=~/PETALface/runs/arcface_tinyface_aligned/model.pt
PRE=~/PETALface/weights/swin_arcface_webface4m/model.pt

run() {
  name=$1; shift
  [ -s ~/hq_logs/$name.log ] && { echo "skip $name"; return; }
  echo "run $name"
  "$@" > ~/hq_logs/$name.tmp 2>&1 && mv ~/hq_logs/$name.tmp ~/hq_logs/$name.log
}

petal() {
  CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq_iqa.py --model_load_path $PET \
    --data_root $1 --model_type swin_256new_iqa --image_size 120 --lora_rank 8 \
    --use_lora --iqa cnniqa --threshold $2
}
pre() {
  CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq.py --model_load_path $PRE \
    --data_root $1 --model_type swin_256new --image_size 120
}

D=~/PETALface/data
run petal_clean_th0.5   petal $D/HQ_val 0.5
run petal_clean_th0.62  petal $D/HQ_val 0.62
run petal_clean_th0.724 petal $D/HQ_val 0.724
run pre_clean           pre   $D/HQ_val
for s in noise10 noise25 blur1.5 blur3; do
  run petal_${s}_th0.5 petal ${D}/HQ_val_$s 0.5
  run pre_${s}         pre   ${D}/HQ_val_$s
done
echo ALL DONE
