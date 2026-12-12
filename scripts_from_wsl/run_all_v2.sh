#!/bin/bash
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYTHONPATH=~/PETALface
mkdir -p ~/v2_logs ~/hq_logs
M=~/PETALface/runs/arcface_v2
PET=~/PETALface/runs/arcface_tinyface_aligned/model.pt
PRE=~/PETALface/weights/swin_arcface_webface4m
D=~/PETALface/data
export ALPHA_V2_PARAMS=$M/alpha_params.pt

run() { dir=$1; name=$2; shift 2
  [ -s $dir/$name.log ] && { echo "skip $name"; return; }
  echo "run $name"
  "$@" > $dir/$name.tmp 2>&1 && mv $dir/$name.tmp $dir/$name.log; }

hq_v2()  { ALPHA_V2_STATS=~/v2_logs/$1.json CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq_iqa_v2.py \
    --model_load_path $M/model.pt --data_root $D/$2 --model_type swin_256new_iqa --image_size 120 \
    --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5; }
hq_fix() { ALPHA_V2_FIXED=0.5 ALPHA_V2_STATS=~/v2_logs/$1.json CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq_iqa_v2.py \
    --model_load_path $M/model.pt --data_root $D/$2 --model_type swin_256new_iqa --image_size 120 \
    --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5; }
hq_base() { CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq_iqa.py --model_load_path $PET \
    --data_root $D/$1 --model_type swin_256new_iqa --image_size 120 --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5; }
hq_pre()  { CUDA_VISIBLE_DEVICES=0 python validation_hq/validate_hq.py --model_load_path $PRE/model.pt \
    --data_root $D/$1 --model_type swin_256new --image_size 120; }

# 1. new model on HQ
run ~/v2_logs v2_clean    hq_v2 v2_clean    HQ_val
run ~/v2_logs v2_noise25  hq_v2 v2_noise25  HQ_val_noise25
run ~/v2_logs v2_noise10  hq_v2 v2_noise10  HQ_val_noise10
run ~/v2_logs v2_blur1.5  hq_v2 v2_blur1.5  HQ_val_blur1.5
run ~/v2_logs v2_blur3    hq_v2 v2_blur3    HQ_val_blur3

# 2. new model on TinyFace
if [ ! -s ~/v2_logs/v2_tinyface.csv ]; then echo "run tinyface"
  ALPHA_V2_STATS=~/v2_logs/v2_tinyface.json CUDA_VISIBLE_DEVICES=0 python validation_lq/validate_tinyface_iqa_v2.py \
    --data_root $D --batch_size 16 --model_load_path $M/model.pt --model_type swin_256new_iqa --image_size 120 \
    --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 > ~/v2_logs/v2_tinyface.log 2>&1 \
  && cp $M/results/tinyface_pre_norm_vector_add.csv ~/v2_logs/v2_tinyface.csv
fi

# 3. new model on IJB-B / IJB-C
for T in IJBB IJBC; do
  if [ ! -s ~/v2_logs/v2_$T.txt ]; then echo "run v2 $T"
    ALPHA_V2_STATS=~/v2_logs/v2_$T.json CUDA_VISIBLE_DEVICES=0 python validation_ijb/eval_ijb_iqa_v2.py \
      --model_load_path $M/model.pt --data_root $D/ijb/ijb/$T --batch-size 128 --model_type swin_256new_iqa \
      --target $T --image_size 120 --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 \
      > ~/v2_logs/v2_$T.log 2>&1 && cp $M/results/$T.txt ~/v2_logs/v2_$T.txt
  fi
done

# 4. baseline / pretrained gaps on degraded HQ (same names as before, so finished ones are skipped)
run ~/hq_logs petal_blur1.5_th0.5 hq_base HQ_val_blur1.5
run ~/hq_logs petal_blur3_th0.5   hq_base HQ_val_blur3
run ~/hq_logs pre_noise25         hq_pre  HQ_val_noise25
run ~/hq_logs pre_blur1.5         hq_pre  HQ_val_blur1.5
run ~/hq_logs pre_blur3           hq_pre  HQ_val_blur3

# 5. pretrained on IJB-B / IJB-C
for T in IJBB IJBC; do
  if [ ! -s ~/v2_logs/pre_$T.txt ]; then echo "run pretrained $T"
    CUDA_VISIBLE_DEVICES=0 python validation_ijb/eval_ijb.py --model_load_path $PRE/model.pt \
      --data_root $D/ijb/ijb/$T --batch-size 128 --model_type swin_256new --target $T --image_size 120 \
      > ~/v2_logs/pre_$T.log 2>&1 && cp $PRE/results/$T.txt ~/v2_logs/pre_$T.txt
  fi
done

# 6. ablation: alpha fixed to 0.5 on the new model
run ~/v2_logs v2_fixed_clean   hq_fix v2_fixed_clean   HQ_val
run ~/v2_logs v2_fixed_noise25 hq_fix v2_fixed_noise25 HQ_val_noise25
echo ALL DONE
