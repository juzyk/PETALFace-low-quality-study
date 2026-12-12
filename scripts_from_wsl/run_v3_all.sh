#!/bin/bash
# ONE script: prepare test copies -> train v3 (resumes automatically) -> all tests (skips finished ones).
# If the computer turns off: set the GPU limits again and run this script again. Nothing else is needed.
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYTHONPATH=~/PETALface
D=~/PETALface/data
M=~/PETALface/runs/arcface_v3
PET=~/PETALface/runs/arcface_tinyface_aligned
L=~/v3_logs
mkdir -p $L ~/tiny_logs

# ---- 0. copies of the evaluation scripts (authors' files are not changed) ----
#   *_v3.py : our alpha (fixed 0.5 via alpha_v2) + float lora_scale
#   *_f.py  : authors' alpha rule + float lora_scale (used for the baseline at scale 0.5)
for f in validation_hq/validate_hq_iqa validation_lq/validate_tinyface_iqa validation_ijb/eval_ijb_iqa; do
  for kind in v3 f; do
    g=${f}_${kind}.py
    if [ ! -f $g ]; then
      cp $f.py $g
      sed -i "s/'--lora_scale', type=int/'--lora_scale', type=float/" $g
      if [ $kind = v3 ]; then
        sed -i 's/^def generate_alpha(/def generate_alpha_orig(/' $g
        sed -i '0,/^import pyiqa/s//import pyiqa\nfrom alpha_v2 import generate_alpha/' $g
      fi
    fi
  done
done
for g in validation_hq/validate_hq_iqa_v3.py validation_lq/validate_tinyface_iqa_v3.py validation_ijb/eval_ijb_iqa_v3.py; do
  grep -q "alpha_v2" $g || echo "WARNING: alpha_v2 import not inserted in $g"
done
HAS_IJB_SCALE=0; grep -q "'--lora_scale'" validation_ijb/eval_ijb_iqa_f.py && HAS_IJB_SCALE=1
[ $HAS_IJB_SCALE = 0 ] && echo "NOTE: eval_ijb_iqa.py has no --lora_scale option: IJB runs at scale 0.5 will be skipped"

# ---- 1. training (v3 = distillation to pretrained + mild degradations, alpha fixed 0.5) ----
if [ ! -f $M/DONE ]; then
  RES=""; [ -f $M/checkpoint_gpu_0.pt ] && RES="--resume True"
  echo "TRAINING v3 $RES"
  V3_KD=5.0 V3_P=0.15 CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29190 train_iqa_v3.py \
    --network swin_256new_iqa --head partial_fc --output $M \
    --margin_list 1.0,0.5,0.0 --batch-size 8 --gradient_acc 8 \
    --optimizer adamw --weight_decay 0.1 --lr 0.0005 \
    --rec $D/tinyface_aligned_112 --num_classes 2568 --num_image 7753 \
    --num_epoch 40 --warmup_epoch 2 --fp16 --image_size 120 \
    --use_lora --lora_rank 8 --iqa cnniqa --threshold 0.5 \
    --seed 19 --num_workers 8 --save_all_states True \
    --load_pretrained ~/PETALface/weights/swin_arcface_webface4m $RES \
    || { echo "TRAINING FAILED - send the last lines of $M/training.log to Claude"; exit 1; }
  touch $M/DONE
fi

# ---- 2. tests ----
hq() {  # name, script, model dir, data folder, scale
  [ -s $L/$1.log ] && { echo "skip $1"; return; }
  echo "run $1"
  ALPHA_V2_FIXED=0.5 CUDA_VISIBLE_DEVICES=0 python $2 --model_load_path $3/model.pt --data_root $D/$4 \
    --model_type swin_256new_iqa --image_size 120 --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 \
    --lora_scale $5 > $L/$1.tmp 2>&1 && mv $L/$1.tmp $L/$1.log
}
tiny() {  # name, script, model dir, scale
  [ -s $L/$1.csv ] && { echo "skip $1"; return; }
  echo "run $1"
  ALPHA_V2_FIXED=0.5 CUDA_VISIBLE_DEVICES=0 python $2 --data_root $D --batch_size 16 --model_load_path $3/model.pt \
    --model_type swin_256new_iqa --image_size 120 --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 \
    --lora_scale $4 > $L/$1.log 2>&1 && cp $3/results/tinyface_pre_norm_vector_add.csv $L/$1.csv
}
ijb() {  # name, script, model dir, target, scale
  [ -s $L/$1.txt ] && { echo "skip $1"; return; }
  echo "run $1"
  ALPHA_V2_FIXED=0.5 CUDA_VISIBLE_DEVICES=0 python $2 --model_load_path $3/model.pt --data_root $D/ijb/ijb/$4 \
    --batch-size 128 --model_type swin_256new_iqa --target $4 --image_size 120 --lora_rank 8 --use_lora \
    --iqa cnniqa --threshold 0.5 --lora_scale $5 > $L/$1.log 2>&1 && cp $3/results/$4.txt $L/$1.txt
}

HQV=validation_hq/validate_hq_iqa_v3.py;       HQF=validation_hq/validate_hq_iqa_f.py
TFV=validation_lq/validate_tinyface_iqa_v3.py; TFF=validation_lq/validate_tinyface_iqa_f.py
IJV=validation_ijb/eval_ijb_iqa_v3.py;         IJF=validation_ijb/eval_ijb_iqa_f.py

# baseline helpers (authors' alpha rule, scale 0.5)
bhq() {  # name data scale
  [ -s $L/$1.log ] && { echo "skip $1"; return; }
  echo "run $1"
  CUDA_VISIBLE_DEVICES=0 python $HQF --model_load_path $PET/model.pt --data_root $D/$2 \
    --model_type swin_256new_iqa --image_size 120 --lora_rank 8 --use_lora --iqa cnniqa --threshold 0.5 \
    --lora_scale $3 > $L/$1.tmp 2>&1 && mv $L/$1.tmp $L/$1.log
}
bijb() {  # name target scale
  [ "$HAS_IJB_SCALE" = 1 ] || return
  [ -s $L/$1.txt ] && { echo "skip $1"; return; }
  echo "run $1"
  CUDA_VISIBLE_DEVICES=0 python $IJF --model_load_path $PET/model.pt --data_root $D/ijb/ijb/$2 \
    --batch-size 128 --model_type swin_256new_iqa --target $2 --image_size 120 --lora_rank 8 --use_lora \
    --iqa cnniqa --threshold 0.5 --lora_scale $3 > $L/$1.log 2>&1 && cp $PET/results/$2.txt $L/$1.txt
}

# priority 1: v3 at scale 1 (as trained) and scale 0.5 (idea A), core tests
for S in 1 0.5; do
  hq   v3_s${S}_clean   $HQV $M HQ_val         $S
  hq   v3_s${S}_noise25 $HQV $M HQ_val_noise25 $S
  hq   v3_s${S}_blur3   $HQV $M HQ_val_blur3   $S
  tiny v3_s${S}_tinyface $TFV $M $S
  ijb  v3_s${S}_IJBB    $IJV $M IJBB $S
  ijb  v3_s${S}_IJBC    $IJV $M IJBC $S
done
# priority 2: baseline at scale 0.5 (the "free improvement" check), missing tests only
bhq  base_s0.5_noise25 HQ_val_noise25 0.5
bhq  base_s0.5_blur3   HQ_val_blur3   0.5
bijb base_s0.5_IJBB    IJBB 0.5
bijb base_s0.5_IJBC    IJBC 0.5
# priority 3: remaining degraded sets
for S in 1 0.5; do
  hq v3_s${S}_noise10 $HQV $M HQ_val_noise10 $S
  hq v3_s${S}_blur1.5 $HQV $M HQ_val_blur1.5 $S
done
bhq base_s0.5_noise10 HQ_val_noise10 0.5
bhq base_s0.5_blur1.5 HQ_val_blur1.5 0.5
echo ALL DONE
