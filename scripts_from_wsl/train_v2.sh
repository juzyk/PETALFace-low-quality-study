#!/bin/bash
cd ~/PETALface
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29190 train_iqa_v2.py \
  --network swin_256new_iqa --head partial_fc \
  --output ~/PETALface/runs/arcface_v2 \
  --margin_list 1.0,0.5,0.0 --batch-size 8 --gradient_acc 8 \
  --optimizer adamw --weight_decay 0.1 --lr 0.0005 \
  --rec ~/PETALface/data/tinyface_aligned_112 \
  --num_classes 2568 --num_image 7753 \
  --num_epoch 40 --warmup_epoch 2 --fp16 --image_size 120 \
  --use_lora --lora_rank 8 --iqa cnniqa --threshold 0.5 \
  --seed 19 --num_workers 8 --save_all_states True \
  --load_pretrained ~/PETALface/weights/swin_arcface_webface4m "$@"
