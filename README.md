# PETALface on low-quality faces: experiments and modifications

Research project, SDU Computer Vision lab (Dec 2026).
Topic: face recognition under image degradation (low resolution, noise, blur).

This repository contains **our scripts and results**. It does not contain the authors' code, data or weights.
Base method: PETALface (Narayan et al., WACV 2025), official code:
https://github.com/Kartik-3004/PETALface

## What we did
1. Trained and tested PETALface (Swin-B, ArcFace, WebFace4M) with the authors' code on one RTX 4070 Ti (WSL2 Ubuntu).
   Our IJB-B/C and HQ results are close to Table 1 of the paper (see `results/results_summary.md`).
2. Built noisy and blurred copies of the six HQ test sets to measure robustness.
3. Tested ideas based on the limits of the paper: quality threshold, LoRA strength, alpha rule.
4. Trained and tested two modified models, **v2** and **v3**.

## Main findings (details in `results/results_summary.md`)
- Quality threshold (0.5 / 0.62 / 0.724): no effect on HQ accuracy.
- Learned, quality-based alpha (v2) gives the same score as a fixed alpha 0.5.
- LoRA adaptation lowers robustness to noise and blur compared with the pretrained model.
- Using the LoRA at half strength (0.5) at test time recovers most of the loss on clean HQ sets and on IJB
  (+1.1 on IJB-B and +0.8 on IJB-C compared with full strength).
- v3 (distillation to the pretrained model + mild degradations) adds a gain on strong blur
  (+0.65 at strength 0.5, +1.6 at strength 1.0 compared with PETALface).
- One training run per model (seed 19). Differences below about 0.5 points are within noise.

## Folder structure
| Path | Content |
|---|---|
| `modifications/` | our training and evaluation code (copy into the authors' repo root) |
| `scripts_from_wsl/` | helper scripts used on the test PC (noisy data, test runners) |
| `analysis/` | `make_figures.py` and the figures |
| `results/` | result tables, per-dataset CSV files, raw logs |
| `report/` | LaTeX research summary (draft) |

## Modifications
| File | What it does |
|---|---|
| `alpha_v2.py` | alpha rule `sigmoid(a*(q - tau))` (v2), degradations (noise, blur, JPEG), eval-side `generate_alpha` |
| `train_iqa_v2.py` | copy of the authors' `train_iqa.py` + learnable alpha + degradation augmentation (v2) |
| `train_iqa_v3.py` | fixed alpha 0.5, distillation loss to the pretrained model (LoRA off), mild degradations (v3) |
| `selftest_v2.py` | 10-second CPU check of `alpha_v2.py` |
| `make_v2_eval.sh` | makes `*_v2.py` copies of the three evaluation scripts that use our alpha rule |
| `run_v3_all.sh` | one resumable script: prepares test copies, trains v3, runs all tests |

Environment variables: `ALPHA_V2_FIXED` (fixed alpha), `ALPHA_V2_PARAMS`, `ALPHA_V2_STATS`,
`V2_AUG`, `V2_ALPHA_MODE`, `V3_KD` (distillation weight, default 5), `V3_P` (degradation probability, default 0.15).

## Training setup
Baseline PETALface, trained on the authors' aligned TinyFace data (2568 classes, 7753 images):
```
torchrun --nproc_per_node=1 train_iqa.py --network swin_256new_iqa --head partial_fc \
  --margin_list 1.0,0.5,0.0 --batch-size 8 --gradient_acc 8 --optimizer adamw --weight_decay 0.1 --lr 0.0005 \
  --rec data/tinyface_aligned_112 --num_classes 2568 --num_image 7753 --num_epoch 40 --warmup_epoch 2 \
  --fp16 --image_size 120 --use_lora --lora_rank 8 --iqa cnniqa --threshold 0.5 --seed 19 \
  --load_pretrained weights/swin_arcface_webface4m --save_all_states True
```
One GPU, batch 8 x gradient accumulation 8 (effective batch 64), seed 19, checkpoint after every epoch
(runs resume after a power loss). The full v3 command is in `modifications/run_v3_all.sh`.

## How to run
1. Set up the authors' repository and its environment (see their README): code, `weights/swin_arcface_webface4m`,
   `data/tinyface_aligned_112`, `data/HQ_val`, `data/ijb`.
2. Copy `modifications/*` into the repository root (`~/PETALface`).
3. Make the noisy/blurred test sets: `python scripts_from_wsl/make_noisy_hq.py`
   (creates `HQ_val_noise10`, `_noise25`, `_blur1.5`, `_blur3`).
4. Check the code: `python selftest_v2.py`.
5. Train v3 and run all tests: `bash run_v3_all.sh` (about 1.5 h training + about 7 h tests on one RTX 4070 Ti).
   If the PC turns off, run it again: training resumes from the last checkpoint and finished tests are skipped.

## Credits and licence
PETALface: Narayan, Nair, Xu, Chellappa, Patel. `train_iqa_v2.py` and `train_iqa_v3.py` are derived from the authors'
`train_iqa.py`, so the authors' licence applies to them.
