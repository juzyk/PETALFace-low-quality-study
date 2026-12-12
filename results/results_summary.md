# Results summary (all numbers in %)

HQ = mean over 6 high-quality verification sets (LFW, CFP-FP, CPLFW, AgeDB-30, CALFW, CFP-FF).
Noisy/blurred test sets were made by us (`scripts_from_wsl/make_noisy_hq.py`):
Gaussian noise sigma 10 / 25 (0-255 scale), Gaussian blur sigma 1.5 / 3.
(1.0) = full LoRA strength (paper setting), (0.5) = LoRA strength 0.5 at test time.
One training run per model (seed 19). Differences below about 0.5 points are within noise.

## HQ mean
| Condition | Pretrained | PETALface (1.0) | PETALface (0.5) | v2 (1.0) | v3 (1.0) | v3 (0.5) |
|---|---|---|---|---|---|---|
| clean   | 97.25 | 96.89 | 97.15 | 96.61 | 96.90 | 97.14 |
| noise10 | 97.07 | 96.61 | 96.87 | 96.18 | 96.57 | 96.86 |
| noise25 | 95.81 | 95.37 | 95.64 | 95.10 | 95.64 | 95.93 |
| blur1.5 | 96.91 | 96.02 | 96.68 | 96.07 | 96.55 | 96.78 |
| blur3   | 93.98 | 91.80 | 93.48 | 92.78 | 93.38 | 94.13 |

(PETALface (0.5) clean value, 97.15, comes from the earlier LoRA-scale test, see below.)

## IJB (TAR at FAR = 1e-4)
| Test | Pretrained | PETALface (1.0) | PETALface (0.5) | v2 | v3 (1.0) | v3 (0.5) |
|---|---|---|---|---|---|---|
| IJB-B | 94.87 | 93.64 | 94.72 | 93.08 | 93.99 | 94.77 |
| IJB-C | 96.66 | 95.57 | 96.41 | 95.04 | 95.81 | 96.44 |

## TinyFace (Rank-1)
Pretrained 38.9, PETALface (1.0) 40.3, PETALface (0.5) 40.8, v2 39.1, v3 (1.0) 39.2, v3 (0.5) 39.4.
Standard error is about 0.8, so these differences are within noise.

## Comparison with Table 1 of the paper (Swin-B, ArcFace, WebFace4M)
| Test | Paper | Ours |
|---|---|---|
| Pretrained IJB-B / IJB-C | 94.87 / 96.66 | 94.87 / 96.66 |
| PETALface IJB-B / IJB-C | 93.29 / 95.27 | 93.64 / 95.57 |
| PETALface HQ mean (6 sets) | 96.85 | 96.89 |

## Ablations on the baseline PETALface (clean HQ mean)
| Test | Result |
|---|---|
| IQA threshold 0.5 / 0.62 / 0.724 | 96.89 / 96.81 / 96.84 (no effect) |
| LoRA strength 0 / 0.5 / 0.75 / 1 | 97.23 / 97.15 / 97.11 / 96.89 |
| v2: learned alpha vs fixed alpha 0.5 (clean) | 96.61 / 96.61 (same) |
| v2: learned alpha vs fixed alpha 0.5 (noise 25) | 95.10 / 95.23 |

## Raw per-dataset numbers
- `v3_hq_per_dataset.csv` : HQ accuracy per dataset for v3 and baseline at LoRA strength 0.5
- `v3_ijb_tinyface.csv`   : IJB TAR@FAR and TinyFace ranks for the v3 test run
- raw logs: `logs/` (copied from WSL by `collect_from_wsl.sh`)
