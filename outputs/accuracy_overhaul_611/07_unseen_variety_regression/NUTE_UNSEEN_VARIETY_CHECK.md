# NUtE Unseen-Variety Generalization Check

## Purpose

This check asks whether the current V10/PL1 NUtE model still works when test varieties are absent from training.
It is stricter than the fixed group split because varieties, not only plot/rep/nitrogen groups, are separated.

## Setup

- Target: `NUtE`
- View/plant: `V10/PL1`
- Feature table: V10/PL1 enhanced 701-feature cache
- Repeats: 10
- Test varieties per repeat: 20%
- Validation varieties per repeat: 15%
- Main model: `extra_trees`, matching the corrected single-image demo model family

## Main Test Result

| Model | RMSE | MAE | R2 | Pearson | Spearman | Level Acc | Within-1 | QWK | Extreme Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| extra_trees | 6.371 +/- 0.342 | 4.949 +/- 0.279 | 0.170 +/- 0.040 | 0.419 | 0.427 | 0.429 | 0.942 | 0.321 | 0.354 |
| dummy_mean | 7.009 +/- 0.336 | 5.408 +/- 0.309 | -0.005 +/- 0.006 | NA | NA | 0.337 | 1.000 | 0.000 | 0.000 |

## Split Integrity

| Repeat | Split | Rows | Varieties | Groups | 0N | LN | HN |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | train | 768 | 130 | 768 | 256 | 255 | 257 |
| 1 | val | 238 | 30 | 238 | 79 | 80 | 79 |
| 1 | test | 239 | 40 | 239 | 79 | 80 | 80 |
| 2 | train | 829 | 130 | 829 | 276 | 276 | 277 |
| 2 | val | 178 | 30 | 178 | 59 | 60 | 59 |
| 2 | test | 238 | 40 | 238 | 79 | 79 | 80 |
| 3 | train | 771 | 130 | 771 | 257 | 256 | 258 |
| 3 | val | 237 | 30 | 237 | 78 | 80 | 79 |
| 3 | test | 237 | 40 | 237 | 79 | 79 | 79 |
| 4 | train | 828 | 130 | 828 | 275 | 276 | 277 |
| 4 | val | 179 | 30 | 179 | 59 | 60 | 60 |
| 4 | test | 238 | 40 | 238 | 80 | 79 | 79 |
| 5 | train | 771 | 130 | 771 | 256 | 257 | 258 |
| 5 | val | 238 | 30 | 238 | 80 | 79 | 79 |
| 5 | test | 236 | 40 | 236 | 78 | 79 | 79 |
| 6 | train | 771 | 130 | 771 | 257 | 257 | 257 |
| 6 | val | 178 | 30 | 178 | 60 | 58 | 60 |
| 6 | test | 296 | 40 | 296 | 97 | 100 | 99 |
| 7 | train | 770 | 130 | 770 | 255 | 257 | 258 |
| 7 | val | 179 | 30 | 179 | 59 | 60 | 60 |
| 7 | test | 296 | 40 | 296 | 100 | 98 | 98 |
| 8 | train | 830 | 130 | 830 | 276 | 277 | 277 |
| 8 | val | 176 | 30 | 176 | 58 | 58 | 60 |
| 8 | test | 239 | 40 | 239 | 80 | 80 | 79 |
| 9 | train | 831 | 130 | 831 | 278 | 277 | 276 |
| 9 | val | 178 | 30 | 178 | 58 | 60 | 60 |
| 9 | test | 236 | 40 | 236 | 78 | 78 | 80 |
| 10 | train | 833 | 130 | 833 | 278 | 278 | 277 |
| 10 | val | 178 | 30 | 178 | 60 | 59 | 59 |
| 10 | test | 234 | 40 | 234 | 76 | 78 | 80 |

Maximum variety/group overlap across train/val/test: **0**

## Treatment-Wise Test Error

| Model | Nitrogen | N | MAE | RMSE | Bias |
| --- | --- | ---: | ---: | ---: | ---: |
| dummy_mean | 0N | 826 | 5.067 | 6.601 | -0.633 |
| dummy_mean | HN | 833 | 5.983 | 7.502 | +0.083 |
| dummy_mean | LN | 830 | 5.170 | 6.841 | +0.464 |
| extra_trees | 0N | 826 | 4.926 | 6.321 | -0.634 |
| extra_trees | HN | 833 | 4.953 | 6.272 | +0.017 |
| extra_trees | LN | 830 | 4.965 | 6.468 | +0.630 |
| extra_trees_1000_mf040_leaf1 | 0N | 826 | 4.977 | 6.381 | -0.659 |
| extra_trees_1000_mf040_leaf1 | HN | 833 | 4.928 | 6.209 | -0.114 |
| extra_trees_1000_mf040_leaf1 | LN | 830 | 4.981 | 6.519 | +0.561 |

## Interpretation

The main model keeps positive unseen-variety R2, which supports some cross-variety transferable signal. Positive Pearson/Spearman correlation still indicates useful ranking or screening information. This result should be reported as a stricter generalization stress test, not as a replacement for the existing fixed group-split main result.

Teacher-facing wording:

> 固定 group split 说明同一数据域内确实有图像信号；unseen-variety 检查进一步评估模型面对训练中没见过的品种时是否还能泛化。这个结果决定我们能不能把结论从“当前数据域有效”推进到“对新材料也有初筛潜力”。
