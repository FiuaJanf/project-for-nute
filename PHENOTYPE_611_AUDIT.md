# Phenotype 6.11 Audit

## What Changed

New corrected phenotype file:

```text
表型数据（6.11）(1).xlsx
```

Previous phenotype file:

```text
表型数据最终版.xlsx
```

The 6.11 file contains:

```text
plot_id, variety, rep, nitrogen, Yield, TotalN, NUtE
```

It does **not** contain `Leaf nitrogen concentration`, `Stem nitrogen concentration`, or `Grain nitrogen concentration`, so the leaf-nitrogen-concentration application demo still depends on the old workbook.

## Diagnosis

The old workbook and 6.11 workbook have the same `plot_id + rep + nitrogen` keys:

```text
old rows = 1260
new rows = 1260
duplicate keys = 0 in both files
key overlap = 1260 / 1260
```

The corrected differences are concentrated in `TotalN` and `NUtE`:

| Column | Comparable rows | Changed rows | Main pattern |
|---|---:|---:|---|
| TotalN | 1259 | 630 | mostly `rep = 2` |
| NUtE | 1259 | 630 | follows corrected TotalN |

The old `NUtE` and new `NUtE` both satisfy:

```text
NUtE = Yield / TotalN
```

So the NUtE difference comes from corrected `TotalN`.

## Root Cause Found From Old Workbook

In the old workbook:

```text
Leaf nitrogen content = Leaf nitrogen concentration * Leaf biomass / 100
Stem nitrogen content = Stem nitrogen concentration * Stem biomass / 100
```

These are effectively correct.

The issue is mainly:

```text
Grain nitrogen content
```

For `rep = 2`, old `Grain nitrogen content` often does not equal:

```text
Grain nitrogen concentration * Grain biomass / 100
```

The 6.11 `TotalN` equals the corrected component sum from concentration and biomass. Therefore previous `TotalN` and `NUtE` experiments used partially wrong labels.

## Corrected Current Results

Use these 6.11-corrected numbers from now on:

| Target | Setting | MAE | RMSE | R2 | Note |
|---|---|---:|---:|---:|---|
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | 0.168 | 0.221 | 0.207 | still based on old workbook; 6.11 lacks this column |
| TotalN | V10/PL1 single-image, 6.11 corrected, global validation-selected `hybrid_vote` | 0.634 | 0.798 | 0.244 | corrected TotalN |
| NUtE | V10/PL1 single-image, 6.11 corrected, global validation-selected `extra_trees` | 4.890 | 6.565 | 0.188 | corrected main single-image result |
| NUtE | V10/PL1 unseen-variety, 6.11 corrected, 10 repeats | 4.949 | 6.371 | 0.170 | Pearson 0.419, QWK 0.321 |
| NUtE | group multi-image, no U-Net, 6.11 corrected | 4.855 | 6.485 | 0.197 | corrected group route |
| NUtE | group multi-image, with U-Net, 6.11 corrected | 4.771 | 6.422 | 0.212 | corrected group route with small U-Net gain |

## Interpretation Change

The old NUtE headline result:

```text
R2 0.460, RMSE 10.251  # historical / superseded old-label result
```

must be treated as superseded because it used the old incorrect NUtE labels.

The corrected result is lower:

```text
single-image NUtE R2 0.188, RMSE 6.565
unseen-variety NUtE R2 0.170, Pearson 0.419
```

This means the project still has a defensible NUtE signal, but it should be described more cautiously:

> 标准化叶片图像对 corrected NUtE 有弱到中等预测信号，可用于趋势探索和高低潜力初筛；不能说已经达到强预测或精确定量水平。

## Code Changes

`corn_nitrogen_ai/metadata.py` now chooses phenotype files by target:

- target omitted or `Leaf nitrogen concentration` -> old full workbook
- target `TotalN` or `NUtE` -> latest workbook containing that target, currently `表型数据（6.11）(1).xlsx`

Corrected split directory:

```text
outputs/splits/nute_6_11_75_15_10/
```

Corrected NUtE demo model:

```text
outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib
```
