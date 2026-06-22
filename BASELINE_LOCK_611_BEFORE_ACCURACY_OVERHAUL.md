# Baseline Lock: 6.11 Corrected NUtE Before Accuracy Overhaul

Created: 2026-06-22

This file locks the current formal 6.11-corrected NUtE route before any new
accuracy-overhaul experiments. New experiments must not overwrite the formal
model, split, result, demo, or presentation artifacts listed here.

## Git State At Lock Time

- Repository HEAD: `ee366de`
- `git status --short` before new experiments showed only pre-existing
  untracked workspace artifacts:
  - `.codex/`
  - `build/`
  - `dist/`
  - `ppt+photos.compressed_tmp.pptx`
  - `ppt+photos.pptx`
  - `scripts/build_nute_611_presentation.mjs`
  - `web_gpt_upload_611/`
  - `web_gpt_upload_611_learning_pack/`
  - `~$ppt+photos.pptx`
  - `华农主题ppt模板.pptx`
  - `同学ppt截图.jpg`

## Formal Current Route

- Formal data file: `表型数据（6.11）(1).xlsx`
- Formal NUtE split: `outputs/splits/nute_6_11_75_15_10/`
- Formal NUtE single-image model:
  `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`
- Model route: 6.11-corrected `NUtE`, V10 / PL1, single image,
  enhanced 701-feature table, validation-selected `extra_trees`.

## Formal Metrics To Preserve

- Single-image regression: MAE `4.890`, RMSE `6.565`, R2 `0.188`
- Full-sample high/low baseline: accuracy `0.687`, balanced accuracy `0.691`,
  AUC about `0.727`
- Extreme high/low screening baseline: accuracy `0.742-0.744`
- Unseen-variety stress test: R2 `0.170`, Pearson `0.419`, Spearman `0.427`
- Demo scope: NUtE high/low potential screening, not precise numeric NUtE
  measurement.

## Explicitly Superseded Result

The old NUtE R2 `0.460` result used old labels and must not be used as a
current formal result. It may only appear as historical context with a clear
"superseded by 6.11 correction" note.

## Baseline Archive

Archive path:

`outputs/archive_baseline_611_before_accuracy_overhaul/`

Archive contents:

- Formal model directory snapshot:
  `formal_model_nute_611_v10_pl1_extra_trees/`
- Formal split directory snapshot:
  `splits_nute_6_11_75_15_10/`
- Formal high/low classification result snapshot:
  `binary_high_low_overfit_control/`
- Formal unseen-variety result snapshot:
  `unseen_variety_nute_611/`
- Formal single-image regression result snapshot:
  `single_image_regression_result/`
- Demo key file snapshot:
  `demo_key_files/`
- Key document snapshots:
  `documents_snapshot/`
- File inventory:
  `archive_file_inventory.json`

Archive verification at creation time:

- Files copied: `97`
- Total copied bytes: `141,928,745`

## Rules For Accuracy Overhaul

- Write all new outputs under `outputs/accuracy_overhaul_611/`.
- Do not overwrite `outputs/final_models/nute_611_v10_pl1_extra_trees/`.
- Do not overwrite `outputs/splits/nute_6_11_75_15_10/`.
- Do not tune on the fixed test set.
- Do not mix random-split scores into fixed group-split formal results.
- Do not allow any group to cross train/validation/test boundaries.
- Do not update the formal PPT or demo default model unless a new route beats
  this baseline under stable repeated group split and unseen-variety checks.
