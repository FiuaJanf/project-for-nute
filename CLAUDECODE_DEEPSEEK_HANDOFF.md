# Claude Code + DeepSeek Project Handoff

This file is the compact handoff for continuing the project with Claude Code using DeepSeek or another mostly text-first model. Read this first before exploring the repository.

## Critical 6.11 Data Correction

The user uploaded a corrected phenotype workbook:

```text
表型数据（6.11）(1).xlsx
```

This file corrects `TotalN` and `NUtE`. The previous NUtE headline result
(`R² 0.460`, RMSE `10.251`) is **superseded** because it used old incorrect labels.

Use these corrected results from now on:

| Target | Setting | MAE | RMSE | R2 | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | 0.168 | 0.221 | 0.207 | still old workbook; 6.11 lacks this column |
| TotalN | V10/PL1 corrected `hybrid_vote` | 0.634 | 0.798 | 0.244 | corrected comparison |
| NUtE | V10/PL1 corrected `extra_trees` | 4.890 | 6.565 | 0.188 | corrected single-image main result |
| NUtE | corrected unseen-variety, 10 repeats | 4.949 | 6.371 | 0.170 | Pearson 0.419, QWK 0.321 |
| NUtE | corrected group + U-Net | 4.771 | 6.422 | 0.212 | small U-Net gain |

Corrected split directory:

```text
outputs/splits/nute_6_11_75_15_10/
```

Corrected demo model:

```text
outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib
```

See `PHENOTYPE_611_AUDIT.md` before doing any further NUtE/TotalN work.

## Message To Paste Into Claude Code

```text
请先打开并阅读 D:\111课程实验\CLAUDECODE_DEEPSEEK_HANDOFF.md，然后按里面的优先级继续项目。

要求：
1. 质量优先，不要为了省 API 牺牲结果；但不要重复跑已经有明确结论的实验。
2. 当前主线是 NUtE，不是继续刷叶片氮浓度或氮等级分类。
3. 先确认当前结果和工作区状态，再跑下一步最有价值的实验。
4. 所有新结论要写回项目文档和 demo 工作台，最后做语法/页面验证并提交 git。
5. 不要夸大：当前图片是黑色背景标准化玉米叶片图，不是自然田间整株图像。
```

## Current Project Goal

The project predicts maize nitrogen traits from standardized black-background leaf RGB images.

Teacher-facing research question:

> 标准化玉米叶片 RGB 图像能否预测玉米氮利用效率 NUtE？

Recommended narrative:

- `NUtE`: main scientific/research line. It asks whether image phenotype reflects nitrogen-use efficiency.
- `Leaf nitrogen concentration`: application/demo line for field nitrogen diagnosis.
- `TotalN`: comparison line, not the core selling point, because total N is strongly affected by whole-plant biomass.

## Current Repository State

Project root:

```text
D:\111课程实验
```

Latest important commits before this audit:

```text
10c4627 docs: add claude deepseek handoff
f4300b0 fix: finalize v10 nute handoff and demo entrypoint
ebb79e1 feat: V10/PL1 enhanced extra_trees becomes new NUtE main result (R² 0.452 > 0.440)
3e38642 feat: add NUtE level classification via regression-to-tertile
cfff4aa feat: add NUtE demo mode, generalization check, and feature explainability
```

Always run `git status --short` first; previous handoff edits may be present if the current audit commit has not been applied yet.

Key files to read first:

```text
NUTE_RESEARCH_DIRECTION.md
CURRENT_BEST_RESULTS.md
RUN_COMMANDS.md
README.md
PROJECT_HISTORY_AND_DECISIONS.md
full_demo_app.py
corn_nitrogen_ai/run_split_folds.py
optimize_group_regression_refit_nitrogen.py
```

Important data:

```text
表型数据最终版.xlsx
image/
outputs/splits/leaf_nitrogen_concentration_75_15_10/
```

Important labels in the phenotype workbook:

```text
Leaf nitrogen concentration
TotalN
NUtE
Leaf biomass / Stem biomass / Grain biomass / Total plant biomass
Leaf nitrogen content / Stem nitrogen content / Grain nitrogen content
```

Main grouping key:

```text
group_plot_rep_n = plot_id + rep + nitrogen
```

Views/plants:

```text
R1, R3, V5, V10
PL1, PL2
```

## Current Results

Use the 6.11-corrected rows as the baseline. Older NUtE rows are historical only and must not be reported as current.

| Target | Setting | MAE | RMSE | R2 | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | 0.168 | 0.221 | 0.207 | Application demo target |
| TotalN | V10/PL1 corrected `hybrid_vote` | 0.634 | 0.798 | 0.244 | 6.11 corrected comparison |
| NUtE | V10/PL1 corrected `extra_trees` | 4.890 | 6.565 | 0.188 | **Current corrected single-image result** |
| NUtE | corrected unseen-variety, 10 repeats | 4.949 | 6.371 | 0.170 | Pearson 0.419; zero leakage overlap |
| NUtE | group multi-image, no U-Net, corrected | 4.855 | 6.485 | 0.197 | corrected group route |
| NUtE | group multi-image, with U-Net, corrected | 4.771 | 6.422 | 0.212 | corrected U-Net group route |

Current best NUtE single-image result file:

```text
outputs/target_probe/nute_v10_pl1_enhanced_global_selection/view_v10__plant_1__feature_all/global_validation_selection.json
```

The selected model is:

```text
extra_trees
```

Feature count: 701 enhanced features. Corrected target source is `表型数据（6.11）(1).xlsx`.

Important point about U-Net:

- The current corrected **single-image NUtE** demo result uses `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib` and does **not** use U-Net.
- U-Net is used in the **group multi-image NUtE** route through cached U-Net features.
- U-Net is still useful to report because it improves corrected group-level NUtE from R2 `0.197` to `0.212`, but do not claim it is the current single-image winner.

## V10/PL1 Enhanced Run Notes

The V10/PL1 enhanced feature cache must be generated before the fold run (it does not exist in the previous `_feature_cache`). Use:

```powershell
python -B extract_v10_features.py --view V10 --plant 1 --output-dir outputs/target_probe/nute_v10_pl1_enhanced_global_selection
```

This extracts 701 feature columns for 1245 V10/PL1 images (takes ~4-5 min for 1245 images). The feature cache is reused by the corrected 6.11 runs; the formal current demo bundle is `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`.

## Already Tested, Do Not Waste Time Repeating

1. NUtE calibration on R3/PL1 enhanced features:

```text
outputs/target_probe/nute_r3_pl1_enhanced_global_calibration/
```

Global validation-selected calibrated model:

```text
tree_vote_calibrated, RMSE 10.434, R2 0.434
```

This was worse than the uncalibrated R3/PL1 `tree_vote` R2 `0.440` and far below the historical pre-6.11 V10/PL1 tuned ExtraTrees R2 `0.460` (**superseded old-label result**), so do not use calibration as the main result unless new features change the situation.

2. Ordinary 106-feature view scan:

```text
outputs/target_probe/nute_view_scan_regular_features/view_scan_summary.csv
```

Top rows:

```text
V10/PL1 ordinary features: R2 0.411, RMSE 10.708
R3/PL1 ordinary features:  R2 0.411, RMSE 10.645
V5/PL1 ordinary features:  R2 0.393, RMSE 10.773
R1/PL1 ordinary features:  R2 0.377, RMSE 10.719
```

Interpretation:

- PL1 is clearly better than PL2.
- V10/PL1 and R3/PL1 are both promising under ordinary features.
- V10/PL1 enhanced 701-feature tuned `extra_trees_1000_mf040_leaf1` historically won with R2 `0.460`, but this is a **superseded old-label result** after the 6.11 correction.

3. Nitrogen level classification has already been heavily optimized. It is no longer the main research line. Do not spend the next phase trying to squeeze another tiny classification gain unless the user explicitly asks.

## Completed Priorities, Do Not Re-Run Blindly

Priority 1 is complete and later tuned: V10/PL1 enhanced 701-feature `extra_trees_1000_mf040_leaf1` was the historical NUtE single-image main result, with MAE `7.670`, RMSE `10.251`, R2 `0.460`; it is now **superseded by the corrected 6.11 labels**.

Priority 2 is complete: `full_demo_app.py` now loads the corrected 6.11 demo bundle `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib` and shows uploaded-image NUtE potential levels alongside the leaf nitrogen concentration output. The old bundle `outputs/final_models/nute_v10_pl1_extra_trees_1000_mf040_leaf1/model_bundle.joblib` is **historical/superseded**.

Priority 3 is historical/pre-6.11: regression-to-tertile NUtE classification gave accuracy `57.9%`, within-1 accuracy `93.7%`, and quadratic weighted kappa `0.572`. Do not use these as current formal results. Current corrected reporting should use high/low binary screening: median_all accuracy `0.687`, extreme high/low accuracy `0.742-0.744`.

Priority 4 has two versions: the old-label unseen-variety result MAE `7.784`, RMSE `10.537`, R2 `0.379`, Pearson `0.619`, Spearman `0.615`, QWK `0.590` is **historical/superseded**. The corrected 6.11 unseen-variety result is MAE `4.949`, RMSE `6.371`, R2 `0.170`, Pearson `0.419`, Spearman `0.427`, QWK `0.321`, with max leakage overlap `0`.

Priority 5 is historical/pre-6.11 as a lightweight explanation: tree-derived feature importance suggested color features dominated that NUtE model (color mean rank `310.3`; 16/16 features that appear in top-20 of at least 3 folds are color-derived; most stable feature `f_index_g_ratio_skew`). Treat this as model interpretation, not causal biology, and do not present it as a current corrected result unless rerun on 6.11 labels.

## Next Best Work, Quality Priority

### Priority A: Teacher-Facing Scientific QA

Prepare concise answers for likely questions:

- Why NUtE is the main scientific line instead of TotalN or leaf nitrogen concentration.
- Why the historical/superseded R2 `0.460` was meaningful under old labels but cannot be used as the current result.
- Why the demo reports NUtE as low/medium/high potential.
- Why U-Net is still useful in group-level work even though it is not the single-image winner.
- What the current data cannot prove: natural field whole-plant performance. Strict unseen-variety evidence is now available, but it is still a standardized leaf-image result rather than a field whole-plant result.

### Priority B: True Generalization Follow-Up

Completed in this phase: `scripts/nute_unseen_variety_check.py` runs the selected V10/PL1 feature path with repeated variety-held-out splits. Use the generated markdown report before rerunning:

```text
outputs/target_probe/nute_unseen_variety_check/NUTE_UNSEEN_VARIETY_CHECK.md
```

### Priority C: Report/PPT Readiness

Update the final report or PPT around this story:

```text
Leaf nitrogen concentration = application diagnosis line
NUtE = main scientific question
TotalN = comparison line
outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib = current corrected demo model
V10/PL1 tuned extra_trees_1000_mf040_leaf1 = historical/superseded old-label result
NUtE high/low potential screening = most defensible reporting output
```

Do not spend API budget trying tiny model tweaks before the narrative, plots, and caveats are clean.

## Commands You May Need

Current corrected V10/PL1 NUtE single-image reproduction:

```powershell
python -B extract_v10_features.py --view V10 --plant 1 --output-dir outputs/target_probe/nute_v10_pl1_enhanced_global_selection

python -B run_split_folds.py `
  --target NUtE `
  --splits-dir outputs/splits/nute_6_11_75_15_10 `
  --view V10 `
  --plant 1 `
  --feature-set all `
  --fast `
  --force-features `
  --output-root outputs/target_probe/nute_611_v10_pl1_5fold_fast
```

Historical R3/PL1 comparison remains in `outputs/target_probe/nute_r3_pl1_enhanced_global_selection`.

Group-level NUtE no U-Net:

```powershell
python -B optimize_group_regression_refit_nitrogen.py `
  --target NUtE `
  --k-values 80,160,320,600 `
  --tree-estimators 80 `
  --unet-features none `
  --output-dir outputs/target_probe/group_nute_611_refit_enriched_no_unet
```

Group-level NUtE with U-Net:

```powershell
python -B optimize_group_regression_refit_nitrogen.py `
  --target NUtE `
  --k-values 80,160,320,600 `
  --tree-estimators 80 `
  --output-dir outputs/target_probe/group_nute_611_refit_enriched_unet_t052
```

Start full project workbench:

```powershell
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
```

Syntax check after edits:

```powershell
python -m py_compile full_demo_app.py corn_nitrogen_ai/run_split_folds.py optimize_group_regression_refit_nitrogen.py
```

## Demo Current State

`full_demo_app.py` currently has:

- Multi-image upload.
- Scope choice:
  - 同一植株多视角
  - 同一区域多株
- Per-image previews and results.
- NUtE research result cards/tables.
- View/plant scan table.
- U-Net clarification.

It now has a true uploaded-image NUtE potential mode through the corrected bundle `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`. The old `outputs/final_models/nute_v10_pl1_extra_trees_1000_mf040_leaf1/model_bundle.joblib` path is historical/superseded. Keep the wording as "research prototype / high-low potential screening" rather than exact continuous-value ranking.

## Reporting Language

Good teacher-facing statement:

```text
我们不是只做一个会跑的 demo，而是在比较不同氮素性状与叶片图像表型之间的关系。
叶片氮浓度适合做应用诊断，TotalN 受整株生物量影响较大，6.11 修正后当前主线应表述为 NUtE 高/低潜力筛查。
V10/PL1 单图增强 701 维特征结合 tuned extra_trees_1000_mf040_leaf1 在旧标签下曾达到 R2 0.460；该结果现在是 historical / superseded，只能说明早期探索方向，不作为正式数字。
但当前数据是标准化黑色背景叶片图，不是自然田间整株图像，所以结论应限定为“标准化叶片图像表型能反映 NUtE 的一部分变异”。
```

Important caveats:

- Historical/superseded R2 `0.460` is not a current formal result and was not laboratory-grade quantification even before correction.
- RMSE about `10.3` NUtE units means use it for screening/trend/potential, not exact value ranking.
- Do not claim whole-plant field architecture unless new field images are available.
- Do not use `best_observed_test` as the formal number.

## Git Expectations

Before edits:

```powershell
git status --short
```

After edits:

```powershell
python -m py_compile <changed python files>
git diff --check
git add <changed files>
git commit -m "..."
```

Keep outputs under `outputs/`; they are generally ignored by git. Commit code and documentation, not large generated outputs unless the repo already tracks a specific small summary file.

## Text-Only / DeepSeek Notes

DeepSeek may not reliably inspect screenshots or visual layout. Use text outputs:

- Read HTML text from `full_demo_app.py` or use browser DOM text if available.
- Use CSV/JSON summaries instead of screenshots for numeric claims.
- If doing PPT or visual report later, require a render/visual QA pass before final delivery.

End goal for the next phase:

1. Prepare teacher-facing scientific QA and report/PPT materials around the V10/PL1 NUtE story.
2. Run a true unseen-variety / leave-variety-group-out NUtE check only if there is enough time and compute.
3. Keep the demo stable: leaf nitrogen concentration for application diagnosis, NUtE potential level for research prototype.
4. Avoid tiny leaderboard chasing unless it directly improves the report narrative or answers a teacher question.
5. Verify pages/scripts and commit code plus documentation changes.
