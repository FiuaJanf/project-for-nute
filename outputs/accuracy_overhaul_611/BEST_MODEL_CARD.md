# Best Model Card: 6.11 NUtE Accuracy Overhaul

## Status

No new model is recommended as a replacement.

## Current Model To Keep

- Path: `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`
- Data: `表型数据（6.11）(1).xlsx`
- Split: `outputs/splits/nute_6_11_75_15_10/`
- Route: V10/PL1 single image, enhanced `hand_701`, corrected 6.11 NUtE labels.
- Demo role: NUtE high/low potential screening, not precise numeric NUtE measurement.

## Training Command For Kept Baseline

```powershell
python -B train_final_model.py --target NUtE --view V10 --plant 1 --feature-set all --model-name extra_trees --features-csv outputs\target_probe\nute_v10_pl1_enhanced_global_selection\_feature_cache\features__view_v10__plant_1__seed_42.csv --fast --output-dir outputs\final_models\nute_611_v10_pl1_extra_trees
```

## Why No Replacement Was Promoted

- Best fixed-split gains were small and not confirmed by repeated group split or unseen-variety checks.
- Several stronger-looking tree/boosting routes had large train-val AUC gaps.
- Selective prediction can improve high-confidence subsets only when coverage is reported; it should not be presented as full-sample accuracy.

## Demo Recommendation

Do not replace the current demo default model. No `outputs/final_models/nute_611_accuracy_overhaul_best/` bundle was created.
