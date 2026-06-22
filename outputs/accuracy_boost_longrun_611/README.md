# Long-run NUtE Accuracy Boost Experiments (6.11 corrected)

This folder contains the second-stage exploratory experiments for improving
NUtE high/low screening accuracy. It is intentionally separate from the formal
results under `outputs/target_probe/` and does not replace the PPT/demo result
line.

## Reproduce

```powershell
python scripts\accuracy_boost_longrun_nute_611.py --n-repeats 10
```

If group-level and model-search CSVs already exist, resume the later stages:

```powershell
python scripts\accuracy_boost_longrun_nute_611.py --n-repeats 10 --reuse-existing
```

## Key Files To Read First

- `LONGRUN_ACCURACY_BOOST_SUMMARY.md`
- `topline_method_comparison.csv`
- `01_group_level_longrun/group_level_feature_summary.csv`
- `02_long_model_search/model_search_summary.csv`
- `03_ensemble/ensemble_summary.csv`
- `04_stable_feature_selection/feature_selection_summary.csv`
- `04_stable_feature_selection/top_features_stability.csv`
- `05_selective_prediction/selective_prediction_summary.csv`
- `06_repeated_validation/repeated_group_split_summary.csv`
- `figures/`

## Interpretation

No validation-selected full-sample candidate shows a stable enough improvement
over the formal baseline (`accuracy 0.687`, `AUC 0.727`) to replace the PPT/demo
main result. The clearest positive result is selective prediction: accuracy
increases when low-confidence samples are rejected, but this must always be
reported together with coverage.

Large per-sample prediction CSVs are reproducible from the script and are not
needed for most review or presentation work.
