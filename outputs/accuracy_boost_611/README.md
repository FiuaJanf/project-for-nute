# NUtE Accuracy Boost Experiments (6.11 corrected)

This folder contains exploratory experiments that test whether the corrected
6.11 NUtE high/low screening accuracy can be improved beyond the current formal
baseline.

These files do not replace the formal results under `outputs/target_probe/` or
the final demo model under `outputs/final_models/`.

## Reproduce

```powershell
python scripts\accuracy_boost_nute_611.py
```

To regenerate only the Markdown summary from existing CSV/JSON outputs:

```powershell
python scripts\accuracy_boost_nute_611.py --summary-only
```

## Main Outputs

- `00_baseline_recheck/`: rechecks the official corrected high/low baseline.
- `01_model_search/`: model-search fold metrics, summaries, and predictions.
- `02_feature_selection/`: feature-selection and dimensionality experiments.
- `03_extreme_screening/`: high/low tail screening experiments with coverage.
- `04_selective_prediction/`: high-confidence screening by prediction confidence.
- `05_group_aggregation/`: single-image versus multi-image/group aggregation.
- `figures/`: key diagnostic plots.
- `ACCURACY_BOOST_SUMMARY.md`: human-readable summary and recommendation.

## Current Interpretation

The validation-selected all-sample candidate did not improve over the formal
baseline. The current corrected 6.11 formal result should remain unchanged.
The useful finding is diagnostic: selective prediction and extreme-tail
screening can improve accuracy under reduced coverage, while broad model
search does not provide a stable replacement result.
