$ErrorActionPreference = "Stop"

Write-Host "Checking required cached feature files..."
$required = @(
  "outputs\group_aggregate_five_fold\leaf_nitrogen_all_views_plants\feature_all\fold_1\group_features.csv",
  "outputs\nitrogen_level_classifier\enhanced_optimization\enhanced_features.csv",
  "outputs\unet_feature_cache\threshold_plus_unet_continued_t052_s256_features.csv",
  "outputs\splits\leaf_nitrogen_concentration_75_15_10\metadata_for_splitting.csv"
)

foreach ($path in $required) {
  if (-not (Test-Path $path)) {
    throw "Missing required file: $path"
  }
}

Write-Host ""
Write-Host "Running formal validation-selected U-feature result..."
python .\optimize_group_ensemble_refit_nitrogen_levels.py `
  --unet-features outputs\unet_feature_cache\threshold_plus_unet_continued_t052_s256_features.csv `
  --unet-feature-mode unet_only `
  --member-family svc `
  --svc-k-values 160,320,600,1000,1400 `
  --svc-c-values 0.25,0.5,0.75,1.0,1.5,2.0,3.0 `
  --selection-metric accuracy `
  --output-dir outputs\nitrogen_level_classifier\reproduce_formal_u_feature_5889

Write-Host ""
Write-Host "Running fixed-fusion validation-auto result..."
python .\optimize_group_strategy_fusion_nitrogen_levels.py `
  --unet-features outputs\unet_feature_cache\threshold_plus_unet_continued_t052_s256_features.csv `
  --unet-feature-mode unet_only `
  --strategies kmid2,kcombo,regmeta_small9 `
  --selection-metric accuracy `
  --report-selection-scope fixed_fusions `
  --output-dir outputs\nitrogen_level_classifier\reproduce_fixed_fusion_auto_6095

Write-Host ""
Write-Host "Running current best low-to-medium soft override result..."
python .\optimize_group_strategy_fusion_nitrogen_levels.py `
  --unet-features outputs\unet_feature_cache\threshold_plus_unet_continued_t052_s256_features.csv `
  --unet-feature-mode unet_only `
  --strategies kmid2,kcombo,regmeta_small9 `
  --selection-metric accuracy `
  --report-selection-scope low_to_medium_fixed_fusions `
  --output-dir outputs\nitrogen_level_classifier\reproduce_lowmedium_soft_6143

Write-Host ""
Write-Host "Generating ordinal diagnostics from cached result tables..."
python -B .\analyze_ordinal_nitrogen_diagnostics.py

Write-Host ""
Write-Host "Done. Check:"
Write-Host "  outputs\nitrogen_level_classifier\reproduce_formal_u_feature_5889\run_summary.json"
Write-Host "  outputs\nitrogen_level_classifier\reproduce_fixed_fusion_auto_6095\run_summary.json"
Write-Host "  outputs\nitrogen_level_classifier\reproduce_lowmedium_soft_6143\run_summary.json"
Write-Host "  outputs\nitrogen_level_classifier\ordinal_diagnostics\ORDINAL_DIAGNOSTICS.md"
