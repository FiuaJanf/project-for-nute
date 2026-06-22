# Auto-Generated Experiment Report

## Current Hybrid Single-Image Result

| stat | mae   | rmse  | r2    |
| ---- | ----- | ----- | ----- |
| mean | 0.170 | 0.224 | 0.190 |
| std  | 0.002 | 0.003 | 0.018 |

Five-fold ensemble: MAE 0.169, RMSE 0.222, R2 0.201



## View/Plant Comparison

| view | plant | model         | mae   | rmse  | r2    |
| ---- | ----- | ------------- | ----- | ----- | ----- |
| r3   | 1     | ridge         | 0.186 | 0.232 | 0.205 |
| r3   | 2     | ridge         | 0.193 | 0.240 | 0.129 |
| r1   | 2     | ridge         | 0.193 | 0.241 | 0.142 |
| v10  | 1     | ridge         | 0.202 | 0.243 | 0.088 |
| v10  | 2     | extra_trees   | 0.199 | 0.249 | 0.046 |
| r1   | 1     | ridge         | 0.200 | 0.251 | 0.096 |
| v5   | 1     | random_forest | 0.214 | 0.260 | 0.026 |
| v5   | 2     | ridge         | 0.218 | 0.276 | 0.010 |


## Unseen-Variety Split

| view | plant | model | mae   | rmse  | r2    |
| ---- | ----- | ----- | ----- | ----- | ----- |
| r3   | 1     | ridge | 0.188 | 0.235 | 0.235 |
| r3   | 1     | ridge | 0.190 | 0.237 | 0.222 |


## Feature Ablation

| feature_set      | feature_count | model | mae   | rmse  | r2    |
| ---------------- | ------------- | ----- | ----- | ----- | ----- |
| color_texture    | 56            | ridge | 0.180 | 0.224 | 0.258 |
| color_shape      | 55            | ridge | 0.181 | 0.226 | 0.243 |
| color            | 45            | ridge | 0.183 | 0.229 | 0.222 |
| vegetation       | 40            | ridge | 0.184 | 0.231 | 0.214 |
| all              | 106           | ridge | 0.186 | 0.232 | 0.205 |
| color_vegetation | 85            | ridge | 0.184 | 0.234 | 0.191 |
| texture          | 11            | ridge | 0.198 | 0.249 | 0.083 |
| shape            | 10            | ridge | 0.207 | 0.258 | 0.014 |


## CNN Baselines

| experiment                                         | model    | image_mode | image_size | best_epoch | mae   | rmse  | r2    |
| -------------------------------------------------- | -------- | ---------- | ---------- | ---------- | ----- | ----- | ----- |
| leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4   | tiny_cnn | raw        | 128        | 9          | 0.183 | 0.238 | 0.085 |
| leaf_nitrogen_r3_pl1_tiny_fold1_crop_img96_lr1e4   | tiny_cnn | crop       | 96         | 4          | 0.186 | 0.241 | 0.063 |
| leaf_nitrogen_r3_pl1_tiny_fold1_img96_lr1e4        | tiny_cnn | raw        | 96         | 6          | 0.186 | 0.241 | 0.060 |
| leaf_nitrogen_r3_pl1_tiny_fold1_masked_img96_lr1e4 | tiny_cnn | masked     | 96         | 6          | 0.188 | 0.243 | 0.043 |

