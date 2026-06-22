"""Full local web app for the corn leaf nitrogen project.

Run:

    python -B full_demo_app.py --open-browser

Then open:

    http://127.0.0.1:8770

This app keeps the lightweight demo_app.py unchanged and adds a richer project
dashboard: overview, single/batch prediction, experiment tables, method notes,
and code/file references.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
import tempfile
import threading
import time
import webbrowser
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from demo_app import (  # noqa: E402
    DEFAULT_MODEL,
    display_feature_name,
    display_feature_set,
    display_target_name,
    image_to_data_uri,
    mask_overlay_data_uri,
    predict_image,
)
from corn_nitrogen_ai.features import imread_any, make_leaf_mask  # noqa: E402


APP_TITLE = "玉米叶片氮素表型估计工作台"
DEFAULT_PORT = 8770
UPLOAD_LIMIT = 12

NUTE_DEFAULT_MODEL = (
    "outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib"
)


def prepare_runtime_cwd() -> None:
    """Use the executable folder as cwd when running from a PyInstaller build."""
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).resolve().parent)

# NUtE tertile thresholds from the corrected 6.11 phenotype split train sets.
NUTE_LOW_CUT = 34.55
NUTE_HIGH_CUT = 40.26

NUTE_EVIDENCE = [
    (
        "连续回归排序信号",
        "R² 0.188 / Pearson 0.439 / Spearman 0.455",
        "说明图像里有方向性信号，但不适合包装成精确数值测量。",
    ),
    (
        "回归分数切 high/low",
        "accuracy 0.677 / AUC 0.739",
        "不用二分类标签训练，也能把高低 NUtE 材料拉开。",
    ),
    (
        "判 high 的真实 NUtE 更高",
        "39.627 vs 33.873",
        "模型预测 high 组的实测均值明显高于 predicted low 组。",
    ),
    (
        "过拟合控制后二分类",
        "median_all accuracy 0.687",
        "采用 corrected 6.11 fixed group split，不用 test best observed 作为主数。",
    ),
    (
        "高低两端筛查",
        "accuracy 0.742-0.744",
        "去掉中间模糊样本后，更符合育种/材料初筛的使用场景。",
    ),
    (
        "ResNet18 embedding probe",
        "没有超过 hand_701",
        "预训练深度特征单独或拼接都没有稳定提升 R²、Spearman 或 AUC。",
    ),
]

SCOPE_OPTIONS = {
    "single_image": {
        "label": "单张图像",
        "short": "单图",
        "subject": "这张叶片图像",
        "result_title": "单张图像参考结果",
        "description": "查看单张叶片的 mask、Leaf N 预测和 NUtE 潜力参考。",
    },
    "sample_bag": {
        "label": "同一样品袋 / 同一小区多图",
        "short": "样品袋/小区",
        "subject": "同一样品袋或同一小区",
        "result_title": "样品袋/小区综合参考",
        "description": "适用于同一小区取样的两株或多张叶片图像，逐图预测后综合判断。",
    },
    "batch_demo": {
        "label": "多个小区批量演示",
        "short": "批量演示",
        "subject": "本次上传批次",
        "result_title": "批量演示汇总",
        "description": "用于课堂演示或批量查看，不把不同小区合并成一个样品结论。",
    },
}

SCOPE_ALIASES = {
    "single_plant": "sample_bag",
    "plot_area": "sample_bag",
}

REPORT_FIGURES = {
    "view_plant_rmse.png": "视角 / 植株位置 RMSE 对比",
    "view_plant_r2.png": "视角 / 植株位置 R² 对比",
    "feature_ablation_rmse.png": "特征消融 RMSE 对比",
    "feature_ablation_r2.png": "特征消融 R² 对比",
    "variety_split_rmse.png": "未见品种划分 RMSE",
    "cnn_rmse.png": "CNN 对照实验 RMSE",
}

CSV_PATHS = {
    "split_metadata": Path("outputs/splits/leaf_nitrogen_concentration_75_15_10/metadata_for_splitting.csv"),
    "split_summary": Path("outputs/splits/leaf_nitrogen_concentration_75_15_10/split_summary.csv"),
    "hybrid_fold": Path(
        "outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/"
        "view_r3__plant_1__feature_all/five_fold_summary.csv"
    ),
    "hybrid_aggregate": Path(
        "outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/"
        "view_r3__plant_1__feature_all/five_fold_aggregate.csv"
    ),
    "calibrated_analysis": Path("outputs/optimization/calibration_candidate_analysis/analysis_summary.json"),
    "group_regression": Path("outputs/regression/group_refit_enriched_no_unet/run_summary.json"),
    "nute_single_aggregate": Path(
        "outputs/target_probe/nute_611_v10_pl1_5fold_fast/"
        "view_v10__plant_1__feature_all/five_fold_aggregate.csv"
    ),
    "nute_single_global": Path(
        "outputs/target_probe/nute_611_v10_pl1_5fold_fast/"
        "view_v10__plant_1__feature_all/"
        "global_validation_selection.json"
    ),
    "nute_single_global_r3": Path(
        "outputs/target_probe/nute_r3_pl1_enhanced_global_selection/"
        "view_r3__plant_1__feature_all/global_validation_selection.json"
    ),
    "nute_unseen_variety": Path(
        "outputs/target_probe/nute_611_unseen_variety_check/metrics_summary.json"
    ),
    "nute_view_scan": Path("outputs/target_probe/nute_view_scan_regular_features/view_scan_summary.csv"),
    "totaln_single_aggregate": Path(
        "outputs/target_probe/totaln_611_v10_pl1_5fold_fast/"
        "view_v10__plant_1__feature_all/five_fold_aggregate.csv"
    ),
    "totaln_single_global": Path(
        "outputs/target_probe/totaln_611_v10_pl1_5fold_fast/"
        "view_v10__plant_1__feature_all/global_validation_selection.json"
    ),
    "group_nute_no_unet": Path("outputs/target_probe/group_nute_611_refit_enriched_no_unet/run_summary.json"),
    "group_nute_unet": Path("outputs/target_probe/group_nute_611_refit_enriched_unet_t052/run_summary.json"),
    "view_summary": Path("outputs/experiments/leaf_nitrogen_concentration/summary.csv"),
    "ablation_summary": Path("outputs/experiments_ablation/leaf_nitrogen_concentration/summary.csv"),
    "variety_summary": Path("outputs/experiments_variety_split/leaf_nitrogen_concentration/summary.csv"),
    "nitrogen_metrics": Path("outputs/optimization/calibration_candidate_analysis/metrics_by_nitrogen.csv"),
}

COLUMN_LABELS = {
    "stat": "统计",
    "fold": "折数",
    "view": "视角",
    "plant": "植株",
    "feature_set": "特征集合",
    "feature_count": "特征数",
    "model": "模型",
    "best_model_by_val": "验证集最优",
    "best_model_by_summary": "最优模型",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "val_rmse": "验证 RMSE",
    "nitrogen": "氮处理",
    "n": "数量",
    "bias": "偏差",
    "train_rows": "训练图片",
    "val_rows": "验证图片",
    "test_rows": "测试图片",
    "train_groups": "训练分组",
    "val_groups": "验证分组",
    "test_groups": "测试分组",
    "leaking_group_count": "泄漏分组数",
    "experiment": "实验",
    "image_mode": "图像模式",
    "image_size": "图像尺寸",
    "best_epoch": "最佳轮次",
    "target": "预测目标",
    "scope": "实验设置",
    "source": "结果来源",
}


STYLE = """
:root {
  --ink: #172326;
  --muted: #5d6e72;
  --line: #d9e2df;
  --panel: #ffffff;
  --wash: #f5f7f5;
  --accent: #176b5d;
  --accent-strong: #0d5148;
  --accent-soft: #e4f1ed;
  --gold: #a46618;
  --gold-soft: #fff4df;
  --blue: #2d6288;
  --blue-soft: #e8f1f7;
  --orange: #a65316;
  --orange-soft: #fff0e5;
  --steel: #445a70;
  --steel-soft: #e8eef3;
  --danger: #8a1f11;
  --danger-soft: #fff2ef;
  --shadow: 0 14px 36px rgba(24, 43, 47, 0.09);
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
  color: var(--ink);
  background:
    linear-gradient(180deg, #edf4f1 0, #f7f8f6 250px, #f7f8f6 100%);
}
a {
  color: var(--accent-strong);
  text-decoration: none;
}
:focus-visible {
  outline: 3px solid #0f5b50;
  outline-offset: 3px;
}
.skip-link {
  position: absolute;
  left: 18px;
  top: -48px;
  z-index: 20;
  padding: 10px 14px;
  border-radius: 6px;
  background: #fff;
  color: var(--accent-strong);
  font-weight: 800;
  box-shadow: var(--shadow);
}
.skip-link:focus {
  top: 12px;
}
.shell {
  width: min(1240px, calc(100vw - 36px));
  margin: 22px auto 48px;
}
.topbar {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 20px;
  padding: 22px 24px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-left: 6px solid var(--accent);
  border-radius: 8px;
  box-shadow: var(--shadow);
}
h1 {
  margin: 0 0 8px;
  font-size: 30px;
  line-height: 1.2;
  letter-spacing: 0;
}
.subtitle {
  color: var(--muted);
  line-height: 1.6;
  max-width: 820px;
}
.status-pill {
  min-width: 150px;
  text-align: center;
  padding: 9px 12px;
  border-radius: 6px;
  background: var(--accent-soft);
  color: var(--accent-strong);
  font-size: 13px;
  font-weight: 700;
}
.top-actions {
  display: grid;
  gap: 10px;
  justify-items: stretch;
}
.integrity-badge {
  position: relative;
  max-width: 220px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background: #fbfdfc;
  color: #28484d;
  font-size: 12px;
  line-height: 1.45;
}
.integrity-badge summary {
  cursor: pointer;
  min-height: 38px;
  padding: 9px 11px;
  font-weight: 800;
  list-style-position: inside;
}
.integrity-badge div {
  padding: 0 12px 12px;
  color: var(--muted);
}
.integrity-badge ul {
  margin: 8px 0 0 18px;
  padding: 0;
}
.nav {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 16px 0 0;
}
.nav a {
  display: inline-flex;
  align-items: center;
  min-height: 36px;
  padding: 8px 12px 9px;
  border: 1px solid var(--line);
  border-bottom: 2px solid var(--line);
  border-radius: 6px;
  background: #fff;
  color: #2d4549;
  font-size: 14px;
  font-weight: 700;
}
.nav a.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
  border-bottom-color: var(--accent-strong);
  box-shadow: inset 0 -2px 0 rgba(255, 255, 255, 0.28);
}
.value-line {
  margin-top: 18px;
  padding: 16px 18px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background: #fbfdfc;
  color: #243d40;
  font-size: 18px;
  line-height: 1.45;
  font-weight: 700;
}
.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.05fr) minmax(360px, 0.95fr);
  gap: 22px;
  align-items: stretch;
  margin-top: 18px;
  padding: 26px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background:
    linear-gradient(135deg, rgba(228, 241, 237, 0.78), rgba(255, 255, 255, 0.96) 54%),
    #ffffff;
  box-shadow: var(--shadow);
}
.hero-kicker {
  display: inline-flex;
  width: fit-content;
  margin-bottom: 14px;
  padding: 5px 9px;
  border: 1px solid #bcd4ce;
  border-radius: 6px;
  background: #f7fbfa;
  color: var(--accent-strong);
  font-size: 12px;
  font-weight: 900;
  letter-spacing: 0;
}
.hero-title {
  margin: 0;
  max-width: 780px;
  color: #12302f;
  font-size: 38px;
  line-height: 1.14;
  text-wrap: pretty;
}
.hero-claim {
  margin: 18px 0 0;
  max-width: 760px;
  color: #315257;
  font-size: 20px;
  font-weight: 700;
  line-height: 1.55;
  text-wrap: pretty;
}
.hero-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 22px;
}
.action-link {
  display: inline-flex;
  align-items: center;
  min-height: 42px;
  padding: 9px 13px;
  border: 1px solid var(--accent);
  border-radius: 6px;
  background: var(--accent);
  color: #fff;
  font-weight: 800;
}
.action-link.secondary {
  background: #fff;
  color: var(--accent-strong);
}
.hero-visual {
  display: grid;
  align-content: stretch;
}
.visual-comparison {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.image-frame {
  min-height: 230px;
  padding: 10px;
  border: 1px solid #d6e4e0;
  border-radius: 8px;
  background: #f8fbfa;
}
.image-frame img {
  width: 100%;
  min-height: 210px;
  max-height: 300px;
  object-fit: contain;
  border-radius: 6px;
  background: #060807;
}
.image-frame label {
  display: block;
  margin: 0 0 8px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 800;
}
.visual-caption {
  margin-top: 12px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
}
.visual-flow {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.visual-flow span {
  display: inline-flex;
  min-height: 30px;
  align-items: center;
  padding: 5px 9px;
  border: 1px solid #cfe0dc;
  border-radius: 6px;
  background: #fff;
  color: #28484d;
  font-size: 12px;
  font-weight: 900;
}
.metrics {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
  margin-top: 18px;
}
.metric {
  min-height: 104px;
  padding: 16px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 8px 22px rgba(24, 43, 47, 0.06);
}
.metric b {
  display: block;
  font-size: 26px;
  line-height: 1.1;
  margin: 4px 0 7px;
  color: var(--accent-strong);
}
.metric span {
  color: var(--muted);
  font-size: 13px;
  line-height: 1.45;
}
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 340px;
  gap: 18px;
  align-items: start;
  margin-top: 18px;
}
.panel {
  padding: 22px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 8px 24px rgba(24, 43, 47, 0.06);
}
.panel + .panel {
  margin-top: 18px;
}
.section-title {
  margin: 0 0 14px;
  font-size: 18px;
  line-height: 1.35;
}
.muted {
  color: var(--muted);
  line-height: 1.65;
}
.upload-zone {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 14px;
  align-items: end;
}
.scope-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 12px 0;
}
.scope-option {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 10px;
  align-items: start;
  min-height: 82px;
  padding: 12px;
  border: 1px solid #bfd0cc;
  border-radius: 8px;
  background: #fbfdfc;
  cursor: pointer;
}
.scope-option input {
  margin-top: 4px;
}
.scope-option span {
  display: block;
  font-weight: 700;
  color: #243d40;
}
.scope-option small {
  display: block;
  margin-top: 4px;
  color: var(--muted);
  line-height: 1.45;
}
label {
  display: block;
  font-weight: 700;
  margin-bottom: 8px;
}
input[type=file] {
  width: 100%;
  min-height: 48px;
  padding: 10px;
  border: 1px solid #bfd0cc;
  border-radius: 6px;
  background: #fff;
}
input[type=file]::file-selector-button {
  margin-right: 12px;
  border: 0;
  border-radius: 5px;
  background: var(--accent-soft);
  color: var(--accent-strong);
  padding: 8px 12px;
  font-weight: 700;
  cursor: pointer;
}
button {
  min-height: 48px;
  border: 0;
  border-radius: 6px;
  background: var(--accent);
  color: #fff;
  padding: 12px 18px;
  font-size: 15px;
  font-weight: 700;
  cursor: pointer;
  box-shadow: 0 8px 18px rgba(23, 107, 93, 0.18);
}
button:hover {
  background: var(--accent-strong);
}
.workflow {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
.step {
  min-height: 120px;
  padding: 16px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
}
.step strong {
  display: block;
  margin-bottom: 8px;
}
.notice {
  padding: 14px 16px;
  border: 1px solid #e6c995;
  border-radius: 8px;
  background: var(--gold-soft);
  color: #5f4012;
  line-height: 1.6;
}
.research-note {
  border-color: #bfd8d2;
  background: #f4fbf8;
  color: #28484d;
}
.model-lanes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-top: 14px;
}
.model-lane {
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
}
.model-lane b {
  display: block;
  margin-bottom: 6px;
  color: #21383b;
}
.process-bar {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 12px 0 18px;
}
.process-step {
  min-height: 78px;
  padding: 13px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background: #f7fbfa;
}
.process-step span {
  display: inline-grid;
  place-items: center;
  width: 24px;
  height: 24px;
  margin-bottom: 8px;
  border-radius: 50%;
  background: var(--accent);
  color: #fff;
  font-size: 13px;
  font-weight: 900;
}
.process-step b {
  display: block;
  color: #21383b;
}
.process-step small {
  display: block;
  margin-top: 4px;
  color: var(--muted);
  line-height: 1.45;
}
.sample-flow {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  gap: 8px;
  margin: 12px 0 18px;
}
.sample-flow-step {
  min-height: 86px;
  padding: 11px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background: #fbfdfc;
}
.sample-flow-step b {
  display: block;
  margin-bottom: 5px;
  color: #21383b;
  font-size: 13px;
}
.sample-flow-step small {
  display: block;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}
.upload-warning {
  margin-top: 12px;
  border-color: #ddb977;
  background: #fff8eb;
}
.error {
  border-color: #f0c8bf;
  background: var(--danger-soft);
  color: var(--danger);
}
.result-grid {
  display: grid;
  grid-template-columns: 320px minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}
.score-box {
  padding: 18px;
  border-radius: 8px;
  border: 1px solid #cbe4dd;
  background: var(--accent-soft);
}
.score-box.low {
  border-color: #cbe4dd;
  background: var(--accent-soft);
}
.score-box.mid {
  border-color: #c9d9e5;
  background: var(--blue-soft);
}
.score-box.high {
  border-color: #e9c6ad;
  background: var(--orange-soft);
}
.score {
  margin: 10px 0 4px;
  font-size: 48px;
  font-weight: 700;
  line-height: 1;
  color: var(--accent-strong);
}
.score-box.mid .score {
  color: var(--blue);
}
.score-box.high .score {
  color: var(--orange);
}
.summary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(132px, 1fr));
  gap: 10px;
  margin-top: 14px;
}
.summary-tile {
  min-height: 82px;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
}
.summary-tile span {
  display: block;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.35;
}
.summary-tile b {
  display: block;
  margin-top: 4px;
  color: #21383b;
  font-size: 20px;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}
.nute-dashboard {
  display: grid;
  grid-template-columns: minmax(280px, 0.85fr) minmax(0, 1.15fr);
  gap: 18px;
  align-items: center;
  margin-top: 14px;
}
.nute-gauge {
  padding: 18px;
  border: 1px solid #cfe0dc;
  border-radius: 8px;
  background: #fbfdfc;
}
.gauge-score {
  display: flex;
  justify-content: space-between;
  gap: 14px;
  align-items: end;
  margin-bottom: 14px;
}
.gauge-score strong {
  color: var(--accent-strong);
  font-size: 42px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
}
.gauge-score span {
  color: var(--muted);
  font-weight: 800;
}
.gauge-track {
  position: relative;
  height: 18px;
  border-radius: 999px;
  background: linear-gradient(90deg, #d8b765 0 38%, #70aaa0 38% 64%, #1f7a5b 64% 100%);
  box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.08);
}
.gauge-pointer {
  position: absolute;
  top: -8px;
  left: var(--nute-pos);
  width: 3px;
  height: 34px;
  border-radius: 3px;
  background: #173236;
  transform: translateX(-50%);
}
.gauge-labels {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin-top: 8px;
  color: var(--muted);
  font-size: 12px;
}
.gauge-labels span:nth-child(2) {
  text-align: center;
}
.gauge-labels span:nth-child(3) {
  text-align: right;
}
.range-badge {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  margin-top: 10px;
  padding: 5px 9px;
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.72);
  color: #243d40;
  font-size: 13px;
  font-weight: 700;
}
.preview-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.processed-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin-top: 14px;
}
.processed-card {
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
  overflow: hidden;
}
.processed-head {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  align-items: start;
  padding: 12px;
  border-bottom: 1px solid var(--line);
}
.processed-head strong {
  display: block;
  color: #243d40;
  line-height: 1.35;
  word-break: break-word;
}
.processed-head span {
  color: var(--muted);
  font-size: 13px;
  white-space: nowrap;
}
.processed-images {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  padding: 12px;
}
.processed-images label {
  margin-bottom: 6px;
  color: var(--muted);
  font-size: 12px;
}
.processed-meta {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0;
  border-top: 1px solid var(--line);
}
.processed-meta div {
  min-height: 58px;
  padding: 10px;
  border-right: 1px solid var(--line);
}
.processed-meta div:last-child {
  border-right: 0;
}
.processed-meta span {
  display: block;
  color: var(--muted);
  font-size: 12px;
}
.processed-meta b {
  display: block;
  margin-top: 3px;
  color: #21383b;
  font-size: 16px;
  font-variant-numeric: tabular-nums;
}
img {
  display: block;
  max-width: 100%;
  border-radius: 6px;
  border: 1px solid var(--line);
  background: #111;
}
.figures {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
}
.figure-label {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 8px;
  color: #23383c;
  font-weight: 700;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 10px;
  font-size: 14px;
}
th, td {
  border-bottom: 1px solid #e6eeec;
  padding: 9px 8px;
  text-align: left;
  vertical-align: top;
  line-height: 1.45;
  overflow-wrap: anywhere;
}
th {
  color: #2d4549;
  background: #f8fbfa;
  font-weight: 700;
}
td.num {
  font-variant-numeric: tabular-nums;
}
.two-col {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
.two-col > div {
  min-width: 0;
  overflow-x: auto;
}
.reason-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}
.evidence-chain {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-top: 14px;
}
.evidence-step {
  min-height: 168px;
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
  position: relative;
}
.evidence-step::after {
  content: none;
  display: none;
}
.evidence-index {
  display: inline-grid;
  place-items: center;
  width: 26px;
  height: 26px;
  margin-bottom: 10px;
  border-radius: 50%;
  background: var(--accent-soft);
  color: var(--accent-strong);
  font-weight: 900;
}
.evidence-step b {
  display: block;
  margin-bottom: 6px;
  color: #21383b;
}
.evidence-step strong {
  display: block;
  margin-bottom: 6px;
  color: var(--accent-strong);
  font-variant-numeric: tabular-nums;
}
.reason-card {
  min-height: 128px;
  padding: 16px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
}
.reason-card b {
  display: block;
  margin-bottom: 8px;
  color: #263d41;
}
.metric-mini {
  margin-bottom: 6px;
  color: #0f5b50;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}
.download-row {
  display: flex;
  justify-content: space-between;
  gap: 14px;
  align-items: center;
}
.download-link {
  display: inline-flex;
  align-items: center;
  min-height: 36px;
  padding: 8px 12px;
  border-radius: 6px;
  background: #fff;
  border: 1px solid #d9bd84;
  color: #5f4012;
  font-weight: 700;
  white-space: nowrap;
}
.code {
  display: block;
  overflow-x: auto;
  padding: 14px;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: #f8fbfa;
  color: #172326;
  font-family: Consolas, "Courier New", monospace;
  font-size: 13px;
  line-height: 1.55;
}
.fold-panel {
  margin-top: 14px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fff;
}
.fold-panel summary {
  cursor: pointer;
  min-height: 46px;
  padding: 12px 14px;
  color: #21383b;
  font-weight: 800;
}
.fold-panel > div {
  padding: 0 16px 16px;
  overflow-x: auto;
}
.file-list td:first-child {
  width: 260px;
  font-family: Consolas, "Courier New", monospace;
  font-size: 13px;
}
.footer-note {
  margin-top: 18px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.6;
}
@media (max-width: 980px) {
  .topbar, .layout, .result-grid, .upload-zone, .two-col, .download-row, .hero, .nute-dashboard { display: block; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .workflow, .figures, .preview-grid, .reason-grid, .scope-grid, .summary-grid, .processed-grid, .processed-meta, .process-bar, .model-lanes, .visual-comparison, .sample-flow { grid-template-columns: 1fr; }
  .evidence-chain { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .evidence-step::after { display: none; }
  .status-pill { margin-top: 14px; }
  .top-actions { justify-items: stretch; }
  .integrity-badge { max-width: none; margin-top: 10px; }
  button { margin-top: 12px; width: 100%; }
  .hero-visual { margin-top: 18px; }
}
@media (max-width: 600px) {
  .shell { width: min(100vw - 24px, 1240px); margin-top: 12px; }
  .topbar, .panel { padding: 18px; }
  h1 { font-size: 24px; }
  .hero { padding: 18px; }
  .hero-title { font-size: 28px; }
  .hero-claim { font-size: 17px; }
  .metrics { grid-template-columns: 1fr; }
  .score { font-size: 42px; }
  .gauge-score strong { font-size: 34px; }
  .processed-images { grid-template-columns: 1fr; }
  .evidence-chain { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    scroll-behavior: auto !important;
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
  }
}
@media print {
  body { background: #fff; }
  .shell { width: 100%; margin: 0; }
  .nav, .footer-note, button, input[type=file], .download-link { display: none !important; }
  .topbar, .panel, .hero, .metric, .summary-tile, .processed-card, .reason-card, .evidence-step, .fold-panel {
    box-shadow: none !important;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .panel, .hero { margin-top: 14px; }
  a { color: #12302f; }
}
"""


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "NA"
    try:
        if pd.isna(value):
            return "NA"
    except TypeError:
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    text = str(value)
    return text if text else "NA"


def nitrogen_band(value: float) -> tuple[str, str]:
    if value < 1.206:
        return "low", "低氮参考区间"
    if value < 1.442:
        return "mid", "中氮参考区间"
    return "high", "高氮参考区间"


def nute_band(value: float) -> tuple[str, str]:
    """Map NUtE prediction to low/medium/high potential using trained thresholds."""
    if value <= NUTE_LOW_CUT:
        return "nute_low", "低 NUtE 潜力"
    if value <= NUTE_HIGH_CUT:
        return "nute_mid", "中 NUtE 潜力"
    return "nute_high", "高 NUtE 潜力"


def majority_vote(labels: list[str]) -> tuple[str, int]:
    if not labels:
        return "—", 0
    counts = Counter(labels)
    label, count = counts.most_common(1)[0]
    return label, int(count)


def normalize_scope(value: str | None) -> str:
    value = SCOPE_ALIASES.get(str(value), str(value)) if value is not None else None
    if value in SCOPE_OPTIONS:
        return str(value)
    return "single_image"


def scope_info(scope: str) -> dict[str, str]:
    return SCOPE_OPTIONS[normalize_scope(scope)]


def aggregate_results(results: list[dict[str, object]], scope: str) -> dict[str, object]:
    predictions = np.asarray([float(item["prediction"]) for item in results], dtype=float)
    leaf_labels = [nitrogen_band(float(item["prediction"]))[1] for item in results]
    normalized_scope = normalize_scope(scope)
    info = scope_info(normalized_scope)
    n = int(len(predictions))
    mean = float(np.mean(predictions))
    median = float(np.median(predictions))
    std = float(np.std(predictions, ddof=1)) if n > 1 else 0.0
    min_value = float(np.min(predictions))
    max_value = float(np.max(predictions))
    aggregate_value = median if n >= 3 else mean
    band_class, band_label = nitrogen_band(aggregate_value)
    vote_label, vote_count = majority_vote(leaf_labels)
    method = "中位数稳健聚合" if n >= 3 else ("双图平均" if n == 2 else "单图预测")
    if normalized_scope == "batch_demo" and n > 1:
        consistency = "批量演示只比较本批图片的预测分布，不把不同小区合并为一个样品袋/小区结论。"
    elif n == 1:
        consistency = "单张图片只表示该图像对样品级标签的参考贡献。"
    elif std < 0.05:
        consistency = "多张图片预测较一致，样品袋/小区综合结果相对稳定。"
    elif std < 0.12:
        consistency = "多张图片存在一定波动，建议结合拍摄位置、叶片状态和样品记录判断。"
    else:
        consistency = "多张图片波动较大，建议检查背景、曝光、取样是否属于同一样品袋/小区，必要时分开查看。"
    return {
        "scope": normalized_scope,
        "scope_label": info["label"],
        "scope_short": info["short"],
        "subject": info["subject"],
        "result_title": info["result_title"],
        "n": n,
        "value": aggregate_value,
        "mean": mean,
        "median": median,
        "std": std,
        "min": min_value,
        "max": max_value,
        "range": max_value - min_value,
        "vote_label": vote_label,
        "vote_count": vote_count,
        "confidence_range": max_value - min_value,
        "method": method,
        "band_class": band_class,
        "band_label": band_label,
        "consistency": consistency,
    }


def esc(value: object) -> str:
    return html.escape(fmt(value, digits=3))


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def read_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def dataset_stats() -> dict[str, str]:
    df = read_csv(CSV_PATHS["split_metadata"])
    if df is None or df.empty:
        return {
            "images": "9896",
            "groups": "1259",
            "varieties": "200",
            "target_range": "0.620-2.280",
            "views": "R1/R3/V5/V10",
        }
    target = pd.to_numeric(df.get("target"), errors="coerce")
    return {
        "images": str(len(df)),
        "groups": str(df["group_plot_rep_n"].nunique()) if "group_plot_rep_n" in df else "NA",
        "varieties": str(df["variety"].nunique()) if "variety" in df else "NA",
        "target_range": f"{target.min():.3f}-{target.max():.3f}" if target.notna().any() else "NA",
        "views": " / ".join(sorted(df["view"].astype(str).unique())) if "view" in df else "NA",
    }


def hybrid_metrics() -> dict[str, float]:
    analysis = read_json(CSV_PATHS["calibrated_analysis"])
    if analysis and isinstance(analysis.get("overall"), dict):
        overall = analysis["overall"]
        return {
            "mae": float(overall.get("mae", 0.168)),
            "rmse": float(overall.get("rmse", 0.221)),
            "r2": float(overall.get("r2", 0.207)),
        }
    agg = read_csv(CSV_PATHS["hybrid_aggregate"])
    if agg is not None and not agg.empty:
        mean = agg[agg["stat"].astype(str).str.lower() == "mean"]
        if not mean.empty:
            row = mean.iloc[0]
            return {
                "mae": float(row.get("mae", 0.170)),
                "rmse": float(row.get("rmse", 0.224)),
                "r2": float(row.get("r2", 0.190)),
            }
    return {"mae": 0.168, "rmse": 0.221, "r2": 0.207}


def aggregate_mean_metrics(path: Path, fallback: dict[str, float]) -> dict[str, float]:
    df = read_csv(path)
    if df is None or df.empty:
        return fallback
    mean = df[df["stat"].astype(str).str.lower() == "mean"] if "stat" in df.columns else df.head(1)
    if mean.empty:
        return fallback
    row = mean.iloc[0]
    return {
        "mae": float(row.get("mae", fallback["mae"])),
        "rmse": float(row.get("rmse", fallback["rmse"])),
        "r2": float(row.get("r2", fallback["r2"])),
    }


def global_selection_metrics(path: Path, fallback: dict[str, object]) -> dict[str, object]:
    data = read_json(path)
    if not data or not isinstance(data.get("best_by_validation"), dict):
        return fallback
    best = data["best_by_validation"]
    return {
        "model": str(best.get("model", fallback.get("model", "validation-selected"))),
        "mae": float(best.get("test_mae", fallback["mae"])),
        "rmse": float(best.get("test_rmse", fallback["rmse"])),
        "r2": float(best.get("test_r2", fallback["r2"])),
        "selection_rule": str(data.get("selection_rule", fallback.get("selection_rule", ""))),
    }


def group_regression_metrics(path: Path | None = None) -> dict[str, object] | None:
    data = read_json(path or CSV_PATHS["group_regression"])
    if not data or not isinstance(data.get("best_by_validation"), dict):
        return None
    best = data["best_by_validation"]
    observed = data.get("best_observed_test") if isinstance(data.get("best_observed_test"), dict) else {}
    return {
        "target": data.get("target_column", "Leaf nitrogen concentration"),
        "model": best.get("model", "NA"),
        "mae": float(best.get("test_mae", 0.0)),
        "rmse": float(best.get("test_rmse", 0.0)),
        "r2": float(best.get("test_r2", 0.0)),
        "features": int(data.get("features", 0)),
        "candidate_count": int(data.get("candidate_count", 0)),
        "observed_model": observed.get("model", "NA"),
        "observed_rmse": float(observed.get("test_rmse", 0.0)) if observed else None,
        "observed_r2": float(observed.get("test_r2", 0.0)) if observed else None,
    }


def best_nute_metrics() -> dict[str, object]:
    return global_selection_metrics(
        CSV_PATHS["nute_single_global"],
        {
            "model": "extra_trees",
            "mae": 4.890,
            "rmse": 6.565,
            "r2": 0.188,
            "selection_rule": "single_model_by_mean_validation_rmse_across_folds",
            "view": "V10",
            "plant": "1",
        },
    )


def nute_unseen_variety_metrics() -> dict[str, object] | None:
    data = read_json(CSV_PATHS["nute_unseen_variety"])
    if not data or not isinstance(data.get("main_model_test_summary"), dict):
        return None
    row = data["main_model_test_summary"]
    return {
        "model": str(row.get("model", "extra_trees")),
        "mae": float(row.get("mae_mean", 4.949)),
        "rmse": float(row.get("rmse_mean", 6.371)),
        "r2": float(row.get("r2_mean", 0.170)),
        "pearson": float(row.get("pearson_mean", 0.419)),
        "spearman": float(row.get("spearman_mean", 0.427)),
        "qwk": float(row.get("qwk_mean", 0.321)),
        "level_accuracy": float(row.get("level_accuracy_mean", 0.429)),
        "within_1_accuracy": float(row.get("within_1_accuracy_mean", 0.942)),
        "repeats": int(data.get("n_repeats", row.get("repeats", 10))),
        "varieties": int(data.get("varieties", 200)),
        "max_leakage_overlap": int(data.get("max_leakage_overlap", 0)),
    }


def research_target_table() -> pd.DataFrame:
    leaf = hybrid_metrics()
    nute_single = best_nute_metrics()
    nute_unseen = nute_unseen_variety_metrics() or {
        "model": "extra_trees",
        "mae": 4.949,
        "rmse": 6.371,
        "r2": 0.170,
    }
    totaln_single = global_selection_metrics(
        CSV_PATHS["totaln_single_global"],
        {"model": "hybrid_vote", "mae": 0.634, "rmse": 0.798, "r2": 0.244},
    )
    nute_group_no = group_regression_metrics(CSV_PATHS["group_nute_no_unet"]) or {
        "model": "val_top3_invval_weight",
        "mae": 4.855,
        "rmse": 6.485,
        "r2": 0.197,
    }
    nute_group_unet = group_regression_metrics(CSV_PATHS["group_nute_unet"]) or {
        "model": "val_top3_invval_weight",
        "mae": 4.771,
        "rmse": 6.422,
        "r2": 0.212,
    }
    return pd.DataFrame(
        [
            {
                "target": "Leaf nitrogen concentration",
                "scope": "R3/PL1 单图校准集成",
                "model": "calibrated fold ensemble",
                "mae": leaf["mae"],
                "rmse": leaf["rmse"],
                "r2": leaf["r2"],
            },
            {
                "target": "TotalN",
                "scope": "V10/PL1 单图，6.11 corrected",
                "model": str(totaln_single["model"]),
                "mae": totaln_single["mae"],
                "rmse": totaln_single["rmse"],
                "r2": totaln_single["r2"],
            },
            {
                "target": "NUtE",
                "scope": "V10/PL1 单图，6.11 corrected",
                "model": str(nute_single["model"]),
                "mae": float(nute_single["mae"]),
                "rmse": float(nute_single["rmse"]),
                "r2": float(nute_single["r2"]),
            },
            {
                "target": "NUtE",
                "scope": "V10/PL1 单图，未见品种留出",
                "model": str(nute_unseen["model"]),
                "mae": float(nute_unseen["mae"]),
                "rmse": float(nute_unseen["rmse"]),
                "r2": float(nute_unseen["r2"]),
            },
            {
                "target": "NUtE",
                "scope": "组级多图，无 U-Net",
                "model": str(nute_group_no["model"]),
                "mae": float(nute_group_no["mae"]),
                "rmse": float(nute_group_no["rmse"]),
                "r2": float(nute_group_no["r2"]),
            },
            {
                "target": "NUtE",
                "scope": "组级多图，加入 U-Net",
                "model": str(nute_group_unet["model"]),
                "mae": float(nute_group_unet["mae"]),
                "rmse": float(nute_group_unet["rmse"]),
                "r2": float(nute_group_unet["r2"]),
            },
        ]
    )


def collect_cnn_summaries(root: Path = Path("outputs/cnn")) -> pd.DataFrame | None:
    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("run_summary.json")):
        data = read_json(path)
        if not data:
            continue
        rows.append(
            {
                "experiment": path.parent.name,
                "model": data.get("model"),
                "image_mode": data.get("image_mode"),
                "image_size": data.get("image_size"),
                "best_epoch": data.get("best_epoch"),
                "mae": data.get("best_test_mae"),
                "rmse": data.get("best_test_rmse"),
                "r2": data.get("best_test_r2"),
            }
        )
    return pd.DataFrame(rows) if rows else None


def html_table(
    df: pd.DataFrame | None,
    columns: list[str],
    *,
    max_rows: int = 8,
    sort_by: str | None = None,
) -> str:
    if df is None or df.empty:
        return '<div class="notice error">没有找到对应结果文件。</div>'
    data = df.copy()
    keep = [col for col in columns if col in data.columns]
    if not keep:
        return '<div class="notice error">结果文件存在，但没有可展示的列。</div>'
    if sort_by and sort_by in data.columns:
        data[sort_by] = pd.to_numeric(data[sort_by], errors="coerce")
        data = data.sort_values(sort_by)
    data = data[keep].head(max_rows)
    headers = "".join(f"<th>{html.escape(COLUMN_LABELS.get(col, col))}</th>" for col in keep)
    rows = []
    for _, row in data.iterrows():
        cells = []
        for col in keep:
            value = row[col]
            numeric = isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value)
            cls = ' class="num"' if numeric else ""
            cells.append(f"<td{cls}>{esc(value)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def nute_evidence_cards() -> str:
    return "".join(
        f"""
        <div class="reason-card">
          <b>{html.escape(title)}</b>
          <div class="metric-mini">{html.escape(value)}</div>
          <div class="muted">{html.escape(note)}</div>
        </div>
        """
        for title, value, note in NUTE_EVIDENCE
    )


def nute_evidence_chain() -> str:
    steps = []
    for index, (title, value, note) in enumerate(NUTE_EVIDENCE, start=1):
        steps.append(
            f"""
        <div class="evidence-step">
          <span class="evidence-index">{index}</span>
          <b>{html.escape(title)}</b>
          <strong>{html.escape(value)}</strong>
          <div class="muted">{html.escape(note)}</div>
        </div>
            """
        )
    return '<div class="evidence-chain">' + "".join(steps) + "</div>"


def demo_process_bar() -> str:
    steps = [
        ("图片读取", "单图或同一样品袋/小区多图"),
        ("叶片 mask", "黑底叶片前景分割"),
        ("701 维特征", "颜色、指数、纹理、形态"),
        ("双线输出", "Leaf N 参考 + NUtE 初筛"),
    ]
    return (
        '<div class="process-bar" aria-label="图片预测流程">'
        + "".join(
            f"""
        <div class="process-step">
          <span>✓</span>
          <b>{html.escape(title)}</b>
          <small>{html.escape(note)}</small>
        </div>
            """
            for title, note in steps
        )
        + "</div>"
    )


def sample_workflow_bar() -> str:
    steps = [
        ("田间小区取 2 株", "选择长势相近植株"),
        ("两株分别拍照", "图像为单株/叶片水平"),
        ("合并称重与制样", "进入同一样品袋流程"),
        ("杜马斯仪器测氮", "获得样品氮浓度"),
        ("整理 Excel 表型", "Yield / TotalN / NUtE"),
        ("匹配样品级标签", "plot_id、rep、nitrogen 对应"),
        ("输出初筛参考", "样品袋/小区级 high/low"),
    ]
    return (
        '<div class="sample-flow" aria-label="真实采样与标签来源流程">'
        + "".join(
            f"""
        <div class="sample-flow-step">
          <b>{html.escape(title)}</b>
          <small>{html.escape(note)}</small>
        </div>
            """
            for title, note in steps
        )
        + "</div>"
    )


def model_lanes_html() -> str:
    return """
<div class="model-lanes">
  <div class="model-lane">
    <b>叶片氮浓度模型：calibrated_fold_ensemble</b>
    <div class="muted">应用线，用于田间快速氮素诊断原型；输出连续氮浓度参考值和低/中/高参考区间。</div>
  </div>
  <div class="model-lane">
    <b>NUtE 模型：corrected 6.11 V10/PL1 extra_trees</b>
    <div class="muted">科研筛查线，用于判断样品袋/小区级高低氮利用效率潜力；不包装成精确 NUtE 实验室测量。</div>
  </div>
</div>
"""


def nute_gauge_html(value: float, label: str) -> str:
    # Keep the gauge range broad enough that ordinary corrected 6.11 scores do not pin at the edges.
    position = max(0.0, min(100.0, (float(value) - 25.0) / 25.0 * 100.0))
    return f"""
<div class="nute-dashboard">
  <div class="nute-gauge" style="--nute-pos: {position:.1f}%">
    <div class="gauge-score">
      <div>
        <span>NUtE reference score</span>
        <strong>{float(value):.2f}</strong>
      </div>
      <span>{html.escape(label)}</span>
    </div>
    <div class="gauge-track" aria-hidden="true"><div class="gauge-pointer"></div></div>
    <div class="gauge-labels">
      <span>低 ≤ {NUTE_LOW_CUT:.1f}</span>
      <span>中 ≤ {NUTE_HIGH_CUT:.1f}</span>
      <span>高 &gt; {NUTE_HIGH_CUT:.1f}</span>
    </div>
  </div>
  <div class="notice research-note">
    这个分数用于排序和高/低潜力筛查。corrected 6.11 下连续回归 R² 0.188，
    因此它适合作为样品袋/小区级材料初筛参考，不适合作为单株 NUtE 的精确数值结论。
  </div>
</div>
"""


def sample_leaf_visual() -> str:
    candidates: list[Path] = []
    df = read_csv(CSV_PATHS["split_metadata"])
    if df is not None and "image_path" in df.columns:
        for raw in df["image_path"].dropna().astype(str).head(80):
            candidates.append(Path(raw))
    sample_dir = Path("sample_images")
    if sample_dir.exists():
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
            candidates.extend(sorted(sample_dir.glob(pattern))[:8])
    for image_path in candidates:
        if image_path.exists():
            try:
                original_uri, overlay_uri = mask_overlay_data_uri(image_path)
            except Exception:
                break
            return f"""
<div class="hero-visual">
  <div class="visual-comparison">
    <div class="image-frame">
      <label>标准化叶片原图</label>
      <img src="{original_uri}" alt="标准化黑色背景玉米叶片原图" loading="eager" decoding="async">
    </div>
    <div class="image-frame">
      <label>叶片 mask 与增强显示</label>
      <img src="{overlay_uri}" alt="叶片 mask 提取结果" loading="eager" decoding="async">
    </div>
  </div>
  <div class="visual-flow">
    <span>image</span><span>mask</span><span>features</span><span>AI screening</span>
  </div>
  <div class="visual-caption">
    demo 只对这类标准化叶片图像负责；田间杂乱背景、整株冠层照片需要另做分割和采样流程。
  </div>
</div>
"""
    return """
<div class="hero-visual">
  <div class="notice error">未找到可预览的样例图片，但上传预测功能仍可使用。</div>
</div>
"""


def nav(active: str) -> str:
    items = [
        ("overview", "/", "项目总览"),
        ("predict", "/predict", "图片预测"),
        ("experiments", "/experiments", "实验结果"),
        ("methods", "/methods", "方法解释"),
        ("files", "/files", "代码文件"),
    ]
    links = []
    for key, href, label in items:
        cls = "active" if key == active else ""
        links.append(f'<a class="{cls}" href="{href}">{label}</a>')
    return '<nav class="nav">' + "".join(links) + "</nav>"


def page_shell(active: str, content: str) -> bytes:
    metrics = hybrid_metrics()
    nute_metrics = best_nute_metrics()
    nute_status = f'<br>NUtE R² {nute_metrics["r2"]:.3f} / high-low 0.687' if nute_metrics else ""
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{APP_TITLE}</title>
  <style>{STYLE}</style>
</head>
<body>
  <a class="skip-link" href="#content">跳到主要内容</a>
  <main id="content" class="shell">
    <header class="topbar">
      <div>
        <h1>{APP_TITLE}</h1>
        <div class="subtitle">
          用标准化玉米叶片 RGB 图片评估叶片氮浓度、TotalN 与 NUtE；当前科研主线是样品袋/小区级 NUtE 高/低潜力筛查。
        </div>
        {nav(active)}
      </div>
      <div class="top-actions">
        <div class="status-pill">叶氮 RMSE {metrics["rmse"]:.3f}<br>叶氮 R² {metrics["r2"]:.3f}{nute_status}</div>
        <details class="integrity-badge">
          <summary>6.11 corrected</summary>
          <div>
            <ul>
              <li>demo 只展示 corrected 6.11 正式口径。</li>
              <li>正式结果使用 corrected 6.11 标签。</li>
              <li>模型选择采用 validation-selected 规则。</li>
              <li>fixed group split 泄漏检查为 0。</li>
            </ul>
          </div>
        </details>
      </div>
    </header>
    {content}
    <div class="footer-note">
      本应用读取本地模型和实验结果文件，定位为课程项目展示与研究原型，不替代实验室化学测定。
    </div>
  </main>
</body>
</html>"""
    return doc.encode("utf-8")


def upload_form(compact: bool = False) -> str:
    title = "" if compact else '<h2 class="section-title">上传图片预测</h2>'
    help_text = (
        "支持单张叶片图像预测，也支持同一样品袋/同一小区多张图像的综合初筛判断。"
    )
    scope_radios = "".join(
        f"""
      <label class="scope-option">
        <input type="radio" name="sample_scope" value="{key}" {"checked" if key == "single_image" else ""}>
        <span>{html.escape(option["label"])}<small>{html.escape(option["description"])}</small></span>
      </label>
        """
        for key, option in SCOPE_OPTIONS.items()
    )
    return f"""
<form method="post" action="/predict" enctype="multipart/form-data">
  {title}
  <div class="upload-zone">
    <div>
      <label>采样对象</label>
      <div class="scope-grid">{scope_radios}</div>
      <label for="images">选择玉米叶片图片</label>
      <input id="images" name="images" type="file" accept="image/*" multiple required>
      <div class="muted">{help_text}</div>
      <div class="notice research-note">
        实际采样中，每个小区选取两株长势相近植株分别拍照，后续合并称重、制样并测定氮浓度；
        因此本工具输出的是样品袋/小区级 NUtE 潜力参考，而不是单株精确测量。
      </div>
      <div class="notice upload-warning">
        当前 mask 提取按黑色背景图片设计。非黑色背景或杂乱背景可能导致叶片区域识别错误，预测值会明显不稳定。
      </div>
    </div>
    <button type="submit">开始预测</button>
  </div>
</form>
"""


def overview_page() -> bytes:
    stats = dataset_stats()
    metrics = hybrid_metrics()
    group_metrics = group_regression_metrics()
    nute_metrics = best_nute_metrics()
    nute_unseen = nute_unseen_variety_metrics()
    nute_group_unet = group_regression_metrics(CSV_PATHS["group_nute_unet"])
    hero_visual = sample_leaf_visual()
    cards = [
        ("有效图片", stats["images"], "R1/R3/V5/V10 与 PL1/PL2 标准化叶片图"),
        ("生物学分组", stats["groups"], "按 plot + rep + nitrogen 做无泄漏划分"),
        ("品种数量", stats["varieties"], "覆盖约 200 个玉米品种"),
        ("high/low", "0.687", "corrected 6.11 fixed group split"),
        ("高低两端", "0.742-0.744", "去掉中间模糊样本后的初筛水平"),
    ]
    metrics_html = "".join(
        f'<div class="metric"><span>{label}</span><b>{value}</b><span>{note}</span></div>'
        for label, value, note in cards
    )
    content = f"""
<section class="hero">
  <div>
    <span class="hero-kicker">6.11 corrected · validation-selected</span>
    <h2 class="hero-title">基于标准化玉米叶片图像的 NUtE 高/低潜力筛查</h2>
    <p class="hero-claim">
      当前结果不能替代实验室测定，但能证明叶片 RGB 表型中存在 NUtE 相关排序信号；
      因此最稳的展示方式是做样品袋/小区级高低氮利用效率材料初筛。
    </p>
    <div class="hero-actions">
      <a class="action-link" href="/predict">进入上传预测</a>
      <a class="action-link secondary" href="/experiments">查看实验结果</a>
    </div>
  </div>
  {hero_visual}
</section>
<section class="metrics">{metrics_html}</section>
<section class="layout">
  <div>
    <section class="panel">
      <h2 class="section-title">快速预测入口</h2>
      {demo_process_bar()}
      {upload_form(compact=True)}
      <h3>真实采样与标签来源</h3>
      {sample_workflow_bar()}
      {model_lanes_html()}
    </section>
    <section class="panel">
      <h2 class="section-title">项目主线</h2>
      <div class="workflow">
        <div class="step"><strong>1. 叶氮浓度</strong><div class="muted">应用线：用于田间快速氮素诊断原型，当前校准五折 RMSE {metrics["rmse"]:.3f}、R² {metrics["r2"]:.3f}。</div></div>
        <div class="step"><strong>2. NUtE</strong><div class="muted">科研主线：连续回归 R² {nute_metrics["r2"]:.3f}，不强调精确值，转化为高/低潜力筛查。</div></div>
        <div class="step"><strong>3. TotalN</strong><div class="muted">对照线：受整株生物量影响更大，单张叶片图难以完整代表整株吸氮量。</div></div>
        <div class="step"><strong>4. 深度特征排查</strong><div class="muted">TinyCNN 和 ResNet18 embedding 未稳定超过 hand_701，当前不把 CNN 作为主卖点。</div></div>
      </div>
    </section>
    <section class="panel">
      <h2 class="section-title">NUtE 高/低筛查可信度证据</h2>
      <div class="notice">
        当前 demo 不把 NUtE 连续值当作精确测量，而是用连续排序信号、二分类结果、真实分布差异和深度特征负结果共同支撑“高/低潜力初筛”。
      </div>
      {nute_evidence_chain()}
    </section>
  </div>
  <aside class="panel">
    <h2 class="section-title">当前结论</h2>
      <div class="notice">
        单图上传 demo 同时输出叶片氮浓度和 NUtE 高/低潜力等级：叶片氮浓度适合做田间快速诊断原型；
      NUtE 适合支撑“图像表型能否反映样品袋/小区级氮利用效率，并用于高低材料初筛”的科研问题。
    </div>
    <table>
      <tr><th>模型</th><td>R3 / PL1 / calibrated fold ensemble</td></tr>
      <tr><th>五折 MAE</th><td>{metrics["mae"]:.3f}</td></tr>
      <tr><th>五折 RMSE</th><td>{metrics["rmse"]:.3f}</td></tr>
      <tr><th>五折 R²</th><td>{metrics["r2"]:.3f}</td></tr>
    </table>
    {
      f'''<div class="notice">
        多图组级回归优化后，严格 validation-selected 结果为 RMSE {group_metrics["rmse"]:.3f}、R² {group_metrics["r2"]:.3f}。
        它需要同一样品袋/同一小区的多张图像，更适合作为科研分析结果，不直接替代单图上传模型。
      </div>''' if group_metrics else ""
    }
    {
      f'''<div class="notice">
        NUtE 单图已按 6.11 修正标签重跑，采用 V10/PL1 增强 701 维特征 + 全局验证选择 {html.escape(str(nute_metrics["model"]))}，
        RMSE {nute_metrics["rmse"]:.3f}、R² {nute_metrics["r2"]:.3f}。
        这条线更贴近“叶片图像是否能反映氮高效利用材料”的科研问题，但当前只能说弱到中等连续排序信号；正式展示应转化为高/低潜力筛查。
      </div>''' if nute_metrics else ""
    }
    {
      f'''<div class="notice">
        严格未见品种检查中，测试品种完全不进入训练集，{nute_unseen["repeats"]} 次重复平均 RMSE {nute_unseen["rmse"]:.3f}、
        R² {nute_unseen["r2"]:.3f}、Pearson {nute_unseen["pearson"]:.3f}，泄漏重叠数 {nute_unseen["max_leakage_overlap"]}。
        这说明新材料泛化更难，当前是弱到中等的可迁移图像表型信号。
      </div>''' if nute_unseen else ""
    }
    {
      f'''<div class="notice">
        组级 + U-Net 路线保留为对照，严格结果为 RMSE {nute_group_unet["rmse"]:.3f}、R² {nute_group_unet["r2"]:.3f}。
        它说明之前的 U-Net 特征有价值，但当前单图主结果暂时不是靠 U-Net 取得的。
      </div>''' if nute_group_unet else ""
    }
  </aside>
</section>
"""
    return page_shell("overview", content)


def image_preview_data_uri(image_path: Path) -> str:
    bgr = imread_any(image_path)
    return image_to_data_uri(bgr)


def make_mask_stats(image_path: Path) -> dict[str, float]:
    bgr = imread_any(image_path)
    mask = make_leaf_mask(bgr)
    h, w = mask.shape[:2]
    area = float((mask > 0).sum())
    return {
        "mask_area_px": area,
        "mask_ratio": area / float(max(h * w, 1)),
    }


def save_upload(data: bytes, filename: str, upload_dir: Path) -> Path:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        suffix = ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=upload_dir) as f:
        f.write(data)
        return Path(f.name)


def normalize_upload_filename(filename: str, index: int) -> str:
    name = Path(filename).name.strip() or f"uploaded_{index:02d}.jpg"
    suffix = Path(name).suffix.lower()
    valid_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if suffix in valid_suffixes and Path(name).stem:
        return name
    bare_ext = name.lower().lstrip(".")
    if bare_ext in {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}:
        return f"uploaded_{index:02d}.{bare_ext}"
    return f"uploaded_{index:02d}.jpg"


def result_page(
    results: list[dict[str, object]],
    csv_path: Path | None = None,
    sample_scope: str = "single_image",
) -> bytes:
    first = results[0]
    original_uri, overlay_uri = mask_overlay_data_uri(Path(first["path"]))
    aggregate = aggregate_results(results, sample_scope)
    score = float(aggregate["value"])
    band_class = str(aggregate["band_class"])
    band_label = str(aggregate["band_label"])
    nute_values = np.asarray(
        [
            float(item["nute_prediction"])
            for item in results
            if item.get("nute_prediction") is not None
        ],
        dtype=float,
    )
    nute_labels = [
        str(item["nute_label"])
        for item in results
        if item.get("nute_prediction") is not None and item.get("nute_label")
    ]
    has_nute = bool(len(nute_values))
    nute_aggregate = None
    if has_nute:
        nute_value = float(np.median(nute_values)) if len(nute_values) >= 3 else float(np.mean(nute_values))
        nute_class, nute_label = nute_band(nute_value)
        nute_vote_label, nute_vote_count = majority_vote(nute_labels)
        if aggregate["scope"] == "batch_demo":
            nute_suggestion = "批量演示模式仅用于逐图查看，不建议把不同小区合并为一个样品级结论。"
        elif nute_label.startswith("高"):
            nute_suggestion = "可作为高 NUtE 潜力样品袋/小区的优先复核对象。"
        elif nute_label.startswith("低"):
            nute_suggestion = "可作为低 NUtE 潜力样品袋/小区的重点关注对象。"
        else:
            nute_suggestion = "处于中间区间，建议结合更多图像或实验室表型复核。"
        nute_aggregate = {
            "value": nute_value,
            "label": nute_label,
            "class": nute_class,
            "mean": float(np.mean(nute_values)),
            "median": float(np.median(nute_values)),
            "std": float(np.std(nute_values, ddof=1)) if len(nute_values) > 1 else 0.0,
            "min": float(np.min(nute_values)),
            "max": float(np.max(nute_values)),
            "range": float(np.max(nute_values) - np.min(nute_values)),
            "vote_label": nute_vote_label,
            "vote_count": nute_vote_count,
            "suggestion": nute_suggestion,
        }
    feature_rows = "".join(
        f"<tr><td>{html.escape(display_feature_name(name))}</td><td class='num'>{value:.5f}</td></tr>"
        for name, value in first["feature_preview"]
    )
    if not feature_rows:
        feature_rows = "<tr><td colspan='2'>暂无特征预览</td></tr>"

    rows = []
    processed_cards = []
    for item in results:
        image_score = float(item["prediction"])
        _, image_band = nitrogen_band(image_score)
        delta = image_score - score
        item_original_uri, item_overlay_uri = mask_overlay_data_uri(Path(str(item["path"])))
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item['filename']))}</td>"
            f"<td class='num'>{image_score:.3f}</td>"
            f"<td>{html.escape(image_band)}</td>"
            f"<td class='num'>{delta:+.3f}</td>"
            f"<td>{html.escape(display_target_name(str(item['target_column'])))}</td>"
            f"<td>{html.escape(str(item['model']))}</td>"
            f"<td class='num'>{float(item['mask_ratio']) * 100:.1f}%</td>"
            "</tr>"
        )
        processed_cards.append(
            f"""
    <article class="processed-card">
      <div class="processed-head">
        <strong>{html.escape(str(item["filename"]))}</strong>
        <span>{html.escape(image_band)}</span>
      </div>
      <div class="processed-images">
        <div><label>原图</label><img src="{item_original_uri}" alt="上传原图"></div>
        <div><label>叶片 mask</label><img src="{item_overlay_uri}" alt="叶片 mask"></div>
      </div>
      <div class="processed-meta">
        <div><span>单图预测</span><b>{image_score:.3f}</b></div>
        <div><span>相对综合值</span><b>{delta:+.3f}</b></div>
        <div><span>mask 占比</span><b>{float(item["mask_ratio"]) * 100:.1f}%</b></div>
        <div><span>等级</span><b>{html.escape(image_band)}</b></div>
        {f'<div><span>NUtE 潜力</span><b>{html.escape(str(item["nute_label"]))}</b></div>' if item.get("nute_label") else ""}
      </div>
    </article>
            """
        )
    csv_note = ""
    if csv_path is not None:
        download_href = f"/download?file={html.escape(csv_path.name)}"
        csv_note = (
            '<div class="notice download-row">'
            f'<span>批量结果已保存：{html.escape(str(csv_path))}</span>'
            f'<a class="download-link" href="{download_href}">下载 CSV</a>'
            "</div>"
        )
    if aggregate["scope"] == "batch_demo":
        scope_note = (
            "当前为多个小区批量演示：系统逐张给出图像级结果，页面汇总只用于浏览本批图片，"
            "不代表这些图片属于同一样品袋或同一小区。"
        )
        nute_scope_note = "批量演示结果仅用于逐图查看，不把不同小区合并为一个样品级 NUtE 结论。"
        image_level_note = "每张上传图片都会单独生成叶片 mask、Leaf N 预测和 NUtE 潜力参考；批量模式仅用于逐图浏览和演示。"
    elif aggregate["scope"] == "sample_bag":
        scope_note = (
            "当前按“同一样品袋/同一小区多图”解释：多图综合结果表示该样品袋/小区的参考水平，"
            "不代表每一株植株的精确 NUtE 测量。"
        )
        nute_scope_note = "多图综合结果表示同一样品袋/同一小区的 NUtE 潜力参考，不代表每一株植株的精确 NUtE 测量。"
        image_level_note = "每张上传图片都会单独生成叶片 mask、Leaf N 预测和 NUtE 潜力参考；上方样品袋/小区级结果由这些单图结果综合得到。"
    else:
        scope_note = (
            "当前按“单张图像”解释：单图预测只表示这张标准化叶片图像对样品级标签的参考贡献。"
        )
        nute_scope_note = "单张图像结果只表示该叶片图像对样品级 NUtE 标签的参考贡献，不代表单株精确测量。"
        image_level_note = "该图片会单独生成叶片 mask、Leaf N 预测和 NUtE 潜力参考；如后续上传同一样品袋/小区多图，可再查看综合判断。"
    if aggregate["scope"] == "single_image":
        model_note = (
            "本页使用单图模型给出该图像的参考贡献；NUtE 标签来自样品袋/小区级表型测定，"
            "如有同一样品袋/同一小区多张图像，建议以多图综合判断为主。"
        )
    elif aggregate["scope"] == "batch_demo":
        model_note = (
            "本页使用单图模型逐张预测后做批量汇总；NUtE 标签来自样品袋/小区级表型测定，"
            "不同小区图片不应被合并解释为一个样品结论。"
        )
    else:
        model_note = (
            "本页使用单图模型逐张预测后做聚合展示；NUtE 标签来自样品袋/小区级表型测定，"
            "因此最终解释建议以同一样品袋/小区多图综合判断为主。"
        )
    content = f"""
<section class="panel">
  <h2 class="section-title">本次图片处理流程</h2>
  {demo_process_bar()}
  {sample_workflow_bar()}
  {model_lanes_html()}
</section>
<section class="panel">
  <div class="result-grid">
    <div>
      <h2 class="section-title">{html.escape(str(aggregate["result_title"]))}</h2>
      <div class="score-box {band_class}">
        <div class="muted">{html.escape(str(aggregate["scope_label"]))}，共 {aggregate["n"]} 张图片</div>
        <div class="score">{score:.3f}</div>
        <div class="muted">{html.escape(display_target_name(str(first["target_column"])))}，单位与表型 Excel 保持一致</div>
        <div class="range-badge">{band_label}</div>
      </div>
      <div class="summary-grid">
        <div class="summary-tile"><span>综合方式</span><b>{html.escape(str(aggregate["method"]))}</b></div>
        <div class="summary-tile"><span>mean score</span><b>{float(aggregate["mean"]):.3f}</b></div>
        <div class="summary-tile"><span>median score</span><b>{float(aggregate["median"]):.3f}</b></div>
        <div class="summary-tile"><span>majority vote</span><b>{html.escape(str(aggregate["vote_label"]))}</b></div>
        <div class="summary-tile"><span>confidence range</span><b>{float(aggregate["confidence_range"]):.3f}</b></div>
      </div>
      <table>
        <tr><th>使用模型</th><td>{html.escape(str(first["model"]))}</td></tr>
        <tr><th>特征集合</th><td>{html.escape(display_feature_set(str(first["feature_set"])))}</td></tr>
        <tr><th>采样对象</th><td>{html.escape(str(aggregate["scope_label"]))}</td></tr>
        <tr><th>等级参考</th><td>{band_label}（按叶氮三分位阈值近似划分）</td></tr>
        <tr><th>参考精度</th><td>校准五折集成 RMSE 0.221，R² 0.207</td></tr>
      </table>
      <div class="notice">{html.escape(scope_note)} {html.escape(str(aggregate["consistency"]))}</div>
      <div class="muted">{html.escape(model_note)} 等级参考不能替代实验室检测。</div>
    </div>
    <div class="preview-grid">
      <div><label>代表原图</label><img src="{original_uri}" alt="代表原图"></div>
      <div><label>代表 mask</label><img src="{overlay_uri}" alt="代表 mask"></div>
    </div>
  </div>
</section>
{
    f'''<section class="panel">
  <h2 class="section-title">NUtE 高/低潜力筛查（科研原型）</h2>
  <div class="notice">
    本模块把 NUtE 参考分数映射为低/中/高潜力等级。
    {html.escape(nute_scope_note)}
    corrected 6.11 下连续回归只能提供排序证据，因此更适合做材料氮高效 vs 氮低效的初筛。
    当前基于标准化黑色背景叶片图像，结论不适用于田间整株冠层。
  </div>
  {nute_gauge_html(float(nute_aggregate["value"]), str(nute_aggregate["label"]))}
  <div class="summary-grid">
    <div class="summary-tile"><span>综合方式</span><b>{html.escape(str(aggregate["method"]))}</b></div>
    <div class="summary-tile"><span>mean score</span><b>{nute_aggregate["mean"]:.2f}</b></div>
    <div class="summary-tile"><span>median score</span><b>{nute_aggregate["median"]:.2f}</b></div>
    <div class="summary-tile"><span>majority vote</span><b>{html.escape(str(nute_aggregate["vote_label"]))}</b></div>
    <div class="summary-tile"><span>confidence range</span><b>{nute_aggregate["range"]:.2f}</b></div>
  </div>
  <div class="notice research-note">{html.escape(str(nute_aggregate["suggestion"]))}</div>
  <table>
    <thead><tr><th>文件名</th><th>NUtE 参考分数</th><th>潜力等级</th></tr></thead>
    <tbody>{"".join(
        "<tr><td>" + html.escape(str(item["filename"])) + "</td><td class='num'>" + format(float(item["nute_prediction"]), ".2f") + "</td><td>" + html.escape(str(item.get("nute_label", "—"))) + "</td></tr>"
        for item in results if item.get("nute_prediction") is not None
    )}</tbody>
  </table>
  <h3>模型可信度证据</h3>
  {nute_evidence_chain()}
</section>''' if has_nute else ""
}
<section class="panel">
  <h2 class="section-title">图像级结果：逐张显示原图、mask 和单图输出</h2>
  <div class="muted">{html.escape(image_level_note)}</div>
  <div class="processed-grid">{''.join(processed_cards)}</div>
</section>
<section class="panel">
  <h2 class="section-title">本次上传结果</h2>
  <table>
    <thead><tr><th>文件名</th><th>预测氮浓度</th><th>单图等级</th><th>相对综合值</th><th>目标变量</th><th>模型</th><th>mask 占比</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  {csv_note}
</section>
<section class="panel">
  <h2 class="section-title">首张图片特征预览</h2>
  <table>{feature_rows}</table>
</section>
"""
    return page_shell("predict", content)


def predict_page(message: str = "") -> bytes:
    msg = f'<section class="panel"><div class="notice error">{html.escape(message)}</div></section>' if message else ""
    content = f"""
{msg}
<section class="panel">
  <h2 class="section-title">上传前先确认采样含义</h2>
  {demo_process_bar()}
  {upload_form(compact=False)}
  {model_lanes_html()}
</section>
<section class="panel">
  <h2 class="section-title">真实实验流程：图像来自单株/叶片，标签来自样品袋/小区</h2>
  {sample_workflow_bar()}
  <div class="notice research-note">
    本项目使用的 6.11 corrected 表型表包括 plot_id、variety、rep、nitrogen、Yield、TotalN 和 NUtE。
    NUtE 由 Yield / TotalN 计算得到。模型学习的是图像特征与样品级 NUtE 标签之间的关系。
  </div>
</section>
<section class="panel">
  <h2 class="section-title">预测说明</h2>
  <div class="two-col">
    <div class="muted">
      上传后系统会先生成叶片前景 mask，再提取颜色、植被指数、形态、纹理、黄化比例等特征。
      多图上传时会逐张预测；若这些图像来自同一样品袋/同一小区，系统会给出样品袋/小区级综合参考。
    </div>
    <div class="notice">
      多个小区批量演示模式只用于逐图查看，不把不同小区合并成一个样品级结论。
      建议一次批量上传不超过 {UPLOAD_LIMIT} 张图片，黑色背景和稳定曝光最接近训练数据。
    </div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">NUtE 输出怎么读</h2>
  <div class="notice research-note">
    NUtE 只作为高/低潜力筛查原型展示：低 ≤ {NUTE_LOW_CUT:.1f}，中 ≤ {NUTE_HIGH_CUT:.1f}，高 &gt; {NUTE_HIGH_CUT:.1f}。
    使用时建议强调“存在排序信号，可以辅助筛查”，不要把它解释为单株或单图的精确氮利用效率测量。
  </div>
</section>
"""
    return page_shell("predict", content)


def experiments_page() -> bytes:
    current = hybrid_metrics()
    group_metrics = group_regression_metrics()
    target_table = research_target_table()
    nute_view_scan = read_csv(CSV_PATHS["nute_view_scan"])
    nute_unseen = nute_unseen_variety_metrics()
    nute_group_no = group_regression_metrics(CSV_PATHS["group_nute_no_unet"])
    nute_group_unet = group_regression_metrics(CSV_PATHS["group_nute_unet"])
    view = read_csv(CSV_PATHS["view_summary"])
    ablation = read_csv(CSV_PATHS["ablation_summary"])
    variety = read_csv(CSV_PATHS["variety_summary"])
    fold = read_csv(CSV_PATHS["hybrid_fold"])
    aggregate = read_csv(CSV_PATHS["hybrid_aggregate"])
    nitrogen = read_csv(CSV_PATHS["nitrogen_metrics"])
    split = read_csv(CSV_PATHS["split_summary"])
    cnn = collect_cnn_summaries()

    figures = []
    for name, label in REPORT_FIGURES.items():
        path = Path("reports") / name
        if path.exists():
            figures.append(
                f'<div><div class="figure-label">{html.escape(label)}<span class="muted">{html.escape(name)}</span></div>'
                f'<img src="/asset?name={html.escape(name)}" alt="{html.escape(label)}"></div>'
            )
    figure_html = "".join(figures) if figures else '<div class="notice error">没有找到报告图片。</div>'
    content = f"""
<section class="panel">
  <h2 class="section-title">叶氮浓度应用线</h2>
  <table>
    <tr><th>模型</th><td>R3 / PL1 / calibrated fold ensemble</td></tr>
    <tr><th>MAE</th><td>{current["mae"]:.3f}</td></tr>
    <tr><th>RMSE</th><td>{current["rmse"]:.3f}</td></tr>
    <tr><th>R²</th><td>{current["r2"]:.3f}</td></tr>
  </table>
  <div class="muted">该结果用于 demo 的叶片氮浓度应用线，适合做趋势诊断原型；不是当前科研问题的唯一主线。</div>
</section>
<section class="panel">
  <h2 class="section-title">科研主线：NUtE 高/低潜力筛查</h2>
  <div class="notice">
    建议把核心问题表述为：标准化玉米叶片 RGB 图像能否反映 NUtE 相关表型信号，并用于高/低氮利用效率材料初筛？
    叶片氮浓度保留为应用诊断线，TotalN 作为对照线；不把当前 NUtE 连续值说成精确实验室替代测量。
  </div>
  {html_table(target_table, ["target", "scope", "model", "mae", "rmse", "r2"], max_rows=7)}
  <div class="muted">
    表中 NUtE 单图主结果采用 6.11 corrected 标签、V10/PL1 增强 701 维特征和跨五折统一验证集选择的 extra_trees；
    未见品种留出是更严格的泛化压力测试，不能直接和固定五折主结果混为同一评估设置；
    组级结果采用严格 validation-selected 数字。
    best-observed-test 只用于判断后续优化空间，不作为正式主结果。
  </div>
  <table>
    <thead><tr><th>任务定义</th><th>正式结果</th><th>推荐解读</th></tr></thead>
    <tbody>
      <tr><td>全样本 high/low</td><td>accuracy 0.687</td><td>用于稳健主结果，不宣称稳定 0.8。</td></tr>
      <tr><td>去掉中间模糊样本</td><td>accuracy 0.742-0.744</td><td>更接近育种/材料高低两端初筛场景。</td></tr>
      <tr><td>回归分数切 high/low</td><td>accuracy 0.677 / AUC 0.739</td><td>证明不是只靠分类标签硬切。</td></tr>
    </tbody>
  </table>
  <h3>模型可信度证据</h3>
  {nute_evidence_chain()}
  {
    f'''<div class="notice">
      未见品种泛化检查：{nute_unseen["varieties"]} 个品种，{nute_unseen["repeats"]} 次重复，每次约 20% 品种完全留作测试。
      主模型平均 R² {nute_unseen["r2"]:.3f}、RMSE {nute_unseen["rmse"]:.3f}、Pearson {nute_unseen["pearson"]:.3f}、
      QWK {nute_unseen["qwk"]:.3f}，最大泄漏重叠 {nute_unseen["max_leakage_overlap"]}。
    </div>''' if nute_unseen else ""
  }
  {
    f'''<div class="notice">
      U-Net 对 NUtE 组级回归有正向增益：R² 从 {nute_group_no["r2"]:.3f} 提高到 {nute_group_unet["r2"]:.3f}，
      RMSE 从 {nute_group_no["rmse"]:.3f} 降到 {nute_group_unet["rmse"]:.3f}。
    </div>''' if nute_group_no and nute_group_unet else ""
  }
  <div class="notice">
    深度学习路线已做小规模排查：早期 TinyCNN 没有超过手工特征；ResNet18 ImageNet 预训练 embedding probe 中，
    deep_embedding_only 明显弱于 hand_701，hand_701_plus_deep_embedding 也没有稳定提升 R²、Spearman 或 AUC。
    因此当前主线继续使用手工特征 + 稳健机器学习模型。
  </div>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>历史视角/植株位点筛查（pre-6.11，仅作路径说明）</summary>
    <div>
      {html_table(nute_view_scan, ["experiment", "mae", "rmse", "r2"], max_rows=8)}
      <div class="muted">
        这张表使用普通 106 维特征快速筛查。V10/PL1 和 R3/PL1 最接近；
        该视角筛查来自旧标签下的历史结果；6.11 修正后，V10/PL1 corrected 单图主结果为 R² 0.188。
      </div>
    </div>
  </details>
</section>
{
  f'''<section class="panel">
    <h2 class="section-title">组级多图回归优化</h2>
    <table>
      <tr><th>输入</th><td>同一 group 的 R1/R3/V5/V10 与 PL1/PL2 聚合特征</td></tr>
      <tr><th>严格选择模型</th><td>{html.escape(str(group_metrics["model"]))}</td></tr>
      <tr><th>特征数</th><td>{group_metrics["features"]}</td></tr>
      <tr><th>候选数</th><td>{group_metrics["candidate_count"]}</td></tr>
      <tr><th>MAE</th><td>{group_metrics["mae"]:.3f}</td></tr>
      <tr><th>RMSE</th><td>{group_metrics["rmse"]:.3f}</td></tr>
      <tr><th>R²</th><td>{group_metrics["r2"]:.3f}</td></tr>
    </table>
    <div class="muted">
      该结果复用最新 group-level 特征路径，并采用 validation-selected 后 train+val refit。
      它比单图 demo 更适合科研分析和多图田间采样场景，但不适用于只上传一张图片的即时预测。
    </div>
  </section>''' if group_metrics else ""
}
<section class="panel">
  <details class="fold-panel">
    <summary>叶氮浓度主模型五折结果</summary>
    <div>
      {html_table(aggregate, ["stat", "mae", "rmse", "r2"], max_rows=2)}
      {html_table(fold, ["fold", "best_model_by_val", "val_rmse", "model", "mae", "rmse", "r2"], max_rows=5)}
    </div>
  </details>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>历史结果图与对照图</summary>
    <div class="figures">{figure_html}</div>
  </details>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>叶氮浓度视角和植株位置对比</summary>
    <div>{html_table(view, ["view", "plant", "feature_set", "model", "mae", "rmse", "r2"], max_rows=8, sort_by="rmse")}</div>
  </details>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>特征消融实验</summary>
    <div>{html_table(ablation, ["feature_set", "feature_count", "model", "mae", "rmse", "r2"], max_rows=8, sort_by="rmse")}</div>
  </details>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>叶氮浓度未见品种验证与氮处理误差</summary>
    <div class="two-col">
      <div>{html_table(variety, ["feature_set", "model", "mae", "rmse", "r2"], max_rows=4, sort_by="rmse")}</div>
      <div>{html_table(nitrogen, ["nitrogen", "n", "mae", "rmse", "bias"], max_rows=4)}</div>
    </div>
  </details>
</section>
<section class="panel">
  <details class="fold-panel">
    <summary>划分检查与 CNN 对照</summary>
    <div class="two-col">
      <div>{html_table(split, ["fold", "train_rows", "val_rows", "test_rows", "train_groups", "val_groups", "test_groups", "leaking_group_count"], max_rows=5)}</div>
      <div>{html_table(cnn, ["experiment", "model", "image_mode", "image_size", "best_epoch", "mae", "rmse", "r2"], max_rows=5, sort_by="rmse")}</div>
    </div>
  </details>
</section>
"""
    return page_shell("experiments", content)


def methods_page() -> bytes:
    content = """
<section class="panel">
  <h2 class="section-title">核心方法解释</h2>
  <div class="workflow">
    <div class="step"><strong>文件名解析</strong><div class="muted">从图片名中解析 R1/R3/V5/V10、PL1/PL2、plot、rep 和氮处理。</div></div>
    <div class="step"><strong>标签匹配</strong><div class="muted">使用 `plot_id + rep + nitrogen` 将图片和 6.11 corrected 表型表合并；NUtE = Yield / TotalN。</div></div>
    <div class="step"><strong>mask 提取</strong><div class="muted">在黑色背景假设下提取叶片前景，并用形态学操作清理噪声。</div></div>
    <div class="step"><strong>模型评估</strong><div class="muted">固定测试集五折验证，验证集选模型，测试集只做最终评估。</div></div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">NUtE 标签来源</h2>
  """ + sample_workflow_bar() + """
  <div class="notice research-note">
    图像是单株/叶片水平采集，但 NUtE 标签来自样品袋/小区级表型测定。
    因此 demo 的多图综合判断应理解为样品袋/小区级 high/low 初筛参考，而不是单株精确测量。
  </div>
</section>
<section class="panel">
  <h2 class="section-title">数据泄漏怎么控制</h2>
  <div class="two-col">
    <div class="muted">
      主实验按 `group_plot_rep_n = plot_id + rep + nitrogen` 分组。这样同一样品袋/小区级分组下的多张图像
      不会被拆到训练集和测试集两边。`leaking_group_count` 用来检查是否存在跨集合泄漏。
    </div>
    <div class="notice">
      品种跨集合更准确地说是“品种泛化风险”，不是默认意义的数据泄漏。6.11 corrected 后已完成未见品种压力测试：
      10 次重复，每次测试品种完全不进入训练集，R² 0.170、RMSE 6.371、Pearson 0.419，最大泄漏重叠 0。
    </div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">方法边界与解释</h2>
  <div class="reason-grid">
    <div class="reason-card"><b>现在回答的科学问题是什么</b><div class="muted">标准化叶片图像是否存在 NUtE 相关排序信号，并能否用于高/低氮利用效率材料初筛。叶片氮浓度保留为应用线，TotalN 作为对照。</div></div>
    <div class="reason-card"><b>为什么不是只做 TotalN</b><div class="muted">TotalN 受整株生物量影响明显，单张标准化叶片图像很难完整代表整株吸氮量，因此更适合作为对照。</div></div>
    <div class="reason-card"><b>U-Net 还有没有用</b><div class="muted">当前 NUtE 单图主结果不是 U-Net；但在 6.11 corrected NUtE 组级多图路径上，U-Net 特征让 R² 从 0.197 提高到 0.212。</div></div>
    <div class="reason-card"><b>为什么不用 CNN 做主线</b><div class="muted">从零训练 TinyCNN 和预训练 ResNet18 embedding 都没有稳定超过 701 维手工特征；当前样本量和黑底叶片图更适合特征工程 + 稳健机器学习。</div></div>
    <div class="reason-card"><b>哪些结论不能过度包装</b><div class="muted">当前图片是黑色背景叶片图，不是田间整株冠层图；应表述为“标准化叶片图像表型”，不要夸成完整田间株型识别。</div></div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">为什么不同目标 R² 不一样</h2>
  <div class="reason-grid">
    <div class="reason-card"><b>RGB 信息有限</b><div class="muted">氮浓度受品种、生育期、光照和环境影响，RGB 只能看到其中一部分叶色信号。</div></div>
    <div class="reason-card"><b>目标生物学含义不同</b><div class="muted">NUtE 更接近氮转化为产量的效率，可能与叶色、衰老、纹理和形态综合信号更相关。</div></div>
    <div class="reason-card"><b>TotalN 需要整株信息</b><div class="muted">TotalN 同时依赖氮浓度和整株生物量；只有叶片局部图像时，缺少株高、冠层体量和籽粒信息。</div></div>
    <div class="reason-card"><b>样本规模有限</b><div class="muted">有效生物学分组约 1259 个，适合稳健机器学习和特征工程，不适合直接堆很大的 CNN。</div></div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">后续优化方向</h2>
  <div class="two-col">
    <div class="muted">短期可以做特征选择、LightGBM / XGBoost、小规模参数搜索、纹理特征尺度优化和多图加权聚合。</div>
    <div class="muted">长期如果能采集多光谱或高光谱数据，NDVI / NDRE 等波段特征通常会比 RGB 更适合氮素估计。</div>
  </div>
</section>
"""
    return page_shell("methods", content)


def files_page() -> bytes:
    rows = [
        ("demo_app.py", "保留的轻量中文版 demo，适合快速上传一张图演示。"),
        ("full_demo_app.py", "当前完整项目工作台，包含总览、预测、实验结果和方法说明。"),
        ("corn_nitrogen_ai/features.py", "图片读取、叶片 mask、颜色/植被指数/形态/纹理特征提取。"),
        ("corn_nitrogen_ai/splits.py", "75/15/10 分组划分和泄漏检测。"),
        ("corn_nitrogen_ai/train_ml.py", "传统机器学习训练和模型选择。"),
        ("corn_nitrogen_ai/run_split_folds.py", "固定测试集五折验证。"),
        ("corn_nitrogen_ai/train_cnn.py", "CNN baseline。"),
        ("optimize_group_regression_refit_nitrogen.py", "组级多图回归，可用 --target 切换 NUtE / TotalN / 叶氮浓度。"),
        ("NUTE_RESEARCH_DIRECTION.md", "NUtE 科研主线、结果表和解释边界。"),
        ("REGRESSION_SUPPORTS_BINARY_SCREENING_611.md", "用连续回归和真实分布证明 high/low 分类不是硬切标签。"),
        ("PRETRAINED_EMBEDDING_PROBE_611.md", "ResNet18 预训练 embedding probe，说明深度特征暂未超过 hand_701。"),
        ("CURRENT_BEST_RESULTS.md", "当前最好结果速查。"),
        ("final_report_draft_611.md", "6.11 修正后的课程报告草稿。"),
        ("RUN_COMMANDS.md", "常用运行命令。"),
    ]
    file_rows = "".join(
        f"<tr><td>{html.escape(path)}</td><td>{html.escape(desc)}</td></tr>" for path, desc in rows
    )
    content = f"""
<section class="panel">
  <h2 class="section-title">核心文件</h2>
  <table class="file-list">
    <thead><tr><th>文件</th><th>作用</th></tr></thead>
    <tbody>{file_rows}</tbody>
  </table>
</section>
<section class="panel">
  <h2 class="section-title">常用启动命令</h2>
  <span class="code">python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser</span>
  <span class="code">python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser</span>
  <span class="code">python -B make_final_report.py</span>
</section>
<section class="panel">
  <h2 class="section-title">项目定位说明</h2>
  <div class="notice">
    我们完成了从数据匹配、无泄漏划分、特征提取、模型验证到 Web 展示的完整闭环。
    应用 demo 能做叶片氮浓度趋势筛查；科研主线则比较叶片氮浓度、TotalN 和 NUtE，
    目前 NUtE 更适合包装成“高/低潜力筛查”科研问题，而不是精确连续值测量。
  </div>
</section>
"""
    return page_shell("files", content)


def image_asset(name: str) -> tuple[bytes, str] | None:
    basename = Path(name).name
    if basename not in REPORT_FIGURES:
        return None
    path = Path("reports") / basename
    if not path.exists():
        return None
    return path.read_bytes(), "image/png"


class FullDemoHandler(BaseHTTPRequestHandler):
    model_bundle: Path
    nute_model_bundle: Path | None
    upload_dir: Path

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_html(self, body: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "public, max-age=60")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_download(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self._send_html(overview_page())
            return
        if path == "/predict":
            self._send_html(predict_page())
            return
        if path == "/experiments":
            self._send_html(experiments_page())
            return
        if path == "/methods":
            self._send_html(methods_page())
            return
        if path == "/files":
            self._send_html(files_page())
            return
        if path == "/asset":
            query = parse_qs(parsed.query)
            asset = image_asset(query.get("name", [""])[0])
            if asset is None:
                self._send_html(predict_page("找不到图片资源。"), HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(asset[0], asset[1])
            return
        if path == "/download":
            query = parse_qs(parsed.query)
            filename = Path(query.get("file", [""])[0]).name
            csv_path = self.upload_dir / filename
            if (
                not filename.startswith("batch_predictions_")
                or csv_path.suffix.lower() != ".csv"
                or not csv_path.exists()
            ):
                self._send_html(predict_page("找不到可下载的批量结果。"), HTTPStatus.NOT_FOUND)
                return
            self._send_download(csv_path)
            return
        if path == "/health":
            self._send_bytes(b"ok", "text/plain; charset=utf-8")
            return
        self._send_html(predict_page("页面不存在。"), HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/predict":
            self._send_html(predict_page("页面不存在。"), HTTPStatus.NOT_FOUND)
            return
        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type or "boundary=" not in content_type:
                raise ValueError("请通过表单上传图片。")
            boundary = content_type.split("boundary=", 1)[-1].encode("utf-8")
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            uploads = self._extract_files(body, boundary)
            sample_scope = normalize_scope(self._extract_field(body, boundary, "sample_scope"))
            if not uploads:
                raise ValueError("没有找到上传图片。")
            if len(uploads) > UPLOAD_LIMIT:
                raise ValueError(f"一次最多上传 {UPLOAD_LIMIT} 张图片。")

            results = []
            for index, (image_bytes, filename) in enumerate(uploads, start=1):
                filename = normalize_upload_filename(filename, index)
                upload_path = save_upload(image_bytes, filename, self.upload_dir)
                # Always predict leaf nitrogen with the default model
                pred, target_column, best_model, feature_set, feature_preview = predict_image(
                    self.model_bundle,
                    upload_path,
                )
                # Optionally predict NUtE if the bundle is available
                nute_pred = None
                nute_level = None
                nute_label = None
                if self.nute_model_bundle is not None:
                    try:
                        nute_pred_val, _, _, _, _ = predict_image(
                            self.nute_model_bundle, upload_path
                        )
                        nute_pred = float(nute_pred_val)
                        nute_class, nute_label = nute_band(nute_pred)
                        nute_level = nute_class
                    except Exception:
                        nute_pred = None
                mask_stats = make_mask_stats(upload_path)
                results.append(
                    {
                        "filename": filename,
                        "path": str(upload_path),
                        "prediction": pred,
                        "target_column": target_column,
                        "model": best_model,
                        "feature_set": feature_set,
                        "feature_preview": feature_preview,
                        "nute_prediction": nute_pred,
                        "nute_level": nute_level,
                        "nute_label": nute_label,
                        **mask_stats,
                    }
                )

            aggregate = aggregate_results(results, sample_scope)
            nute_values = [
                float(item["nute_prediction"])
                for item in results
                if item.get("nute_prediction") is not None
            ]
            aggregate_nute_prediction = None
            aggregate_nute_label = None
            aggregate_nute_mean = None
            aggregate_nute_median = None
            aggregate_nute_vote = None
            aggregate_nute_range = None
            if nute_values:
                aggregate_nute_prediction = (
                    float(np.median(nute_values))
                    if len(nute_values) >= 3
                    else float(np.mean(nute_values))
                )
                _, aggregate_nute_label = nute_band(aggregate_nute_prediction)
                aggregate_nute_mean = float(np.mean(nute_values))
                aggregate_nute_median = float(np.median(nute_values))
                aggregate_nute_range = float(np.max(nute_values) - np.min(nute_values))
                aggregate_nute_vote, _ = majority_vote(
                    [
                        str(item["nute_label"])
                        for item in results
                        if item.get("nute_prediction") is not None and item.get("nute_label")
                    ]
                )
            csv_path = None
            if len(results) > 1:
                csv_path = self.upload_dir / f"batch_predictions_{int(time.time())}.csv"
                pd.DataFrame(
                    [
                        {
                            "sample_scope": aggregate["scope"],
                            "aggregate_prediction": aggregate["value"],
                            "aggregate_band": aggregate["band_label"],
                            "aggregate_mean": aggregate["mean"],
                            "aggregate_median": aggregate["median"],
                            "aggregate_majority_vote": aggregate["vote_label"],
                            "aggregate_confidence_range": aggregate["confidence_range"],
                            "aggregate_nute_prediction": aggregate_nute_prediction,
                            "aggregate_nute_label": aggregate_nute_label,
                            "aggregate_nute_mean": aggregate_nute_mean,
                            "aggregate_nute_median": aggregate_nute_median,
                            "aggregate_nute_majority_vote": aggregate_nute_vote,
                            "aggregate_nute_confidence_range": aggregate_nute_range,
                            "filename": item["filename"],
                            "prediction": item["prediction"],
                            "prediction_delta": float(item["prediction"]) - float(aggregate["value"]),
                            "target_column": item["target_column"],
                            "model": item["model"],
                            "feature_set": item["feature_set"],
                            "mask_ratio": item["mask_ratio"],
                            "nute_prediction": item.get("nute_prediction"),
                            "nute_label": item.get("nute_label"),
                        }
                        for item in results
                    ]
                ).to_csv(csv_path, index=False, encoding="utf-8-sig")

            self._send_html(result_page(results, csv_path, sample_scope))
        except Exception as exc:
            self._send_html(predict_page(str(exc)), HTTPStatus.BAD_REQUEST)

    @staticmethod
    def _extract_files(body: bytes, boundary: bytes) -> list[tuple[bytes, str]]:
        files: list[tuple[bytes, str]] = []
        marker = b"--" + boundary
        for part in body.split(marker):
            if b'name="images"' not in part and b'name="image"' not in part:
                continue
            header, _, data = part.partition(b"\r\n\r\n")
            if not data or b"filename=" not in header:
                continue
            data = data.rsplit(b"\r\n", 1)[0]
            header_text = header.decode("utf-8", errors="ignore")
            filename = "uploaded_image.jpg"
            if "filename=" in header_text:
                filename = header_text.split("filename=", 1)[1].split(";", 1)[0].strip().strip('"')
                filename = Path(filename).name or "uploaded_image.jpg"
            if data:
                files.append((data, filename))
        return files

    @staticmethod
    def _extract_field(body: bytes, boundary: bytes, name: str) -> str | None:
        marker = b"--" + boundary
        field_marker = f'name="{name}"'.encode("utf-8")
        for part in body.split(marker):
            if field_marker not in part or b"filename=" in part:
                continue
            _, _, data = part.partition(b"\r\n\r\n")
            if not data:
                continue
            value = data.rsplit(b"\r\n", 1)[0]
            return value.decode("utf-8", errors="ignore").strip()
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", default=DEFAULT_MODEL)
    parser.add_argument("--nute-model-bundle", default=NUTE_DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--upload-dir", default="outputs/full_demo_uploads")
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main() -> None:
    prepare_runtime_cwd()
    args = build_parser().parse_args()
    model_bundle = Path(args.model_bundle)
    if not model_bundle.exists():
        raise FileNotFoundError(f"找不到模型文件：{model_bundle}")
    upload_dir = Path(args.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    FullDemoHandler.model_bundle = model_bundle
    nute_path = Path(args.nute_model_bundle)
    FullDemoHandler.nute_model_bundle = nute_path if nute_path.exists() else None
    FullDemoHandler.upload_dir = upload_dir
    server = ThreadingHTTPServer((args.host, args.port), FullDemoHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"完整项目工作台已启动：{url}", flush=True)
    print(f"叶氮模型文件：{model_bundle}", flush=True)
    if FullDemoHandler.nute_model_bundle is not None:
        print(f"NUtE 模型文件：{nute_path}", flush=True)
        print("（NUtE 潜力等级预测已启用）", flush=True)
    else:
        print("NUtE 模型未找到，NUtE 潜力预测模式不可用。", flush=True)
    print("使用时请不要关闭这个终端窗口。", flush=True)
    if args.open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
