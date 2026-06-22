"""Local web demo for low/medium/high nitrogen level prediction.

This file is separate from demo_app.py and full_demo_app.py. It compares two
classification meanings:

1. Leaf concentration level: low/medium/high tertiles of measured leaf nitrogen.
2. Nitrogen treatment level: 0N/LN/HN experimental treatment classification.

Run:
    python -B nitrogen_level_demo_app.py --open-browser
"""

from __future__ import annotations

import argparse
import html
import os
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

from corn_nitrogen_ai.features import extract_image_features
from demo_app import image_to_data_uri, imread_any, mask_overlay_data_uri


CONCENTRATION_MODEL = "outputs/nitrogen_level_classifier/resnet18_features/final_hand_model_bundle.joblib"
TREATMENT_MODEL = "outputs/nitrogen_level_classifier/r3_pl1_treatment/final_model_bundle.joblib"


STYLE = """
:root {
  --ink: #172326;
  --muted: #5f7073;
  --line: #d9e2df;
  --panel: #fff;
  --accent: #176b5d;
  --accent-soft: #e5f2ee;
  --blue: #2d6288;
  --blue-soft: #e8f1f7;
  --gold: #a46618;
  --gold-soft: #fff4df;
  --danger: #8a1f11;
  --danger-soft: #fff2ef;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
  color: var(--ink);
  background: linear-gradient(180deg, #edf4f1 0, #f7f8f6 260px, #f7f8f6 100%);
}
.wrap { width: min(1160px, calc(100vw - 36px)); margin: 28px auto 48px; }
.top {
  padding: 24px 26px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-left: 6px solid var(--accent);
  border-radius: 8px;
  box-shadow: 0 14px 36px rgba(24, 43, 47, 0.09);
}
h1 { margin: 0 0 8px; font-size: 30px; line-height: 1.2; letter-spacing: 0; }
.note { color: var(--muted); line-height: 1.65; max-width: 850px; }
.panel {
  margin-top: 18px;
  padding: 22px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 8px 24px rgba(24, 43, 47, 0.06);
}
.warning {
  border-color: #e5c488;
  background: var(--gold-soft);
  color: #604016;
}
.error { border-color: #f0c8bf; background: var(--danger-soft); color: var(--danger); }
.upload-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 14px;
  align-items: end;
}
label { display: block; font-weight: 700; margin-bottom: 8px; }
input[type=file] {
  width: 100%;
  min-height: 48px;
  padding: 10px;
  border: 1px solid #bfd0cc;
  border-radius: 6px;
  background: #fff;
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
}
.result-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
.card {
  min-height: 250px;
  padding: 18px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: #fbfdfc;
}
.card.primary { background: var(--accent-soft); border-color: #cbe4dd; }
.card.secondary { background: var(--blue-soft); border-color: #c9d9e5; }
.kicker { color: var(--muted); font-size: 13px; font-weight: 700; }
.level {
  margin: 12px 0 8px;
  font-size: 44px;
  line-height: 1;
  font-weight: 700;
  color: var(--accent);
}
.secondary .level { color: var(--blue); }
.metric { color: var(--muted); line-height: 1.55; }
.bars { margin-top: 14px; display: grid; gap: 8px; }
.prob-note { margin-top: 14px; color: var(--muted); font-size: 13px; line-height: 1.55; }
.bar-row {
  display: grid;
  grid-template-columns: 52px minmax(0, 1fr) 54px;
  gap: 8px;
  align-items: center;
  font-size: 13px;
}
.track { height: 9px; border-radius: 999px; background: rgba(255,255,255,0.75); overflow: hidden; }
.fill { height: 100%; background: var(--accent); }
.secondary .fill { background: var(--blue); }
.preview {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
img {
  display: block;
  max-width: 100%;
  border-radius: 6px;
  border: 1px solid var(--line);
  background: #111;
}
table { width: 100%; border-collapse: collapse; margin-top: 12px; }
td, th { border-bottom: 1px solid #e6eeec; padding: 9px 8px; text-align: left; line-height: 1.45; }
th { background: #f8fbfa; color: #2d4549; }
@media (max-width: 840px) {
  .upload-grid, .result-grid, .preview { display: block; }
  button { margin-top: 12px; width: 100%; }
  .card, .preview > div { margin-top: 14px; }
}
"""


def predict_bundle(bundle_path: Path, image_path: Path) -> dict[str, object]:
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = list(bundle["feature_cols"])
    class_names = list(bundle.get("class_names", ["低氮", "中氮", "高氮"]))
    features = extract_image_features(image_path)
    X = pd.DataFrame([features])
    for col in feature_cols:
        if col not in X.columns:
            X[col] = pd.NA
    pred_id = int(model.predict(X[feature_cols])[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X[feature_cols]))[0]
    return {
        "level": class_names[pred_id],
        "level_id": pred_id,
        "probabilities": proba,
        "class_names": class_names,
        "best_model": bundle.get("best_model", "classifier"),
        "thresholds": bundle.get("thresholds"),
        "label_mode": bundle.get("label_mode", "unknown"),
    }


def probability_bars(result: dict[str, object], card_class: str = "") -> str:
    proba = result.get("probabilities")
    names = result.get("class_names", ["低氮", "中氮", "高氮"])
    if proba is None:
        return "<div class='prob-note'>当前优化 SVM 集成模型输出等级判断，不显示概率条。</div>"
    rows = []
    for name, value in zip(names, proba):
        pct = float(value) * 100.0
        rows.append(
            "<div class='bar-row'>"
            f"<span>{html.escape(str(name))}</span>"
            f"<span class='track'><span class='fill' style='width:{pct:.1f}%'></span></span>"
            f"<span>{pct:.1f}%</span>"
            "</div>"
        )
    return f"<div class='bars {card_class}'>{''.join(rows)}</div>"


def page_shell(content: str) -> bytes:
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>玉米氮等级预测 Demo</title>
  <style>{STYLE}</style>
</head>
<body>
  <main class="wrap">
    <header class="top">
      <h1>玉米氮等级预测 Demo</h1>
      <div class="note">
        这个页面专门演示“低 / 中 / 高氮”分类，不替代原来的氮浓度回归 demo。
        左侧是按真实叶片氮浓度划档，右侧是识别 0N / LN / HN 施氮处理。
      </div>
    </header>
    {content}
  </main>
</body>
</html>"""
    return doc.encode("utf-8")


def upload_form(message: str = "") -> bytes:
    msg = f'<section class="panel error">{html.escape(message)}</section>' if message else ""
    content = f"""
{msg}
<section class="panel">
  <form method="post" enctype="multipart/form-data">
    <div class="upload-grid">
      <div>
        <label for="image">选择一张玉米叶片图片</label>
        <input id="image" name="image" type="file" accept="image/*" required>
      </div>
      <button type="submit">预测氮等级</button>
    </div>
  </form>
</section>
<section class="panel warning">
  本页面仍然依赖黑色背景叶片分割。非黑色背景、杂乱田间背景或强反光图片会让 mask 失效，预测结果不可靠。
  解释时一定要区分：优化后叶片氮浓度三档准确率约 52%，说明它仍然只是粗略等级判断；
  0N/LN/HN 处理分类准确率约 88%，但它预测的是施氮处理状态，不等于精确叶片氮浓度。
</section>
"""
    return page_shell(content)


def result_page(filename: str, image_path: Path, concentration: dict[str, object], treatment: dict[str, object]) -> bytes:
    original_uri, overlay_uri = mask_overlay_data_uri(image_path)
    thresholds = concentration.get("thresholds")
    threshold_text = "按训练集三分位数划档"
    if thresholds:
        low, high = thresholds
        threshold_text = f"低 < {low:.3f}；中 {low:.3f}-{high:.3f}；高 ≥ {high:.3f}"
    content = f"""
<section class="panel">
  <div class="result-grid">
    <div class="card primary">
      <div class="kicker">真实叶片氮浓度等级</div>
      <div class="level">{html.escape(str(concentration["level"]))}</div>
      <div class="metric">优化后五折 Accuracy 0.521，Macro-F1 0.513。{threshold_text}</div>
      {probability_bars(concentration)}
    </div>
    <div class="card secondary">
      <div class="kicker">施氮处理状态识别</div>
      <div class="level">{html.escape(str(treatment["level"]))}</div>
      <div class="metric">对应 0N / LN / HN 处理分类。五折 Accuracy 0.884，Macro-F1 0.883。</div>
      {probability_bars(treatment, "secondary")}
    </div>
  </div>
</section>
<section class="panel warning">
  图片文件：{html.escape(filename)}。如果汇报“氮含量等级”，建议优先讲左侧结果；
  如果汇报“施氮处理识别”，可以讲右侧结果，但要主动说明它不是化学测定浓度。
</section>
<section class="panel preview">
  <div>
    <label>原始图片</label>
    <img src="{original_uri}" alt="原始图片">
  </div>
  <div>
    <label>叶片 mask 预览</label>
    <img src="{overlay_uri}" alt="叶片 mask 预览">
  </div>
</section>
<section class="panel">
  <form method="get" action="/">
    <button type="submit">再预测一张</button>
  </form>
</section>
"""
    return page_shell(content)


class LevelDemoHandler(BaseHTTPRequestHandler):
    upload_dir: Path
    concentration_model: Path
    treatment_model: Path

    def _send_html(self, body: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self._send_html(upload_form("页面不存在。"), HTTPStatus.NOT_FOUND)
            return
        self._send_html(upload_form(parse_qs(urlparse(self.path).query).get("error", [""])[0]))

    def do_POST(self) -> None:
        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type or "boundary=" not in content_type:
                raise ValueError("请上传一张图片。")
            boundary = content_type.split("boundary=", 1)[-1].encode("utf-8")
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            image_bytes, filename = self._extract_file(body, boundary)
            suffix = Path(filename).suffix.lower() or ".jpg"
            if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                suffix = ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=self.upload_dir) as f:
                f.write(image_bytes)
                image_path = Path(f.name)
            concentration = predict_bundle(self.concentration_model, image_path)
            treatment = predict_bundle(self.treatment_model, image_path)
            self._send_html(result_page(filename, image_path, concentration, treatment))
        except Exception as exc:
            self._send_html(upload_form(str(exc)), HTTPStatus.BAD_REQUEST)

    @staticmethod
    def _extract_file(body: bytes, boundary: bytes) -> tuple[bytes, str]:
        marker = b"--" + boundary
        for part in body.split(marker):
            if b'name="image"' not in part:
                continue
            header, _, data = part.partition(b"\r\n\r\n")
            if not data:
                continue
            data = data.rsplit(b"\r\n", 1)[0]
            filename = "uploaded_image.jpg"
            header_text = header.decode("utf-8", errors="ignore")
            if "filename=" in header_text:
                filename = header_text.split("filename=", 1)[1].split(";", 1)[0].strip().strip('"')
                filename = Path(filename).name or "uploaded_image.jpg"
            if not data:
                raise ValueError("上传文件为空。")
            return data, filename
        raise ValueError("没有找到图片文件。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--upload-dir", default="outputs/nitrogen_level_demo_uploads")
    parser.add_argument("--concentration-model", default=CONCENTRATION_MODEL)
    parser.add_argument("--treatment-model", default=TREATMENT_MODEL)
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    concentration_model = Path(args.concentration_model)
    treatment_model = Path(args.treatment_model)
    if not concentration_model.exists():
        raise FileNotFoundError(f"找不到浓度等级模型：{concentration_model}")
    if not treatment_model.exists():
        raise FileNotFoundError(f"找不到处理等级模型：{treatment_model}")
    upload_dir = Path(args.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    LevelDemoHandler.upload_dir = upload_dir
    LevelDemoHandler.concentration_model = concentration_model
    LevelDemoHandler.treatment_model = treatment_model
    server = ThreadingHTTPServer((args.host, args.port), LevelDemoHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"氮等级预测 Demo 已启动：{url}", flush=True)
    if args.open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
