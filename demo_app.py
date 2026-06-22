"""Local Chinese web demo for corn nitrogen prediction.

Run:

    python demo_app.py

Then open:

    http://127.0.0.1:8765

This app uses only the Python standard library for the web server. The model
still depends on the project packages listed in requirements.txt.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import os
import threading
import tempfile
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib

from corn_nitrogen_ai.features import extract_image_features, imread_any, make_leaf_mask


DEFAULT_MODEL = (
    "outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib"
)
MODEL_CONTEXT = "Single-image model: R3 / PL1 / calibrated five-fold ensemble"
LOW_N_THRESHOLD = 1.206
HIGH_N_THRESHOLD = 1.442

FEATURE_LABELS = {
    "f_rgb_g_mean": "绿通道均值",
    "f_hsv_s_mean": "HSV 饱和度均值",
    "f_index_ngrdi_mean": "NGRDI 植被指数均值",
    "f_index_gli_mean": "GLI 植被指数均值",
    "f_gray_mean": "灰度均值",
}

FEATURE_SET_LABELS = {
    "all": "all（增强全特征）",
    "color_texture": "color_texture（颜色 + 纹理）",
    "color": "color（颜色特征）",
    "vegetation": "vegetation（植被指数）",
    "shape": "shape（形态特征）",
    "texture": "texture（纹理特征）",
}

TARGET_LABELS = {
    "Leaf nitrogen concentration": "叶片氮浓度",
    "Stem nitrogen concentration": "茎氮浓度",
    "Grain nitrogen concentration": "籽粒氮浓度",
    "TotalN": "植株总氮含量",
}


def display_feature_name(name: str) -> str:
    label = FEATURE_LABELS.get(name)
    return f"{label} ({name})" if label else name


def display_feature_set(name: str) -> str:
    return FEATURE_SET_LABELS.get(name, name)


def display_target_name(name: str) -> str:
    label = TARGET_LABELS.get(name)
    return f"{label} ({name})" if label else name


def nitrogen_level_reference(value: float) -> tuple[str, str]:
    if value < LOW_N_THRESHOLD:
        return "低氮参考区间", "建议结合多株复测或实验室检测确认缺氮风险。"
    if value < HIGH_N_THRESHOLD:
        return "中氮参考区间", "接近边界时建议结合长势、品种和多张图片综合判断。"
    return "高氮参考区间", "当前图片信号更接近高叶氮样本，但仍不能替代化学检测。"


STYLE = """
:root {
  --ink: #172326;
  --muted: #5c6f73;
  --line: #d8e1df;
  --panel: #ffffff;
  --wash: #f3f6f4;
  --accent: #176b5d;
  --accent-strong: #0d5148;
  --accent-soft: #e5f2ee;
  --gold: #b9771e;
  --gold-soft: #fff3df;
  --danger: #8a1f11;
  --danger-soft: #fff2ef;
  --shadow: 0 18px 45px rgba(25, 45, 48, 0.10);
}
* {
  box-sizing: border-box;
}
body {
  margin: 0;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
  background:
    linear-gradient(180deg, #edf4f1 0, #f7f8f6 260px, #f7f8f6 100%);
  color: var(--ink);
}
.wrap {
  width: min(1160px, calc(100vw - 36px));
  margin: 28px auto 48px;
}
.top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 24px;
  padding: 24px 26px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-left: 6px solid var(--accent);
  border-radius: 8px;
  box-shadow: var(--shadow);
}
h1 {
  font-size: 30px;
  line-height: 1.2;
  margin: 0 0 10px;
  letter-spacing: 0;
}
.note {
  color: var(--muted);
  line-height: 1.65;
  max-width: 780px;
}
.chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.chip {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 5px 9px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #fbfdfc;
  color: #31494d;
  font-size: 13px;
  font-weight: 700;
}
.panel {
  margin-top: 18px;
  padding: 22px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 10px 28px rgba(25, 45, 48, 0.07);
}
.result {
  display: grid;
  grid-template-columns: 320px 1fr;
  gap: 26px;
  align-items: start;
}
.upload-panel {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 22px;
  align-items: stretch;
}
.upload-box {
  min-height: 170px;
  padding: 22px;
  border: 1px dashed #9bb9b2;
  border-radius: 8px;
  background: #fbfdfc;
}
.upload-side {
  padding: 18px;
  border-left: 4px solid var(--gold);
  background: var(--gold-soft);
  border-radius: 8px;
  color: #604016;
}
.upload-side strong {
  display: block;
  margin-bottom: 8px;
  color: #46300e;
}
.upload-side p {
  margin: 0;
  line-height: 1.65;
}
.score-block {
  padding: 18px;
  border-radius: 8px;
  background: var(--accent-soft);
  border: 1px solid #cbe4dd;
}
.score {
  font-size: 48px;
  line-height: 1;
  font-weight: 700;
  color: var(--accent-strong);
  margin: 12px 0 6px;
}
.sub {
  color: var(--muted);
  font-size: 14px;
  line-height: 1.55;
}
.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
img {
  display: block;
  max-width: 100%;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #111;
}
label {
  display: block;
  font-weight: 700;
  margin-bottom: 8px;
  color: #23383c;
}
input[type=file] {
  width: 100%;
  min-height: 46px;
  padding: 10px;
  border: 1px solid #bfd0cc;
  border-radius: 6px;
  background: #fff;
  color: #263d41;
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
  margin-top: 16px;
  border: 0;
  border-radius: 6px;
  background: var(--accent);
  color: #fff;
  padding: 12px 18px;
  font-size: 15px;
  font-weight: 700;
  cursor: pointer;
  box-shadow: 0 8px 18px rgba(23, 107, 93, 0.20);
}
button:hover {
  background: var(--accent-strong);
}
table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 12px;
}
td {
  border-bottom: 1px solid #e6eeec;
  padding: 10px 8px;
  line-height: 1.45;
}
td:first-child {
  color: var(--muted);
  width: 170px;
  font-weight: 700;
}
.error {
  color: var(--danger);
  background: var(--danger-soft);
  border-color: #f0c8bf;
}
.hint {
  margin-top: 12px;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.55;
}
.badge {
  display: inline-block;
  min-width: 118px;
  text-align: center;
  padding: 8px 10px;
  border-radius: 6px;
  background: var(--accent-soft);
  color: var(--accent-strong);
  font-size: 13px;
  font-weight: 700;
  white-space: nowrap;
}
.section-title {
  margin: 0 0 14px;
  font-size: 17px;
  line-height: 1.35;
}
.preview-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.preview-label span {
  color: var(--muted);
  font-size: 12px;
  font-weight: 400;
}
@media (max-width: 820px) {
  .top, .result, .grid, .upload-panel { display: block; }
  .top { padding: 20px; }
  .upload-side { margin-top: 16px; border-left-width: 0; border-top: 4px solid var(--gold); }
  .grid > div { margin-top: 18px; }
  .score { font-size: 42px; }
}
"""


def image_to_data_uri(bgr: np.ndarray, max_side: int = 900) -> str:
    image = bgr.copy()
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ValueError("无法生成预览图片")
    encoded = base64.b64encode(data.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def mask_overlay_data_uri(image_path: Path) -> tuple[str, str]:
    bgr = imread_any(image_path)
    mask = make_leaf_mask(bgr)
    overlay = bgr.copy()
    green = np.zeros_like(overlay)
    green[:, :, 1] = 255
    overlay = np.where(mask[:, :, None] > 0, cv2.addWeighted(overlay, 0.72, green, 0.28, 0), overlay)
    return image_to_data_uri(bgr), image_to_data_uri(overlay)


def predict_image(model_bundle: Path, image_path: Path) -> tuple[float, str, str, str, list[tuple[str, float]]]:
    bundle = joblib.load(model_bundle)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    target_column = str(bundle.get("target_column", "target"))
    best_model = str(bundle.get("best_model", "model"))
    feature_set = str(bundle.get("feature_set", "features"))

    features = extract_image_features(image_path)
    X = pd.DataFrame([features])
    for col in feature_cols:
        if col not in X.columns:
            X[col] = pd.NA
    pred = float(model.predict(X[feature_cols])[0])

    feature_preview = []
    for name in [
        "f_rgb_g_mean",
        "f_hsv_s_mean",
        "f_index_ngrdi_mean",
        "f_index_gli_mean",
        "f_gray_mean",
    ]:
        if name in X.columns:
            value = pd.to_numeric(X[name], errors="coerce").iloc[0]
            if pd.notna(value):
                feature_preview.append((name, float(value)))
    return pred, target_column, best_model, feature_set, feature_preview


def page_shell(content: str) -> bytes:
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>玉米叶片氮浓度预测 Demo</title>
  <style>{STYLE}</style>
</head>
<body>
  <main class="wrap">
    <div class="top">
      <div>
        <h1>玉米叶片氮浓度预测 Demo</h1>
        <div class="note">
          面向课程展示的玉米叶片氮浓度估计工具。
          当前模型更适合黑色背景、R3 / PL1 风格叶片图片。
        </div>
        <div class="chips" aria-label="当前 Demo 信息">
          <span class="chip">校准五折集成模型</span>
          <span class="chip">固定测试集 + 五折验证</span>
          <span class="chip">R3 / PL1 推荐输入</span>
        </div>
      </div>
      <div class="badge">课程项目演示版</div>
    </div>
    {content}
  </main>
</body>
</html>"""
    return doc.encode("utf-8")


def upload_form(message: str = "") -> bytes:
    msg_html = f'<div class="panel error">{html.escape(message)}</div>' if message else ""
    content = f"""
{msg_html}
<section class="panel upload-panel">
  <form class="upload-box" method="post" enctype="multipart/form-data">
    <h2 class="section-title">上传叶片图片</h2>
    <label for="image">选择一张玉米叶片图片</label>
    <input id="image" name="image" type="file" accept="image/*" required>
    <button type="submit">开始预测氮浓度</button>
    <div class="hint">
      建议使用叶片完整、背景干净、曝光稳定的图片。
    </div>
  </form>
  <aside class="upload-side">
    <strong>当前模型</strong>
    <p>calibrated_fold_ensemble 模型，训练视角以 R3 / PL1 叶片图为主。</p>
    <p class="hint">参考精度：五折集成 RMSE 0.221，R² 0.207。</p>
  </aside>
</section>
"""
    return page_shell(content)


def result_page(
    filename: str,
    pred: float,
    target_column: str,
    best_model: str,
    feature_set: str,
    original_uri: str,
    overlay_uri: str,
    feature_preview: list[tuple[str, float]],
) -> bytes:
    level_label, level_note = nitrogen_level_reference(pred)
    feature_rows = "\n".join(
        f"<tr><td>{html.escape(display_feature_name(name))}</td><td>{value:.5f}</td></tr>"
        for name, value in feature_preview
    )
    if not feature_rows:
        feature_rows = "<tr><td colspan='2'>暂无可展示的特征预览</td></tr>"
    content = f"""
<section class="panel result">
  <div>
    <h2 class="section-title">预测结果</h2>
    <div class="score-block">
      <div class="sub">图片文件：{html.escape(filename)}</div>
      <div class="score">{pred:.3f}</div>
      <div class="sub">{html.escape(display_target_name(target_column))}，单位与表型 Excel 中保持一致</div>
    </div>
    <table>
      <tr><td>使用模型</td><td>{html.escape(best_model)}</td></tr>
      <tr><td>特征集合</td><td>{html.escape(display_feature_set(feature_set))}</td></tr>
      <tr><td>等级参考</td><td>{level_label}（阈值约 {LOW_N_THRESHOLD:.3f} / {HIGH_N_THRESHOLD:.3f}）</td></tr>
      <tr><td>推荐图片类型</td><td>接近 R3 / PL1 的黑色背景玉米叶片图</td></tr>
      <tr><td>参考精度</td><td>校准五折集成 RMSE 0.221，R&sup2; 0.207</td></tr>
    </table>
    <div class="hint">
      R&sup2;≈0.20 表示模型能解释约 20% 的叶片氮浓度变异。当前结果适合课程演示和趋势判断，
      不能替代实验室化学测定。{html.escape(level_note)}
    </div>
    <form method="get" action="/">
      <button type="submit">再预测一张图片</button>
    </form>
  </div>
  <div class="grid">
    <div>
      <label class="preview-label">原始图片 <span>上传输入</span></label>
      <img src="{original_uri}" alt="上传的原始图片">
    </div>
    <div>
      <label class="preview-label">叶片 mask 预览 <span>绿色区域参与特征计算</span></label>
      <img src="{overlay_uri}" alt="叶片 mask 叠加预览">
    </div>
  </div>
</section>
<section class="panel">
  <h2 class="section-title">部分图像特征预览</h2>
  <table>{feature_rows}</table>
</section>
"""
    return page_shell(content)


class DemoHandler(BaseHTTPRequestHandler):
    model_bundle: Path
    upload_dir: Path

    def _send_html(self, body: bytes, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self._send_html(upload_form("页面不存在"), HTTPStatus.NOT_FOUND)
            return
        query = parse_qs(parsed.query)
        message = query.get("error", [""])[0]
        self._send_html(upload_form(message))

    def do_POST(self) -> None:
        try:
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                raise ValueError("请上传一张图片文件。")
            boundary = content_type.split("boundary=", 1)[-1].encode("utf-8")
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            image_bytes, filename = self._extract_file(body, boundary)
            suffix = Path(filename).suffix.lower() or ".jpg"
            if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                suffix = ".jpg"
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix,
                dir=self.upload_dir,
            ) as f:
                f.write(image_bytes)
                upload_path = Path(f.name)

            pred, target_column, best_model, feature_set, feature_preview = predict_image(
                self.model_bundle,
                upload_path,
            )
            original_uri, overlay_uri = mask_overlay_data_uri(upload_path)
            self._send_html(
                result_page(
                    filename=filename,
                    pred=pred,
                    target_column=target_column,
                    best_model=best_model,
                    feature_set=feature_set,
                    original_uri=original_uri,
                    overlay_uri=overlay_uri,
                    feature_preview=feature_preview,
                )
            )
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
                raise ValueError("上传的文件为空。")
            return data, filename
        raise ValueError("没有在上传内容中找到图片文件。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--upload-dir", default="outputs/demo_uploads")
    parser.add_argument("--open-browser", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_bundle = Path(args.model_bundle)
    if not model_bundle.exists():
        raise FileNotFoundError(f"找不到模型文件：{model_bundle}")

    upload_dir = Path(args.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    DemoHandler.model_bundle = model_bundle
    DemoHandler.upload_dir = upload_dir
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Demo 已启动：{url}", flush=True)
    print(f"模型文件：{model_bundle}", flush=True)
    print("使用 Demo 时请不要关闭这个终端窗口。", flush=True)
    if args.open_browser:
        threading.Timer(1.0, webbrowser.open, args=(f"{url}/?lang=zh",)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
