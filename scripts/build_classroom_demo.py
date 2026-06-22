from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST_ROOT = ROOT / "dist"
PACKAGE_DIR = DIST_ROOT / "NUtE_Demo_Classroom"

CODE_FILES = [
    "full_demo_app.py",
    "demo_app.py",
]

PACKAGE_FILES = [
    "__init__.py",
    "features.py",
    "metadata.py",
    "train_ml.py",
]

MODEL_DIRS = [
    "leaf_nitrogen_r3_pl1_calibrated_fold_ensemble",
    "nute_611_v10_pl1_extra_trees",
]

REQUIREMENTS = [
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "opencv-python",
    "matplotlib",
    "openpyxl",
    "pillow",
]


START_BAT = r"""@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "LOG=launch_log.txt"
echo === NUtE Demo launch %DATE% %TIME% === > "%LOG%"

if exist ".venv\Scripts\python.exe" (
  set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
  python --version >nul 2>>"%LOG%" && set "PYTHON_EXE=python"
)

if not defined PYTHON_EXE (
  py -3 --version >nul 2>>"%LOG%" && set "PYTHON_EXE=py -3"
)

if not defined PYTHON_EXE (
  echo [ERROR] 未找到 Python。请先安装 Python 3.10+，或在本文件夹中准备 .venv。
  echo [ERROR] 未找到 Python。 >> "%LOG%"
  pause
  exit /b 1
)

echo Using Python: %PYTHON_EXE% >> "%LOG%"
%PYTHON_EXE% -c "import cv2, joblib, numpy, pandas, sklearn; import matplotlib" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo [ERROR] Python 依赖不完整。请先在本文件夹执行：
  echo         %PYTHON_EXE% -m pip install -r requirements.txt
  echo [ERROR] Python 依赖不完整。 >> "%LOG%"
  pause
  exit /b 1
)

echo 正在启动 demo，请稍等...
echo 浏览器地址：http://127.0.0.1:8770
echo 若浏览器没有自动打开，请手动访问 http://127.0.0.1:8770
echo Starting server... >> "%LOG%"
%PYTHON_EXE% -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser >> "%LOG%" 2>&1

echo.
echo demo 已退出。如需重新打开，请再次双击 start_demo.bat。
pause
"""


README = """NUtE Demo 课堂演示说明
========================

一、如何启动
1. 双击 start_demo.bat。
2. 正常情况下浏览器会自动打开：
   http://127.0.0.1:8770
3. 如果浏览器没有自动打开，请手动复制上面的地址到浏览器。

二、如果启动失败
1. 查看本文件夹中的 launch_log.txt。
2. 如果提示缺少 Python，请先安装 Python 3.10 或以上版本。
3. 如果提示缺少依赖，请在本文件夹打开命令行并执行：
   python -m pip install -r requirements.txt
4. 本包不会强制联网安装依赖，避免课堂现场因为网络问题卡住。

三、课堂演示流程
1. 打开首页，说明项目定位：标准化玉米叶片图像 -> Leaf N 参考 + NUtE high/low 初筛。
2. 进入“图片预测”页。
3. 选择“单张图像”或“同一样品袋 / 同一小区多图”。
4. 上传 sample_images 文件夹中的样例图片。
5. 展示原图、mask、Leaf N 预测、NUtE 潜力等级。
6. 展示结果页中的 mean score、median score、majority vote、confidence range。
7. 打开“方法解释”页，说明 NUtE = Yield / TotalN，标签来自样品袋/小区级表型测定。

四、重要注意事项
1. 当前 demo 适用于标准化黑底叶片图像。
2. 当前 demo 不是自然田间复杂背景图像识别工具。
3. NUtE 输出是高/低潜力初筛参考，不替代实验室测定。
4. 多图模式表示同一样品袋/同一小区多图综合判断，不要解释为单株多角度采集。
5. 实际采样中，每个小区取两株长势相近植株分别拍照，后续合并称重、制样和测氮；因此图像是单株/单叶水平采集，NUtE 标签来自样品袋或小区级表型测定。

五、现场失败备用方案
1. 使用 PPT 中提前放好的 demo 截图。
2. 使用 outputs/demo_ui_review 中的截图材料。
3. 或在自己的电脑上演示。

六、本包内容
- start_demo.bat：课堂启动入口。
- full_demo_app.py / demo_app.py：demo 程序。
- corn_nitrogen_ai/：demo 必需的特征提取和模型反序列化代码。
- outputs/final_models/：当前正式 Leaf N 和 NUtE 模型。
- sample_images/：课堂演示样例图。
- requirements.txt：最小运行依赖。

七、本地测试记录
构建后请在本文件末尾追加实际测试结果。
"""


def safe_reset_dir(path: Path) -> None:
    resolved = path.resolve()
    dist_resolved = DIST_ROOT.resolve()
    if not str(resolved).startswith(str(dist_resolved)):
        raise RuntimeError(f"Refusing to reset outside dist: {resolved}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def choose_sample_images(limit: int = 5) -> list[Path]:
    patterns = [
        "image/V10/**/*.png",
        "image/R3/**/*.png",
        "image/R1/**/*.png",
    ]
    seen: set[Path] = set()
    selected: list[Path] = []
    for pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if "PL1" not in path.name:
                continue
            if path in seen:
                continue
            selected.append(path)
            seen.add(path)
            if len(selected) >= limit:
                return selected
    for path in sorted((ROOT / "image").glob("**/*.png")):
        if path in seen:
            continue
        selected.append(path)
        if len(selected) >= limit:
            break
    return selected


def main() -> None:
    safe_reset_dir(PACKAGE_DIR)

    for rel in CODE_FILES:
        copy_file(ROOT / rel, PACKAGE_DIR / rel)

    pkg_dst = PACKAGE_DIR / "corn_nitrogen_ai"
    pkg_dst.mkdir(parents=True, exist_ok=True)
    for rel in PACKAGE_FILES:
        copy_file(ROOT / "corn_nitrogen_ai" / rel, pkg_dst / rel)

    for model_dir in MODEL_DIRS:
        copy_tree(
            ROOT / "outputs" / "final_models" / model_dir,
            PACKAGE_DIR / "outputs" / "final_models" / model_dir,
        )

    sample_dst = PACKAGE_DIR / "sample_images"
    sample_dst.mkdir(parents=True, exist_ok=True)
    samples = choose_sample_images()
    if not samples:
        raise RuntimeError("No sample images found under image/.")
    for idx, src in enumerate(samples, start=1):
        copy_file(src, sample_dst / f"sample_{idx:02d}_{src.name}")

    (PACKAGE_DIR / "demo_assets").mkdir(exist_ok=True)
    (PACKAGE_DIR / "requirements.txt").write_text("\n".join(REQUIREMENTS) + "\n", encoding="utf-8")
    (PACKAGE_DIR / "start_demo.bat").write_text(START_BAT, encoding="utf-8")
    (PACKAGE_DIR / "README_课堂演示说明.txt").write_text(README, encoding="utf-8")
    (PACKAGE_DIR / "launch_log.txt").write_text("尚未启动。\n", encoding="utf-8")

    print(PACKAGE_DIR)
    print("sample_images:")
    for sample in samples:
        print(f"  - {sample}")


if __name__ == "__main__":
    main()
