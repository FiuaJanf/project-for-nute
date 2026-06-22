from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLASSROOM_DIR = ROOT / "dist" / "NUtE_Demo_Classroom"
EXE_ROOT = ROOT / "dist" / "NUtE_Demo_EXE"
BUILD_ROOT = ROOT / "build" / "pyinstaller_nute_demo"
BUNDLE_DIR = EXE_ROOT / "NUtE_Demo"

HIDDEN_IMPORTS = [
    "corn_nitrogen_ai.features",
    "corn_nitrogen_ai.metadata",
    "corn_nitrogen_ai.train_ml",
    "sklearn.ensemble._forest",
    "sklearn.ensemble._weight_boosting",
    "sklearn.tree._classes",
    "sklearn.tree._criterion",
    "sklearn.tree._splitter",
    "sklearn.tree._tree",
    "sklearn.tree._utils",
]

EXCLUDED_MODULES = [
    "IPython",
    "jedi",
    "nbformat",
    "pyarrow",
    "tensorflow",
    "torch",
    "torchaudio",
    "torchvision",
]


START_BAT = r"""@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "LOG=launch_exe_log.txt"
echo === NUtE Demo EXE launch %DATE% %TIME% === > "%LOG%"
echo 正在启动 NUtE Demo，请稍等...
echo 浏览器地址：http://127.0.0.1:8770
echo 若浏览器没有自动打开，请手动访问 http://127.0.0.1:8770
echo 使用时请不要关闭这个窗口。
NUtE_Demo.exe --host 127.0.0.1 --port 8770 --open-browser >> "%LOG%" 2>&1
echo.
echo demo 已退出。如需重新打开，请再次双击 start_nute_demo_exe.bat。
pause
"""


README = """NUtE Demo EXE 课堂演示说明
============================

一、如何启动
1. 双击 start_nute_demo_exe.bat。
2. 正常情况下浏览器会自动打开：
   http://127.0.0.1:8770
3. 如果浏览器没有自动打开，请手动复制上面的地址到浏览器。

二、使用方式
1. 进入“图片预测”页。
2. 选择“单张图像”或“同一样品袋 / 同一小区多图”。
3. 上传 sample_images 文件夹中的样例图片。
4. 展示原图、mask、Leaf N 预测、NUtE 潜力等级和多图综合结果。

三、注意事项
1. 当前 demo 适用于标准化黑底叶片图像。
2. NUtE 输出是高/低潜力初筛参考，不替代实验室测定。
3. 多图模式表示同一样品袋/同一小区多图综合判断。
4. 如果 EXE 无法启动，请改用 NUtE_Demo_Classroom 文件夹版的 start_demo.bat。

四、本包内容
- NUtE_Demo.exe：PyInstaller one-folder 程序入口。
- start_nute_demo_exe.bat：推荐启动入口。
- outputs/final_models/：当前正式 Leaf N 和 NUtE 模型。
- sample_images/：课堂演示样例图。
"""


def safe_reset_dir(path: Path) -> None:
    resolved = path.resolve()
    dist_resolved = (ROOT / "dist").resolve()
    build_resolved = (ROOT / "build").resolve()
    allowed = str(resolved).startswith(str(dist_resolved)) or str(resolved).startswith(str(build_resolved))
    if not allowed:
        raise RuntimeError(f"Refusing to reset outside build/dist: {resolved}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def require_classroom_package() -> None:
    required = [
        CLASSROOM_DIR / "full_demo_app.py",
        CLASSROOM_DIR / "demo_app.py",
        CLASSROOM_DIR / "corn_nitrogen_ai" / "train_ml.py",
        CLASSROOM_DIR / "outputs" / "final_models" / "nute_611_v10_pl1_extra_trees" / "model_bundle.joblib",
        CLASSROOM_DIR
        / "outputs"
        / "final_models"
        / "leaf_nitrogen_r3_pl1_calibrated_fold_ensemble"
        / "model_bundle.joblib",
        CLASSROOM_DIR / "sample_images",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "课堂文件夹版不完整，请先运行 scripts/build_classroom_demo.py。\n" + joined
        )


def run_pyinstaller() -> None:
    safe_reset_dir(EXE_ROOT)
    safe_reset_dir(BUILD_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "NUtE_Demo",
        "--distpath",
        str(EXE_ROOT),
        "--workpath",
        str(BUILD_ROOT),
        "--specpath",
        str(BUILD_ROOT),
    ]
    for hidden_import in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", hidden_import])
    for excluded_module in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", excluded_module])
    cmd.append(str(CLASSROOM_DIR / "full_demo_app.py"))
    subprocess.run(cmd, cwd=CLASSROOM_DIR, check=True)


def add_runtime_files() -> None:
    if not (BUNDLE_DIR / "NUtE_Demo.exe").exists():
        raise FileNotFoundError(BUNDLE_DIR / "NUtE_Demo.exe")
    copy_tree(CLASSROOM_DIR / "outputs" / "final_models", BUNDLE_DIR / "outputs" / "final_models")
    copy_tree(CLASSROOM_DIR / "sample_images", BUNDLE_DIR / "sample_images")
    shutil.copy2(CLASSROOM_DIR / "requirements.txt", BUNDLE_DIR / "requirements.txt")
    (BUNDLE_DIR / "start_nute_demo_exe.bat").write_text(START_BAT, encoding="utf-8")
    (BUNDLE_DIR / "README_EXE_课堂演示说明.txt").write_text(README, encoding="utf-8")
    (BUNDLE_DIR / "launch_exe_log.txt").write_text(
        "EXE 演示包已构建。双击 start_nute_demo_exe.bat 后会写入启动日志。\n",
        encoding="utf-8",
    )


def main() -> None:
    require_classroom_package()
    run_pyinstaller()
    add_runtime_files()
    print(BUNDLE_DIR)


if __name__ == "__main__":
    main()
