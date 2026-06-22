"""Strict unseen-variety NUtE generalization check.

This script evaluates whether the current V10/PL1 NUtE model family still works
when test varieties are completely absent from the training set. It intentionally
does not search a large leaderboard: the main candidate is the current tuned
ExtraTrees configuration, with a mean dummy and the old ExtraTrees baseline as
small references.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, r2_score

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = (
    PROJECT_ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_METADATA = PROJECT_ROOT / "outputs/splits/nute_6_11_75_15_10/fold_1.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/target_probe/nute_611_unseen_variety_check"

CLASS_LABELS = [0, 1, 2]
INT_TO_LABEL = {0: "low", 1: "medium", 2: "high"}
MAIN_MODEL_NAME = "extra_trees"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--metadata-csv", default=str(DEFAULT_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--test-variety-ratio", type=float, default=0.20)
    parser.add_argument("--val-variety-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Also run dummy_mean and old extra_trees_120 references.",
    )
    return parser


def normalize_path_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False)


def finite_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


def finite_or_none(value: float | int | None) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def load_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(args.features_csv)
    metadata = pd.read_csv(args.metadata_csv)

    if args.target not in metadata.columns:
        raise ValueError(f"Missing target column {args.target!r} in {args.metadata_csv}")

    features["image_path_key"] = normalize_path_series(features["image_path"])
    metadata["image_path_key"] = normalize_path_series(metadata["image_path"])
    metadata = metadata[
        metadata["view"].astype(str).str.upper().eq(str(args.view).upper())
        & metadata["plant"].astype(str).eq(str(args.plant))
    ].copy()

    df = metadata.merge(features, on="image_path_key", how="inner", suffixes=("", "_feature"))
    df = df.dropna(subset=[args.target, "variety", "group_plot_rep_n"]).reset_index(drop=True)
    feature_cols = [col for col in features.columns if col.startswith("f_")]
    if not feature_cols:
        raise ValueError("No feature columns found.")
    df = finite_frame(df, feature_cols)
    if df.empty:
        raise ValueError("No rows remain after filtering and merging.")
    return df, feature_cols


def make_models(seed: int, include_baselines: bool) -> dict[str, object]:
    models: dict[str, object] = {
        MAIN_MODEL_NAME: ExtraTreesRegressor(
            n_estimators=120,
            random_state=42,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        )
    }
    if include_baselines:
        models = {
            "dummy_mean": DummyRegressor(strategy="mean"),
            "extra_trees_1000_mf040_leaf1": ExtraTreesRegressor(
                n_estimators=1000,
                random_state=42,
                n_jobs=-1,
                max_features=0.40,
                min_samples_leaf=1,
            ),
            **models,
        }
    return models


def make_variety_split(
    varieties: np.ndarray,
    repeat: int,
    seed: int,
    test_ratio: float,
    val_ratio: float,
) -> dict[str, set[str]]:
    rng = np.random.default_rng(seed + repeat * 1009)
    shuffled = np.array(varieties, dtype=object).copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_test + n_val >= n:
        raise ValueError("test + val variety ratios leave no training varieties.")

    test = set(map(str, shuffled[:n_test]))
    val = set(map(str, shuffled[n_test : n_test + n_val]))
    train = set(map(str, shuffled[n_test + n_val :]))
    return {"train": train, "val": val, "test": test}


def assign_roles(df: pd.DataFrame, variety_split: dict[str, set[str]]) -> pd.Series:
    variety = df["variety"].astype(str)
    role = pd.Series("unused", index=df.index, dtype=object)
    for name, values in variety_split.items():
        role[variety.isin(values)] = name
    return role


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if np.nanstd(y_true) <= 1e-12 or np.nanstd(y_pred) <= 1e-12:
        pearson = None
        spearman = None
    else:
        pearson = finite_or_none(pd.Series(y_true).corr(pd.Series(y_pred), method="pearson"))
        spearman = finite_or_none(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman"))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "pearson": pearson,
        "spearman": spearman,
    }


def train_tertiles(train_df: pd.DataFrame, target: str) -> tuple[float, float]:
    groups = train_df[["group_plot_rep_n", target]].drop_duplicates()
    return float(groups[target].quantile(1.0 / 3.0)), float(groups[target].quantile(2.0 / 3.0))


def map_to_level(values: np.ndarray, low_cut: float, high_cut: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.ones(len(values), dtype=int)
    out[values <= low_cut] = 0
    out[values > high_cut] = 2
    return out


def level_metrics(y_true: np.ndarray, y_pred: np.ndarray, low_cut: float, high_cut: float) -> dict[str, object]:
    true_level = map_to_level(y_true, low_cut, high_cut)
    pred_level = map_to_level(y_pred, low_cut, high_cut)
    diff = np.abs(true_level - pred_level)
    extreme_mask = true_level != 1
    if extreme_mask.any():
        extreme_accuracy = float(np.mean(true_level[extreme_mask] == pred_level[extreme_mask]))
    else:
        extreme_accuracy = None
    true_low_pred_mean = float(np.mean(y_pred[true_level == 0])) if np.any(true_level == 0) else None
    true_high_pred_mean = float(np.mean(y_pred[true_level == 2])) if np.any(true_level == 2) else None
    separation = (
        float(true_high_pred_mean - true_low_pred_mean)
        if true_low_pred_mean is not None and true_high_pred_mean is not None
        else None
    )
    return {
        "level_accuracy": float(np.mean(true_level == pred_level)),
        "within_1_accuracy": float(np.mean(diff <= 1)),
        "qwk": finite_or_none(cohen_kappa_score(true_level, pred_level, labels=CLASS_LABELS, weights="quadratic")),
        "two_step_error_count": int(np.sum(diff == 2)),
        "extreme_accuracy": extreme_accuracy,
        "true_low_pred_mean": true_low_pred_mean,
        "true_high_pred_mean": true_high_pred_mean,
        "high_low_pred_separation": separation,
    }


def leakage_summary(df: pd.DataFrame, role: pd.Series) -> dict[str, int]:
    out: dict[str, int] = {}
    for col, label in [("variety", "variety"), ("group_plot_rep_n", "group")]:
        train = set(df.loc[role.eq("train"), col].astype(str))
        val = set(df.loc[role.eq("val"), col].astype(str))
        test = set(df.loc[role.eq("test"), col].astype(str))
        out[f"{label}_train_val_overlap"] = len(train & val)
        out[f"{label}_train_test_overlap"] = len(train & test)
        out[f"{label}_val_test_overlap"] = len(val & test)
    return out


def treatment_rows(pred_df: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for nitrogen, sub in pred_df.groupby("nitrogen"):
        residual = sub["residual"].astype(float).to_numpy()
        rows.append(
            {
                "nitrogen": nitrogen,
                "n": int(len(sub)),
                "mae": float(np.mean(np.abs(residual))),
                "rmse": float(np.sqrt(np.mean(residual**2))),
                "bias": float(np.mean(residual)),
            }
        )
    return rows


def role_count_rows(df: pd.DataFrame, role: pd.Series, repeat: int) -> list[dict[str, object]]:
    rows = []
    for split_name in ["train", "val", "test"]:
        sub = df[role.eq(split_name)]
        rows.append(
            {
                "repeat": repeat,
                "split": split_name,
                "rows": int(len(sub)),
                "varieties": int(sub["variety"].nunique()),
                "groups": int(sub["group_plot_rep_n"].nunique()),
                "n_0N": int(sub["nitrogen"].astype(str).eq("0N").sum()),
                "n_LN": int(sub["nitrogen"].astype(str).eq("LN").sum()),
                "n_HN": int(sub["nitrogen"].astype(str).eq("HN").sum()),
            }
        )
    return rows


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    records = []
    metric_cols = [
        "mae",
        "rmse",
        "r2",
        "pearson",
        "spearman",
        "level_accuracy",
        "within_1_accuracy",
        "qwk",
        "extreme_accuracy",
        "high_low_pred_separation",
    ]
    for (model, split), sub in metrics.groupby(["model", "split"]):
        row: dict[str, object] = {"model": model, "split": split, "repeats": int(sub["repeat"].nunique())}
        for col in metric_cols:
            values = pd.to_numeric(sub[col], errors="coerce")
            row[f"{col}_mean"] = finite_or_none(values.mean())
            row[f"{col}_std"] = finite_or_none(values.std(ddof=1))
        records.append(row)
    return pd.DataFrame(records).sort_values(["split", "rmse_mean", "model"])


def write_markdown(
    output_dir: Path,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    split_summary: pd.DataFrame,
    treatment_summary: pd.DataFrame,
    leakage: list[dict[str, object]],
) -> None:
    main = summary[summary["model"].eq(MAIN_MODEL_NAME) & summary["split"].eq("test")].iloc[0]
    dummy = summary[summary["model"].eq("dummy_mean") & summary["split"].eq("test")]

    def fmt(value: object, digits: int = 3) -> str:
        if value is None or pd.isna(value):
            return "NA"
        return f"{float(value):.{digits}f}"

    lines = [
        "# NUtE Unseen-Variety Generalization Check",
        "",
        "## Purpose",
        "",
        "This check asks whether the current V10/PL1 NUtE model still works when test varieties are absent from training.",
        "It is stricter than the fixed group split because varieties, not only plot/rep/nitrogen groups, are separated.",
        "",
        "## Setup",
        "",
        f"- Target: `{args.target}`",
        f"- View/plant: `{args.view}/PL{args.plant}`",
        "- Feature table: V10/PL1 enhanced 701-feature cache",
        f"- Repeats: {args.n_repeats}",
        f"- Test varieties per repeat: {args.test_variety_ratio:.0%}",
        f"- Validation varieties per repeat: {args.val_variety_ratio:.0%}",
        f"- Main model: `{MAIN_MODEL_NAME}`, matching the corrected single-image demo model family",
        "",
        "## Main Test Result",
        "",
        "| Model | RMSE | MAE | R2 | Pearson | Spearman | Level Acc | Within-1 | QWK | Extreme Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {MAIN_MODEL_NAME} | {main['rmse_mean']:.3f} +/- {main['rmse_std']:.3f} "
            f"| {main['mae_mean']:.3f} +/- {main['mae_std']:.3f} "
            f"| {main['r2_mean']:.3f} +/- {main['r2_std']:.3f} "
            f"| {main['pearson_mean']:.3f} | {main['spearman_mean']:.3f} "
            f"| {main['level_accuracy_mean']:.3f} | {main['within_1_accuracy_mean']:.3f} "
            f"| {main['qwk_mean']:.3f} | {main['extreme_accuracy_mean']:.3f} |"
        ),
    ]
    if not dummy.empty:
        d = dummy.iloc[0]
        lines.append(
            f"| dummy_mean | {d['rmse_mean']:.3f} +/- {d['rmse_std']:.3f} "
            f"| {d['mae_mean']:.3f} +/- {d['mae_std']:.3f} "
            f"| {d['r2_mean']:.3f} +/- {d['r2_std']:.3f} "
            f"| {fmt(d['pearson_mean'])} "
            f"| {fmt(d['spearman_mean'])} "
            f"| {d['level_accuracy_mean']:.3f} | {d['within_1_accuracy_mean']:.3f} "
            f"| {fmt(d['qwk_mean'])} | {d['extreme_accuracy_mean']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Split Integrity",
            "",
            "| Repeat | Split | Rows | Varieties | Groups | 0N | LN | HN |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in split_summary.iterrows():
        lines.append(
            f"| {row['repeat']} | {row['split']} | {row['rows']} | {row['varieties']} | {row['groups']} | "
            f"{row['n_0N']} | {row['n_LN']} | {row['n_HN']} |"
        )

    max_leak = max(
        max(int(item[key]) for key in item if key.endswith("_overlap"))
        for item in leakage
    )
    lines.extend(
        [
            "",
            f"Maximum variety/group overlap across train/val/test: **{max_leak}**",
            "",
            "## Treatment-Wise Test Error",
            "",
            "| Model | Nitrogen | N | MAE | RMSE | Bias |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in treatment_summary.iterrows():
        lines.append(
            f"| {row['model']} | {row['nitrogen']} | {row['n']} | "
            f"{row['mae']:.3f} | {row['rmse']:.3f} | {row['bias']:+.3f} |"
        )

    interpretation = []
    if main["r2_mean"] is not None and main["r2_mean"] > 0:
        interpretation.append(
            "The main model keeps positive unseen-variety R2, which supports some cross-variety transferable signal."
        )
    else:
        interpretation.append(
            "The main model does not keep positive unseen-variety R2, so the fixed group-split result should not be treated as proven new-variety generalization."
        )
    if main["pearson_mean"] is not None and main["pearson_mean"] > 0:
        interpretation.append(
            "Positive Pearson/Spearman correlation still indicates useful ranking or screening information."
        )
    interpretation.append(
        "This result should be reported as a stricter generalization stress test, not as a replacement for the existing fixed group-split main result."
    )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            " ".join(interpretation),
            "",
            "Teacher-facing wording:",
            "",
            "> 固定 group split 说明同一数据域内确实有图像信号；unseen-variety 检查进一步评估模型面对训练中没见过的品种时是否还能泛化。这个结果决定我们能不能把结论从“当前数据域有效”推进到“对新材料也有初筛潜力”。",
            "",
        ]
    )

    (output_dir / "NUTE_UNSEEN_VARIETY_CHECK.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = load_dataset(args)
    varieties = np.array(sorted(df["variety"].astype(str).unique()), dtype=object)
    metrics_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    split_rows: list[dict[str, object]] = []
    leakage_rows: list[dict[str, object]] = []
    treatment_metric_rows: list[dict[str, object]] = []

    X = df[feature_cols]
    y = df[args.target].astype(float).to_numpy()

    for repeat in range(1, args.n_repeats + 1):
        variety_split = make_variety_split(
            varieties=varieties,
            repeat=repeat,
            seed=args.seed,
            test_ratio=args.test_variety_ratio,
            val_ratio=args.val_variety_ratio,
        )
        role = assign_roles(df, variety_split)
        leak = {"repeat": repeat, **leakage_summary(df, role)}
        leakage_rows.append(leak)
        split_rows.extend(role_count_rows(df, role, repeat))

        train_idx = np.flatnonzero(role.eq("train").to_numpy())
        val_idx = np.flatnonzero(role.eq("val").to_numpy())
        test_idx = np.flatnonzero(role.eq("test").to_numpy())
        if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
            raise ValueError(f"Repeat {repeat} produced an empty split.")

        low_cut, high_cut = train_tertiles(df.iloc[train_idx], args.target)
        print(
            f"Repeat {repeat}: train={len(train_idx)} rows/{len(variety_split['train'])} varieties, "
            f"val={len(val_idx)} rows/{len(variety_split['val'])}, "
            f"test={len(test_idx)} rows/{len(variety_split['test'])}"
        )
        if any(value for key, value in leak.items() if key.endswith("_overlap")):
            raise RuntimeError(f"Leakage detected in repeat {repeat}: {leak}")

        for model_name, model in make_models(args.seed, args.include_baselines).items():
            print(f"  training {model_name}...")
            model.fit(X.iloc[train_idx], y[train_idx])
            for split_name, indices in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
                pred = np.asarray(model.predict(X.iloc[indices]), dtype=float).ravel()
                base_metrics = evaluate(y[indices], pred)
                lvl = level_metrics(y[indices], pred, low_cut, high_cut)
                metrics_rows.append(
                    {
                        "repeat": repeat,
                        "model": model_name,
                        "split": split_name,
                        "rows": int(len(indices)),
                        "varieties": int(df.iloc[indices]["variety"].nunique()),
                        **base_metrics,
                        **lvl,
                    }
                )
                pred_df = df.iloc[indices][
                    [
                        col
                        for col in [
                            "sample_id",
                            "image_path",
                            "group_plot_rep_n",
                            "variety",
                            "nitrogen",
                            "view",
                            "plant",
                        ]
                        if col in df.columns
                    ]
                ].copy()
                pred_df["repeat"] = repeat
                pred_df["split"] = split_name
                pred_df["model"] = model_name
                pred_df["y_true"] = y[indices]
                pred_df["y_pred"] = pred
                pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
                pred_df["train_low_cut"] = low_cut
                pred_df["train_high_cut"] = high_cut
                prediction_frames.append(pred_df)

                if split_name == "test":
                    for row in treatment_rows(pred_df):
                        treatment_metric_rows.append({"repeat": repeat, "model": model_name, **row})

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(metrics_rows)
    split_summary = pd.DataFrame(split_rows)
    leakage_df = pd.DataFrame(leakage_rows)
    treatment = pd.DataFrame(treatment_metric_rows)
    treatment_summary = (
        treatment.groupby(["model", "nitrogen"])
        .agg(
            n=("n", "sum"),
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            bias=("bias", "mean"),
        )
        .reset_index()
    )
    summary = summarize_metrics(metrics)

    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(output_dir / "metrics_by_repeat.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    split_summary.to_csv(output_dir / "split_summary.csv", index=False, encoding="utf-8-sig")
    leakage_df.to_csv(output_dir / "leakage_check.csv", index=False, encoding="utf-8-sig")
    treatment_summary.to_csv(output_dir / "treatment_summary.csv", index=False, encoding="utf-8-sig")

    main_row = summary[summary["model"].eq(MAIN_MODEL_NAME) & summary["split"].eq("test")].iloc[0].to_dict()
    payload = {
        "target": args.target,
        "view": args.view,
        "plant": args.plant,
        "rows": int(len(df)),
        "varieties": int(len(varieties)),
        "features": int(len(feature_cols)),
        "n_repeats": int(args.n_repeats),
        "test_variety_ratio": float(args.test_variety_ratio),
        "val_variety_ratio": float(args.val_variety_ratio),
        "main_model_test_summary": main_row,
        "max_leakage_overlap": int(
            max(
                max(int(item[key]) for key in item if key.endswith("_overlap"))
                for item in leakage_rows
            )
        ),
        "outputs": {
            "predictions": str(output_dir / "predictions.csv"),
            "metrics_summary": str(output_dir / "metrics_summary.csv"),
            "split_summary": str(output_dir / "split_summary.csv"),
            "report": str(output_dir / "NUTE_UNSEEN_VARIETY_CHECK.md"),
        },
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(output_dir, args, summary, metrics, split_summary, treatment_summary, leakage_rows)

    print("\nUnseen-variety summary:")
    print(summary[summary["split"].eq("test")].to_string(index=False))
    print(f"\nSaved outputs to: {output_dir}")
    return payload


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
