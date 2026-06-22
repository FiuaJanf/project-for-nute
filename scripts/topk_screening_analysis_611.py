from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "outputs" / "target_probe" / "binary_nute_611_v10_pl1_overfit_control" / "overfit_control_train_val_test_predictions.csv"
OUT_DIR = ROOT / "outputs" / "topk_screening_611"


def _coverage_count(n: int, coverage: float) -> int:
    return max(1, int(round(n * coverage)))


def analyze_top_bottom(df: pd.DataFrame, score_col: str = "y_score") -> pd.DataFrame:
    test = df[df["split"] == "test"].copy()
    rows = []
    overall_mean = test["NUtE"].mean()
    n = len(test)
    for coverage in [0.10, 0.20, 0.30]:
        k = _coverage_count(n, coverage)
        top = test.nlargest(k, score_col)
        bottom = test.nsmallest(k, score_col)
        rows.append(
            {
                "strategy": f"Top {int(coverage * 100)}%",
                "direction": "predicted_high",
                "coverage": coverage,
                "selected_n": len(top),
                "true_high_rate": top["y_true"].mean(),
                "true_low_rate": (1 - top["y_true"]).mean(),
                "mean_true_nute": top["NUtE"].mean(),
                "median_true_nute": top["NUtE"].median(),
                "mean_nute_minus_overall": top["NUtE"].mean() - overall_mean,
            }
        )
        rows.append(
            {
                "strategy": f"Bottom {int(coverage * 100)}%",
                "direction": "predicted_low",
                "coverage": coverage,
                "selected_n": len(bottom),
                "true_high_rate": bottom["y_true"].mean(),
                "true_low_rate": (1 - bottom["y_true"]).mean(),
                "mean_true_nute": bottom["NUtE"].mean(),
                "median_true_nute": bottom["NUtE"].median(),
                "mean_nute_minus_overall": bottom["NUtE"].mean() - overall_mean,
            }
        )
    return pd.DataFrame(rows)


def make_plot(summary: pd.DataFrame, out_path: Path) -> None:
    plot = summary.copy()
    plot["label"] = plot["strategy"]
    plot["correct_end_rate"] = plot.apply(
        lambda r: r["true_high_rate"] if r["direction"] == "predicted_high" else r["true_low_rate"],
        axis=1,
    )
    colors = ["#2C5F2D" if d == "predicted_high" else "#7A9E5C" for d in plot["direction"]]

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=180)
    bars = ax.bar(plot["label"], plot["correct_end_rate"], color=colors, width=0.68)
    ax.axhline(0.5, color="#999999", linewidth=1, linestyle="--")
    ax.set_ylim(0, 1)
    ax.set_ylabel("真实高/低端命中比例")
    ax.set_title("Top-K / Bottom-K 初筛：两端样本更适合优先判断")
    ax.grid(axis="y", alpha=0.22)
    for bar, value in zip(bars, plot["correct_end_rate"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_markdown(summary: pd.DataFrame, out_path: Path) -> None:
    top20 = summary[(summary["strategy"] == "Top 20%") & (summary["direction"] == "predicted_high")].iloc[0]
    bottom20 = summary[(summary["strategy"] == "Bottom 20%") & (summary["direction"] == "predicted_low")].iloc[0]
    diff = top20["mean_true_nute"] - bottom20["mean_true_nute"]

    table_cols = [
        "strategy",
        "direction",
        "coverage",
        "selected_n",
        "true_high_rate",
        "true_low_rate",
        "mean_true_nute",
        "mean_nute_minus_overall",
    ]
    table = summary[table_cols].copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda x: f"{x:.3f}")
    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in table.to_numpy()]

    md = [
        "# Top-K / Bottom-K NUtE Screening Analysis (6.11 corrected)",
        "",
        "This analysis uses the overfit-controlled `select80_svm_linear_c0p1` high/low model and only the test split predictions.",
        "It is intended to support the screening interpretation, not to replace the formal fixed group split metrics.",
        "",
        "## Key Takeaways",
        "",
        f"- Top 20% predicted-high samples have true high rate `{top20['true_high_rate']:.3f}` and mean true NUtE `{top20['mean_true_nute']:.3f}`.",
        f"- Bottom 20% predicted-low samples have true low rate `{bottom20['true_low_rate']:.3f}` and mean true NUtE `{bottom20['mean_true_nute']:.3f}`.",
        f"- The mean true NUtE difference between Top 20% and Bottom 20% is `{diff:.3f}`.",
        "- Interpretation: the model is more useful for prioritizing high/low-end materials than for assigning every middle sample with high certainty.",
        "",
        "## Summary Table",
        "",
        header,
        sep,
        *rows,
        "",
        "## Reporting Sentence",
        "",
        "When only the most confidently ranked samples are used for screening, the two ends show clearer NUtE separation; middle samples should be treated as uncertain and kept for follow-up laboratory measurement.",
        "",
    ]
    out_path.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PRED_PATH)
    summary = analyze_top_bottom(df)
    summary_path = OUT_DIR / "topk_bottomk_screening_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    fig_path = OUT_DIR / "topk_bottomk_screening.png"
    make_plot(summary, fig_path)
    md_path = OUT_DIR / "TOPK_BOTTOMK_SCREENING_611.md"
    write_markdown(summary, md_path)
    payload = {
        "source": str(PRED_PATH.relative_to(ROOT)),
        "summary_csv": str(summary_path.relative_to(ROOT)),
        "figure": str(fig_path.relative_to(ROOT)),
        "markdown": str(md_path.relative_to(ROOT)),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
