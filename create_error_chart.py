"""Create a standalone error chart for the PhoBERT fine-tune evaluation."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
MATRIX = ROOT / "outputs" / "phobert_confusion_matrix.csv"
OUTPUT = ROOT / "outputs" / "phobert_error_chart.png"


def load_matrix() -> tuple[list[str], list[list[int]]]:
    with MATRIX.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    labels = rows[0][1:]
    values = [[int(value) for value in row[1:]] for row in rows[1:]]
    return labels, values


def main() -> None:
    labels, matrix = load_matrix()
    totals = [sum(row) for row in matrix]
    correct = [matrix[i][i] for i in range(len(labels))]
    errors = [total - hit for total, hit in zip(totals, correct)]
    error_rates = [error / total * 100 for error, total in zip(errors, totals)]
    overall_errors = sum(errors)
    overall_total = sum(totals)

    plt.rcParams["font.family"] = "Times New Roman"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Biểu đồ sai số PhoBERT fine-tune",
        fontsize=19,
        fontweight="bold",
        color="#16213E",
        y=0.98,
    )

    colors = ["#F26419", "#E63946", "#C62828"]
    bars = axes[0].bar(labels, errors, color=colors, width=0.58)
    axes[0].set_title("Số câu dự đoán sai theo nhãn", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Số câu bị dự đoán sai", fontsize=11)
    axes[0].set_xlabel("Nhãn thật", fontsize=11)
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].set_axisbelow(True)
    axes[0].spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, errors):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 2, str(value), ha="center", fontweight="bold")

    bars = axes[1].bar(labels, error_rates, color=colors, width=0.58)
    axes[1].set_title("Tỷ lệ sai theo từng nhãn", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Tỷ lệ sai (%)", fontsize=11)
    axes[1].set_xlabel("Nhãn thật", fontsize=11)
    axes[1].set_ylim(0, max(error_rates) * 1.22)
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].set_axisbelow(True)
    axes[1].spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, error_rates):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 1.1, f"{value:.2f}%", ha="center", fontweight="bold")

    fig.text(
        0.5,
        0.035,
        f"Tổng sai: {overall_errors}/{overall_total} câu ({overall_errors / overall_total * 100:.2f}%)  |  NEU sai {errors[2]}/{totals[2]} câu",
        ha="center",
        fontsize=11,
        color="#333333",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
