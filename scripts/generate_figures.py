"""Draw the paper's three figures from output/numbers.json only (no value is written by hand here).

python3 -I scripts/generate_figures.py [numbers.json] [output dir]
Each figure function returns the values it drew, so that tests/test_figures.py can check them against numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXAMS = range(112, 120)
SERIES = (("raw", "Raw"), ("v3", "v3 Prompt"), ("sc3", "SC3"))
PARTS = (("required", "Mandatory Questions"), ("general", "General Questions"))
PRECISION_119 = (("v3", "BF16 (main run)"), ("v3_quant_test", "BF16 (run used in the original version)"),
                 ("q4km_cuda_aws_run1", "Q4_K_M (CUDA)"), ("q4km_mps", "Q4_K_M (Apple, Metal)"))
COLORS = {"required": ("#9ecae1", "#4292c6", "#084594"), "general": ("#a1d99b", "#41ab5d", "#005a32")}
NAMES = ("figure1_accuracy_by_year.png", "figure2_sc3_minus_v3.png", "figure3_precision_119th.png")
STYLE = {"font.size": 10, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"}
PNG_META = {"Software": None}  # no version string in the file


def value(numbers: dict, name: str) -> float:
    if name not in numbers:
        raise SystemExit(f"FAIL: {name} is not in numbers.json")
    return numbers[name]


def limits(values: list, pad: float) -> tuple:
    return np.floor(min(values) - pad), np.ceil(max(values) + pad)


def figure1(numbers: dict, path: Path) -> dict:
    """accuracy of the three conditions in each examination, required and general parts"""
    drawn = {}
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    x, width = np.arange(len(EXAMS)), 0.25
    for ax, (part, title) in zip(axes, PARTS):
        drawn[part] = {}
        for k, (series, label) in enumerate(SERIES):
            ys = [value(numbers, f"acc.{series}.{exam}.{part}.pct") for exam in EXAMS]
            drawn[part][series] = ys
            ax.bar(x + (k - 1) * width, ys, width, label=label, color=COLORS[part][k], edgecolor="white")
        low, high = limits([y for ys in drawn[part].values() for y in ys], 5)
        ax.set_ylim(low, high + 4)  # room for the legend above the bars
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(title)
        ax.legend(loc="upper left", ncol=3, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xlabel("Examination")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(e) for e in EXAMS])
    fig.suptitle("Figure 1. Accuracy across eight examinations", fontsize=12, y=0.98)
    fig.tight_layout()
    fig.savefig(path, metadata=PNG_META)
    plt.close(fig)
    return drawn


def figure2(numbers: dict, path: Path) -> dict:
    """SC3 minus v3 in each examination: general part on x, required part on y"""
    gen = [value(numbers, f"sc3_vs_v3.{exam}.general.delta_pp") for exam in EXAMS]
    req = [value(numbers, f"sc3_vs_v3.{exam}.required.delta_pp") for exam in EXAMS]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(gen, req, c="#4292c6", s=120, edgecolors="black", linewidth=0.8, zorder=5)
    for exam, gx, ry in zip(EXAMS, gen, req):
        ax.annotate(str(exam), (gx, ry), textcoords="offset points", xytext=(8, 5), fontsize=9)
    ax.axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    ax.axvline(0, color="gray", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("General questions: SC3 minus v3 (percentage points)")
    ax.set_ylabel("Mandatory questions: SC3 minus v3 (percentage points)")
    ax.set_title("Figure 2. Change from v3 to SC3 in each examination")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, metadata=PNG_META)
    plt.close(fig)
    return {"general": gen, "required": req}


def figure3(numbers: dict, path: Path) -> dict:
    """the 119th examination with the v3 prompt at two numerical precisions"""
    drawn = {s: [value(numbers, f"acc.{s}.119.{part}.pct") for part, _ in PARTS] for s, _ in PRECISION_119}
    fig, ax = plt.subplots(figsize=(8, 5))
    x, width = np.arange(len(PARTS)), 0.2
    colors = ("#08519c", "#4292c6", "#9ecae1", "#deebf7")
    for k, (series, label) in enumerate(PRECISION_119):
        ax.bar(x + (k - 1.5) * width, drawn[series], width, label=label, color=colors[k], edgecolor="black", linewidth=0.5)
    ax.set_ylim(*limits([y for ys in drawn.values() for y in ys], 8))
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Figure 3. Numerical precision and the 119th examination (v3 prompt)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Mandatory", "General"])
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, metadata=PNG_META)
    plt.close(fig)
    return drawn


def draw_all(numbers: dict, out_dir: Path) -> dict:
    plt.rcParams.update(STYLE)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {name: fn(numbers, out_dir / name) for fn, name in zip((figure1, figure2, figure3), NAMES)}


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "output" / "numbers.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "output"
    draw_all(json.loads(src.read_text(encoding="utf-8")), out)
    print(f"OK: {len(NAMES)} figures written to {out}")


if __name__ == "__main__":
    main()
