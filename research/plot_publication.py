"""Render the final accuracy and Pareto figures from frozen aggregates."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BUDGETS = ("2048", "4096", "8192", "12288")
MODELS = {"qwen05": "Qwen2.5-0.5B BF16", "qwen17": "Qwen3-1.7B 4-bit"}
STYLES = {
    "unmanaged": ("Unmanaged", "#384b63", "o", "--"),
    "automatic": ("Automatic", "#8c542d", "^", "-."),
    "model_driven": ("Model-driven", "#794d87", "D", ":"),
    "instructions": ("Instructions only", "#555555", "v", "-"),
    "optimized": ("Optimized", "#007d78", "s", "-"),
    "bm25": ("BM25", "#446c1d", "X", "--"),
    "no_trim": ("Full budget", "#376995", "<", "-"),
    "no_instructions": ("Base instructions", "#a45d00", "P", "-"),
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
    }
)


def save(fig, name, handles, columns):
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=columns,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
        columnspacing=1.25,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0.20, 1, 0.98), w_pad=1)
    fig.savefig(
        HERE / "figures" / name,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def plot_accuracy(rows):
    arms = (
        "unmanaged",
        "automatic",
        "model_driven",
        "bm25",
        "optimized",
        "no_instructions",
    )
    positions = range(len(BUDGETS))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True)
    upper = max(
        100 * float(rows[m, p, b]["accuracy"])
        for m in MODELS
        for p in arms
        for b in BUDGETS
    )
    top = 5 * (int(upper / 5) + 1)
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        for arm in arms:
            name, color, marker, style = STYLES[arm]
            points = [
                100 * float(rows[model, arm, budget]["accuracy"]) for budget in BUDGETS
            ]
            ax.plot(
                positions,
                points,
                label=name,
                color=color,
                marker=marker,
                linestyle=style,
                lw=1.45,
                ms=5,
                zorder=4 if arm == "optimized" else 3,
            )
        ax.set(
            title=title,
            xticks=list(positions),
            xticklabels=("2K", "4K", "8K", "12K"),
            xlabel="Context budget",
            ylim=(0, top),
            yticks=range(0, top + 1, 5),
        )
        ax.grid(axis="y", color=".87", lw=0.6)
    axes[0].set_ylabel("Exact match (%)")
    save(fig, "extension_accuracy.pdf", axes[0].get_legend_handles_labels()[0], 3)


def plot_pareto(rows, frontier):
    models = {**MODELS, "pooled": "Pooled"}
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharex=True, sharey=True)
    top = 100 * max(
        float(rows[m, a, "all"]["accuracy"]) for m in models for a in STYLES
    )
    for ax, (model, title) in zip(axes, models.items(), strict=True):
        points = {}
        selected = frontier[f"{model}:all"]
        for arm, (name, color, marker, _) in STYLES.items():
            row = rows[model, arm, "all"]
            tokens = int(row["input_tokens"]) + int(row["output_tokens"])
            x, y = tokens / int(row["n"]) / 1000, 100 * float(row["accuracy"])
            points[arm] = (x, y)
            ax.scatter(
                x,
                y,
                label=name,
                color=color,
                marker=marker,
                s=41 if arm in selected else 24,
                zorder=3,
            )
        x, y = zip(*sorted({points[arm] for arm in selected}))
        ax.step(x, y, where="post", color=".25", lw=1, ls="--", zorder=2)
        ax.set(title=title, xlabel="Logical tokens/task (k)", ylim=(0, top * 1.12))
        ax.grid(color=".87", lw=0.6)
    axes[0].set_ylabel("Exact match (%)")
    save(fig, "extension_pareto.pdf", axes[0].get_legend_handles_labels()[0], 4)


def plot_diagnostics(rows):
    arms = ("unmanaged", "automatic", "model_driven", "bm25", "optimized")
    plots = (
        ("(a) Full support (%)", "full_retention", 100),
        ("(b) Grounded exact (%)", "grounded", 100 / 384),
        ("(c) Runtime (s)", "mean_amortized", 1),
        ("(d) Peak MLX (GiB)", "peak_gib", 1),
    )
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.92), sharey=True)
    positions = range(len(arms))
    for ax, (title, key, scale) in zip(axes, plots, strict=True):
        vals = [float(rows["pooled", arm, "all"][key]) * scale for arm in arms]
        colors = [STYLES[arm][1] for arm in arms]
        ax.barh(positions, vals, color=colors, height=0.56, zorder=3)
        ax.set(
            title=title,
            yticks=list(positions),
            xlim=(0, 100 if key == "full_retention" else None),
        )
        ax.grid(axis="x", color=".87", lw=0.6)
    axes[0].set_yticklabels([STYLES[arm][0] for arm in arms])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.9)
    fig.savefig(
        HERE / "figures" / "extension_diagnostics.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def main():
    (HERE / "figures").mkdir(exist_ok=True)
    with (HERE / "results.csv").open(newline="") as handle:
        rows = {(r["model"], r["arm"], r["subset"]): r for r in csv.DictReader(handle)}
    frontier = json.loads((HERE / "results.json").read_text())["frontier"]
    plot_accuracy(rows)
    plot_pareto(rows, frontier)
    plot_diagnostics(rows)


if __name__ == "__main__":
    main()
