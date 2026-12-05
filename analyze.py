"""Tables and plots from results/ (written by run_experiments.py and sweep.py).

    python3 analyze.py --results results --figures report/figures

Prints markdown tables and writes results/summary.md plus four PNG figures.
"""

import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONFIGS = ["baseline", "task", "content", "both"]
NAMES = {"baseline": "Baseline", "task": "Task reuse", "content": "Content reuse", "both": "Both"}
COLORS = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "both": "#f2a600"}
METRICS = ["passed", "reused", "tool_calls", "requests", "input_tokens", "seconds"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def first_tasks(dataset, limit):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assignment2", "datasets", dataset, "env", "incoming")
    tasks = []
    for name in os.listdir(folder):
        with open(os.path.join(folder, name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return {t["tid"] for t in sorted(tasks, key=lambda t: t["seq"])[:limit]}


def load(results, limit=None):
    """Rows per (config, dataset); with `limit`, only the first `limit` tasks of each stream."""
    rows = defaultdict(list)   # (config, dataset) -> rows
    for config in CONFIGS:
        folder = os.path.join(results, config)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                kept = [json.loads(line) for line in handle]
            if limit:
                wanted = first_tasks(name[:-6], limit)
                kept = [r for r in kept if r["tid"] in wanted]
            rows[config, name[:-6]] = [r for r in kept if not r.get("error")]
    return rows


def totals(rows):
    t = {m: sum(r.get(m, 0) or 0 for r in rows) for m in METRICS}
    t["n"] = len(rows)
    t["overhead"] = sum((r.get("policy") or {}).get("seconds", 0) + (r.get("content") or {}).get("seconds", 0)
                        for r in rows)
    t["chars_in"] = sum((r.get("content") or {}).get("chars_in", 0) for r in rows)
    t["chars_out"] = sum((r.get("content") or {}).get("chars_out", 0) for r in rows)
    t["errors"] = sum(1 for r in rows if r.get("error"))
    return t


def tables(rows, datasets):
    lines = ["## Overall (%d datasets)" % len(datasets), "",
             "| Config | Accuracy | Reused | Tool calls | Model requests | Input tokens | Time (s) | MinHash overhead (s) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    base = None
    for config in CONFIGS:
        all_rows = [r for d in datasets for r in rows.get((config, d), [])]
        if not all_rows:
            continue
        t = totals(all_rows)
        base = base or t
        lines.append("| %s | %.1f%% | %d | %d | %d | %s (%+.0f%%) | %.0f | %.2f |" % (
            NAMES[config], 100 * t["passed"] / t["n"], t["reused"], t["tool_calls"], t["requests"],
            format(t["input_tokens"], ","), 100 * (t["input_tokens"] / base["input_tokens"] - 1),
            t["seconds"], t["overhead"]))
    lines += ["", "## Per dataset: accuracy / input tokens (thousands) / tool calls", "",
              "| Dataset | " + " | ".join(NAMES[c] for c in CONFIGS) + " |", "|---|" + "---:|" * len(CONFIGS)]
    for d in datasets:
        cells = []
        for c in CONFIGS:
            t = totals(rows.get((c, d), []))
            cells.append("%.0f%% / %.0fk / %d" % (100 * t["passed"] / t["n"], t["input_tokens"] / 1000,
                                                    t["tool_calls"]) if t["n"] else "-")
        lines.append("| %s | %s |" % (d, " | ".join(cells)))
    return "\n".join(lines)


def plot_tradeoff(rows, datasets, path):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for c in CONFIGS:
        all_rows = [r for d in datasets for r in rows.get((c, d), [])]
        if not all_rows:
            continue
        t = totals(all_rows)
        x, y = t["input_tokens"] / 1e6, 100 * t["passed"] / t["n"]
        ax.scatter([x], [y], s=70, color=COLORS[c], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(NAMES[c], (x, y), textcoords="offset points", xytext=(8, 4), color="#191919")
    ax.set_ylim(80, 100)
    ax.set_xlim(left=0)
    ax.set_xlabel("Total input tokens (millions)")
    ax.set_ylabel("Verified accuracy (%)")
    ax.set_title("Efficiency vs correctness", loc="left", color="#191919")
    ax.grid(color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_datasets(rows, datasets, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    width = 0.2
    for k, c in enumerate(CONFIGS):
        values = [totals(rows.get((c, d), []))["input_tokens"] / 1e3 for d in datasets]
        ax.bar([i + (k - 1.5) * width for i in range(len(datasets))], values, width * 0.9,
               color=COLORS[c], label=NAMES[c])
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_ylabel("Input tokens (thousands)")
    ax.set_title("Input tokens per dataset", loc="left", color="#191919")
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    ax.set_title("Input tokens per dataset", loc="left", color="#191919", pad=30)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sweep(sweep, path):
    datasets = sorted({r["dataset"] for r in sweep}, key=[r["dataset"] for r in sweep].index)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
    for ax, validate in zip(axes, (False, True)):
        for name, color in (("tickets", "#257de0"), ("docs", "#f47230"), ("hosts", "#00b894")):
            if name not in datasets:
                continue
            pts = [r for r in sweep if r["dataset"] == name and r["validate"] == validate and r["threshold"]]
            xs = [r["threshold"] for r in pts]
            ax.plot(xs, [r["reused"] - r["wrong"] for r in pts], color=color, linewidth=2, label="%s correct" % name)
            ax.plot(xs, [r["wrong"] for r in pts], color=color, linewidth=2, linestyle="--", label="%s wrong" % name)
        ax.set_title("Similarity + field validation" if validate else "Similarity only", loc="left", color="#191919")
        ax.set_xlabel("Similarity threshold")
        ax.grid(color="#e6e6e6", linewidth=0.6)
    axes[0].set_ylabel("Reused tasks")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_overhead(rows, datasets, path):
    base = {d: totals(rows.get(("baseline", d), [])) for d in datasets}
    fig, ax = plt.subplots(figsize=(5, 3.2))
    labels, overhead, saved = [], [], []
    for c in CONFIGS[1:]:
        t = [totals(rows.get((c, d), [])) for d in datasets]
        if not any(x["n"] for x in t):
            continue
        labels.append(NAMES[c])
        overhead.append(sum(x["overhead"] for x in t))
        saved.append(sum(base[d]["seconds"] - x["seconds"] for d, x in zip(datasets, t)))
    xs = range(len(labels))
    ax.bar([x - 0.2 for x in xs], overhead, 0.36, color="#ec4647", label="MinHash overhead")
    ax.bar([x + 0.2 for x in xs], saved, 0.36, color="#008a17", label="Time saved vs baseline")
    ax.set_xticks(list(xs), labels)
    ax.set_yscale("log")
    ax.set_ylabel("Seconds, all tasks (log scale)")
    ax.set_title("Overhead vs savings", loc="left", color="#191919")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--results", default=os.path.join(here, "results"))
    parser.add_argument("--limit", type=int, default=None, help="first N tasks of each stream")
    parser.add_argument("--figures", default=os.path.join(here, "report", "figures"))
    args = parser.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    rows = load(args.results, args.limit)
    datasets = sorted({d for _, d in rows})
    text = tables(rows, datasets) if rows else ""
    if rows:
        plot_tradeoff(rows, datasets, os.path.join(args.figures, "tradeoff.png"))
        plot_datasets(rows, datasets, os.path.join(args.figures, "datasets.png"))
        plot_overhead(rows, datasets, os.path.join(args.figures, "overhead.png"))
    sweep_path = os.path.join(args.results, "sweep.json")
    if os.path.exists(sweep_path):
        with open(sweep_path, encoding="utf-8") as handle:
            plot_sweep(json.load(handle), os.path.join(args.figures, "threshold.png"))
    with open(os.path.join(args.results, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
