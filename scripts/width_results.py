"""Publish the controlled results for HiTSKT with Causal Linear Attention."""

import argparse, csv, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.summarize_linear import export, load
from scripts.tune_linear import DATASETS, NAME

LABELS = dict(zip(DATASETS, ["ASSIST2012", "Junyi", "EdNet-KT1"]))
COLORS = ["#036a75", "#b45017", "#5846a6"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    w = a.stage
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    old = Path("reports/linear-stage/results")
    base = [r for r in load(old / "full.json") if r["status"] != "REUSED_ABLATION"]
    hist = load(old / "epochs.json")
    for r in base:
        r["status"] = "REUSED_FULL"
    new = []
    for f in sorted(w.glob("*/result.json")):
        r = load(f)
        if r["status"] != "COMPLETE":
            continue
        r["source"] = str(f.parent)
        with (f.parent / "metrics.csv").open() as stream:
            rows = [
                dict(
                    dataset=r["dataset"],
                    experiment_id=r["experiment_id"],
                    split=x["split"],
                    epoch=int(x["epoch"]),
                    roc_auc=float(x["roc_auc"]),
                    loss=float(x["loss"]),
                    targets=int(x["targets"]),
                )
                for x in csv.DictReader(stream)
            ]
        assert {x["split"] for x in rows} == {"train", "validation"} and len(
            rows
        ) == 2 * r["epochs"]
        best = max(
            (x for x in rows if x["split"] == "validation"), key=lambda x: x["roc_auc"]
        )
        assert (best["epoch"], best["roc_auc"], best["loss"]) == (
            r["best_epoch"],
            r["best_validation_auc"],
            r["validation_loss"],
        )
        assert r["epochs"] == r["epoch_ceiling"] or r["epochs"] == r["best_epoch"] + 5
        conf = load(Path("experiments/hitskt") / r["dataset"] / "full/config.json")
        factor = "width" if "-width-" in r["experiment_id"] else "learning_rate"
        for key in [
            "learning_rate",
            "width",
            "dropout",
            "heads",
            "feedforward_width",
            "maximum_batch_size",
            "seed",
            "token_budget",
            "bucket_size",
            "workers",
            "history_sessions",
            "epoch_ceiling",
            "optimizer",
            "weight_decay",
            "action_layers",
            "session_layers",
            "decoder_layers",
            "correct_layers",
        ]:
            if key != factor:
                assert r[key] == conf[key], key
        stats = load(
            Path("experiments/hitskt") / r["dataset"] / "full/dataset_stats.json"
        )
        assert all(x["targets"] == stats["target_counts"][x["split"]] for x in rows)
        hist.extend(rows)
        new.append(r)
    controls = {
        d: next(r for r in base if r["experiment_id"] == d + "-default")
        for d in DATASETS
    }
    allrows = base + new
    export(out, "completed", allrows)
    hist = [
        x for x in hist if x["experiment_id"] in {r["experiment_id"] for r in allrows}
    ]
    export(out, "epochs", hist)
    probes = [load(f) for f in sorted(w.glob("probe-*.json"))]
    export(out, "feasibility", probes)
    widths = []
    for d in DATASETS:
        for x in (32, 64, 128, 256):
            r = next(
                (
                    r
                    for r in allrows
                    if r["dataset"] == d
                    and r["width"] == x
                    and r["learning_rate"] == controls[d]["learning_rate"]
                ),
                None,
            )
            if r is None:
                probe = next(m for m in probes if m["dataset"] == d and m["width"] == x)
                r = dict(
                    dataset=d,
                    width=x,
                    experiment_id=d + "-width-" + str(x),
                    status=(
                        "FAILED_PREFLIGHT_OOM"
                        if probe["status"] == "OOM"
                        else "PENDING_BUDGET"
                    ),
                    parameters=probe["parameters"],
                )
            widths.append(r)
        export(out, d + "-width", [r for r in widths if r["dataset"] == d])
    export(out, "width", widths)
    rates = []
    for lr in (1e-5, 5e-5, 1e-4, 5e-4, 0.001, 0.005):
        rates.append(
            next(
                (
                    r
                    for r in allrows
                    if r["dataset"] == "assist2012"
                    and r["width"] == 256
                    and r["learning_rate"] == lr
                ),
                dict(
                    dataset="assist2012",
                    width=256,
                    learning_rate=lr,
                    status="PENDING_BUDGET",
                ),
            )
        )
    export(out, "assist2012-lr", rates)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.formatter.useoffset": False,
        }
    )

    def save(fig, title, foot, stem):
        fig.suptitle(
            NAME + "   /   " + title, x=0.045, ha="left", weight="bold", fontsize=14
        )
        fig.text(0.045, 0.025, foot, color="#475569", size=9)
        fig.tight_layout(rect=(0.015, 0.075, 0.99, 0.95))
        for ext in ("png", "pdf"):
            fig.savefig(out / (stem + "." + ext), dpi=320)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
    for ax, d, c in zip(axes, DATASETS, COLORS):
        rows = [r for r in widths if r["dataset"] == d]
        vals = [r.get("best_validation_auc", np.nan) for r in rows]
        ax.set_xticks(range(4), [str(r["width"]) for r in rows])
        ax.set_xlim(-0.5, 3.5)
        ax.plot(vals, color=c, marker="o")
        ax.set_ylim(np.nanmin(vals) - 0.001, np.nanmax(vals) + 0.0013)
        ax.set_title(LABELS[d])
        ax.grid(axis="y", alpha=0.18)
        for i, (r, v) in enumerate(zip(rows, vals)):
            if np.isfinite(v):
                ax.annotate(
                    f"{v:.6f}",
                    (i, v),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            else:
                ax.text(
                    i,
                    0.5,
                    "OOM" if "OOM" in r["status"] else "Pending",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    color="#6b7280",
                )
    axes[0].set_ylabel("Best validation ROC-AUC")
    save(
        fig,
        "Embedding dimension",
        "Seed 42. Panels use separate y-scales. Missing runs have no score. OOM = insufficient GPU memory in the training probe.",
        "width",
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_xscale("log")
    ax.set_xticks(
        [r["learning_rate"] for r in rates], [f"{r['learning_rate']:g}" for r in rates]
    )
    ax.minorticks_off()
    ax.set_xlim(6e-6, 0.009)
    ax.grid(axis="y", alpha=0.18)
    ax.set_ylabel("Best validation ROC-AUC")
    ax.plot(
        [r["learning_rate"] for r in rates],
        [r.get("best_validation_auc", np.nan) for r in rates],
        marker="o",
        color=COLORS[0],
    )
    ax.margins(y=0.26)
    for r in rates:
        x = r["learning_rate"]
        if "best_validation_auc" in r:
            v = r["best_validation_auc"]
            ax.annotate(
                f"{v:.6f}",
                (x, v),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
            )
        else:
            ax.text(
                x,
                0.48,
                "Pending",
                transform=ax.get_xaxis_transform(),
                ha="center",
                color="#6b7280",
            )
    save(
        fig,
        "ASSIST2012 learning rate",
        "Adam learning rate (log scale). Width 256, dropout 0.10, batch cap 64. Reference LR 0.00005.",
        "assist2012-lr",
    )
    panels = [[r for r in widths if r["dataset"] == d] for d in DATASETS] + [rates]
    for metric in ("roc_auc", "loss"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for j, (ax, subset) in enumerate(zip(axes.flat, panels)):
            for r, color in zip(
                subset,
                ["#116871", "#c25719", "#5545ae", "#1e609d", "#b53154", "#568007"],
            ):
                if "epochs" not in r:
                    continue
                label = str(r["width"]) if j < 3 else f"{r['learning_rate']:g}"
                for split, style in [("train", "--"), ("validation", "-")]:
                    seq = [
                        x
                        for x in hist
                        if x["experiment_id"] == r["experiment_id"]
                        and x["split"] == split
                    ]
                    ax.plot(
                        [x["epoch"] for x in seq],
                        [x[metric] for x in seq],
                        linestyle=style,
                        color=color,
                        alpha=0.7 if split == "train" else 1,
                        label=label if split == "validation" else None,
                    )
            ax.set_title(
                (list(LABELS.values())[j] + " widths")
                if j < 3
                else "ASSIST2012 learning rates"
            )
            ax.legend(ncol=2, fontsize=9)
            ax.grid(alpha=0.18)
        save(
            fig,
            "ROC-AUC by epoch" if metric == "roc_auc" else "BCE by epoch",
            "Solid = validation. Dashed = training. Only completed runs shown. The ASSIST2012 reference appears in both comparisons.",
            metric,
        )
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    ordered = [r for subset in panels[:3] for r in subset if "epochs" in r] + [
        r for r in rates if r["status"] == "COMPLETE"
    ]
    for ax, key, unit, title in zip(
        axes,
        ["training_seconds", "peak_allocated"],
        [3600, 2**30],
        ["Time (hours)", "Peak allocated GPU memory (GiB)"],
    ):
        vals = [(r[key] or 0) / unit for r in ordered]
        bars = ax.barh(
            range(len(vals)),
            vals,
            color=[COLORS[DATASETS.index(r["dataset"])] for r in ordered],
        )
        ax.set_yticks(
            range(len(vals)),
            [
                LABELS[r["dataset"]]
                + (
                    f"  LR {r['learning_rate']:g}"
                    if "-lr-" in r["experiment_id"]
                    else f"  width {r['width']}"
                )
                for r in ordered
            ],
        )
        ax.bar_label(
            bars, labels=[f"{v:.2f}" if v else "unrecorded" for v in vals], padding=3
        )
        ax.margins(x=0.18)
        ax.set_title(title)
    save(
        fig,
        "Resources",
        "Reused baseline times can include checkpoint I/O and final evaluation. Blank historical memory measurements are labelled.",
        "resources",
    )


if __name__ == "__main__":
    main()
