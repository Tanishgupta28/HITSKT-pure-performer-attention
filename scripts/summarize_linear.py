"""Export validation results for HiTSKT with Causal Linear Attention."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.tune_linear import NAME, GRID, DATASETS


def load(path):
    return json.loads(path.read_text())


def export(dest, name, rows):
    (dest / f"{name}.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    with (dest / f"{name}.csv").open("x") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def historical(root, d, variant):
    plain = variant == "default"
    run = (
        Path("experiments/hitskt") / d / "full"
        if plain
        else Path("report_graphs/ablation/evidence") / d / "no_dropout"
    )
    if plain and d == "assist2012":
        run = root / "assist2012-reproduction"
    cfg = load(run / "config.json")
    final = load(run / "final_results.json")
    assert (run / "_SUCCESS").exists()
    alloc = reserved = None
    if not plain:
        logs = [
            json.loads(line)
            for line in (run / "training.jsonl").read_text().splitlines()
        ]
        measurements = [
            r[key]
            for r in logs
            for key in ("train_measurement", "validation_measurement")
            if key in r
        ]
    elif d == "assist2012":
        measurements = [
            json.loads(line)
            for line in (root / "train.log").read_text().splitlines()
            if '"epoch_metrics"' in line
        ]
    else:
        measurements = []
    if measurements:
        alloc = max(r["peak_cuda_allocated_bytes"] for r in measurements)
        reserved = max(r["peak_cuda_reserved_bytes"] for r in measurements)
    ck = run / "best_model.pt"
    return run, dict(
        model=NAME,
        dataset=d,
        experiment_id=d + "-" + variant,
        status="REUSED" if plain else "REUSED_ABLATION",
        **{
            k: cfg[k]
            for k in [*GRID, "seed", "heads", "feedforward_width", "epoch_ceiling"]
        },
        best_epoch=final["best_epoch"],
        epochs=final["epochs_completed"],
        best_validation_auc=final["best_validation_auc"],
        parameters=final["trainable_parameters"],
        checkpoint=str(ck) if ck.exists() else None,
        training_seconds=final["runtime_seconds"],
        peak_allocated=alloc,
        peak_reserved=reserved,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    dest = a.dest
    dest.mkdir(parents=True, exist_ok=False)
    full = []
    pilots = [load(f) for f in sorted(a.stage.glob("pilot-*.json"))]
    replays = []
    for f in sorted(a.stage.glob("*/result.json")):
        result = load(f)
        if "delta" in result:
            replays.append(
                {
                    "run": f.parent.name,
                    "dataset": result["dataset"],
                    "verified": result["verified"],
                    "hash_match": result["before"] == result["after"],
                    "sha256": result["after"],
                    **result["metrics"],
                    **{"delta_" + k: v for k, v in result["delta"].items()},
                    "seconds": result["seconds"],
                    "peak_allocated": result["peak_allocated"],
                    "peak_reserved": result["peak_reserved"],
                }
            )
    if replays:
        export(dest, "replays", replays)
    if (a.stage / "smoke.jsonl").exists():
        export(
            dest,
            "smoke",
            [
                json.loads(line)
                for line in (a.stage / "smoke.jsonl").read_text().splitlines()
            ],
        )
    for db in a.stage.glob("optuna-*/study.db"):
        import optuna

        study = optuna.load_study(
            study_name=load(db.parent / "study.json")["config"]["dataset"],
            storage="sqlite:///" + str(db.resolve()),
        )
        export(
            dest,
            db.parent.name,
            [
                dict(
                    number=t.number,
                    dataset=study.study_name,
                    status=t.state.name,
                    **t.params,
                    objective=t.value,
                    intermediate=t.intermediate_values,
                    **t.user_attrs,
                )
                for t in study.trials
            ],
        )
    history = []
    runs = [
        historical(a.stage.parent, d, v)
        for d in DATASETS
        for v in ("default", "no_dropout")
    ]
    for path in sorted(a.stage.rglob("result.json")):
        row = load(path)
        if row.get("model") != NAME:
            continue
        if row["status"] == "COMPLETE":
            runs.append((path.parent, row))
        else:
            pilots.append(row)
    for path, row in runs:
        with (path / "metrics.csv").open() as f:
            records = [
                dict(
                    dataset=row["dataset"],
                    experiment_id=row["experiment_id"],
                    split=r["split"],
                    epoch=int(r["epoch"]),
                    loss=float(r["loss"]),
                    roc_auc=float(r["roc_auc"]),
                    targets=int(r["targets"]),
                )
                for r in csv.DictReader(f)
                if r["split"] in ("train", "validation")
            ]
        best = max(
            (x for x in records if x["split"] == "validation"),
            key=lambda x: x["roc_auc"],
        )
        assert (
            best["epoch"] == row["best_epoch"]
            and best["roc_auc"] == row["best_validation_auc"]
        )
        row["validation_loss"] = best["loss"]
        row["source"] = str(path)
        full.append(row)
        history.extend(records)
    export(dest, "full", full)
    export(dest, "epochs", history)
    if pilots:
        export(dest, "pilots_and_incomplete", pilots)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )

    def save(fig, name, title, caption):
        fig.suptitle(
            NAME + "   /   " + title, fontsize=14, weight="bold", x=0.06, ha="left"
        )
        fig.text(0.06, 0.02, caption, fontsize=9, color="#445367")
        fig.tight_layout(rect=(0.025, 0.07, 0.995, 0.97))
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"{name}.{ext}", dpi=320)
        plt.close(fig)

    colors = ["#006f80", "#ae4816", "#464196"]
    labels = ["ASSIST2012", "Junyi", "EdNet-KT1"]
    for key, title in zip(
        GRID,
        [
            "Embedding dimension",
            "Adam learning rate",
            "Dropout rate",
            "Training batch cap",
        ],
    ):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, d, label, color in zip(axes, DATASETS, labels, colors):
            ref = next(r for r in full if r["experiment_id"] == d + "-default")
            rows = sorted(
                [
                    r
                    for r in full
                    if r["dataset"] == d
                    and all(r[k] == ref[k] for k in GRID if k != key)
                ],
                key=lambda x: x[key],
            )
            ax.set_title(label)
            xs = [r[key] for r in rows]
            ys = [r["best_validation_auc"] for r in rows]
            ax.plot(xs, ys, "o-", color=color)
            ax.set_xticks(xs, [f"{x:g}" for x in xs])
            for x, y in zip(xs, ys):
                ax.annotate(
                    f"{y:.5f}",
                    (x, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            ax.set_ylim(min(ys) - 0.001, max(ys) + 0.0015)
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.grid(axis="y", alpha=0.18)
            ax.margins(x=0.17)
        axes[0].set_ylabel("Best validation ROC-AUC")
        save(
            fig,
            key,
            title,
            "Full runs only. A single point is the reference configuration. No comparison is inferred from one setting.",
        )
    for metric, caption in (("loss", "Binary cross-entropy"), ("roc_auc", "ROC-AUC")):
        fig, axes = plt.subplots(
            (len(full) + 2) // 3,
            3,
            figsize=(13, 3 * ((len(full) + 2) // 3)),
            squeeze=False,
        )
        for ax, r in zip(axes.flat, full):
            for split, color in zip(["train", "validation"], colors):
                seq = [
                    x
                    for x in history
                    if x["experiment_id"] == r["experiment_id"] and x["split"] == split
                ]
                ax.plot(
                    [x["epoch"] for x in seq],
                    [x[metric] for x in seq],
                    color=color,
                    label=split,
                )
            ax.axvline(r["best_epoch"], color="#45505b", ls=":", lw=1)
            ax.set_title(r["experiment_id"], fontsize=10)
            ax.grid(alpha=0.15)
        for ax in list(axes.flat)[len(full) :]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=8)
        save(
            fig,
            metric,
            caption + " by epoch",
            "Teal = training. Rust = validation. The dotted line marks the best validation ROC-AUC epoch.",
        )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, k, div, title in zip(
        axes,
        ["peak_allocated", "training_seconds"],
        [2**30, 3600],
        ["Peak allocated GPU memory (GiB)", "Recorded runtime (hours)"],
    ):
        vals = [(x[k] or 0) / div for x in full]
        bars = ax.barh(
            range(len(full)),
            vals,
            color=[colors[DATASETS.index(x["dataset"])] for x in full],
        )
        ax.bar_label(
            bars, labels=[f"{x:.2f}" if x else "unrecorded" for x in vals], padding=3
        )
        ax.set_yticks(range(len(full)), [x["experiment_id"] for x in full])
        ax.set_title(title)
        ax.margins(x=0.22)
    save(
        fig,
        "resources",
        "Full-run resources",
        "New timings cover train and validation epochs. Historical run totals can include final evaluation and checkpoint I/O.",
    )


if __name__ == "__main__":
    main()
