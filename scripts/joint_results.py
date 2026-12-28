"""Export validation-only Optuna histories and diagnostics."""

import argparse, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from scripts.tune_linear import DATASETS, NAME
from scripts.summarize_linear import export, load

labels = dict(zip(DATASETS, ["ASSIST2012", "Junyi", "EdNet-KT1"]))
keys = ["width", "learning_rate", "dropout", "maximum_batch_size"]
names = ["Width", "Learning rate", "Dropout", "Training cap"]


def collect(root):
    old = load(Path("reports/linear-stage/results/full.json")) + load(
        Path("reports/linear-width/results/completed.json")
    )
    refs = {r["source"]: r for r in old}
    refs["experiments/hitskt/assist2012/full"] = next(
        r for r in old if r["experiment_id"] == "assist2012-default"
    )
    trials = []
    steps = []
    for d in DATASETS:
        study = optuna.load_study(
            storage="sqlite:///" + str((root / d / "study.db").resolve()), study_name=d
        )
        for t in study.trials:
            a = t.user_attrs
            ref = a.get("reference")
            if ref:
                r = refs[ref]
            else:
                path = (
                    Path(a.get("directory", root / d / str(t.number))) / "result.json"
                )
                r = load(path) if path.exists() else {}
            complete = t.state.name == "COMPLETE"
            if complete:
                assert r["best_validation_auc"] == t.value
            trials.append(
                dict(
                    dataset=d,
                    trial=t.number,
                    origin="reference" if ref else "joint",
                    status=t.state.name,
                    **t.params,
                    seed=r.get("seed", 42),
                    best_validation_auc=r.get("best_validation_auc"),
                    validation_loss=r.get("validation_loss"),
                    best_epoch=r.get("best_epoch"),
                    epochs=r.get("epochs"),
                    seconds=r.get("training_seconds", r.get("invocation_seconds")),
                    peak_allocated_bytes=r.get("peak_allocated"),
                    peak_reserved_bytes=r.get(
                        "peak_reserved", r.get("failure_peak_reserved")
                    ),
                    checkpoint=r.get("checkpoint"),
                    objective=t.value if complete else None,
                    source=ref or a.get("directory"),
                    error=r.get("error") or a.get("reason"),
                    duplicate_of=a.get("duplicate_of"),
                    resume_id=a.get("resume_id"),
                    started=str(t.datetime_start),
                    finished=str(t.datetime_complete),
                )
            )
            for e, v in t.intermediate_values.items():
                steps.append(dict(dataset=d, trial=t.number, epoch=e, validation_auc=v))
    return trials, steps


def summary(rows):
    result = []
    for d in DATASETS:
        part = [r for r in rows if r["dataset"] == d]
        closed = [r for r in part if r["status"] == "COMPLETE"]
        best = max(closed, key=lambda r: r["objective"])
        joint = [r for r in closed if r["origin"] == "joint"]
        baseline = next(r for r in part if r["trial"] == 0)
        result.append(
            dict(
                **best,
                baseline_auc=baseline["objective"],
                delta=best["objective"] - baseline["objective"],
                best_new_auc=max([r["objective"] for r in joint], default=None),
                new_complete=len(joint),
                new_pruned=sum(r["status"] == "PRUNED" for r in part),
                new_hours=sum(
                    (r["seconds"] or 0) for r in part if r["origin"] == "joint"
                )
                / 3600,
            )
        )
    return result


def charts(rows, out):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.formatter.useoffset": False,
        }
    )

    def save(fig, name, title, note):
        fig.suptitle(
            NAME + "   /   " + title, ha="left", x=0.04, weight="bold", fontsize=14
        )
        fig.text(0.04, 0.025, note, fontsize=9, color="#43536b")
        fig.tight_layout(rect=(0.01, 0.09, 0.99, 0.96))
        for ext in ("pdf", "png"):
            fig.savefig(out / (name + "." + ext), dpi=320)
        plt.close(fig)

    def panels():
        return plt.subplots(1, 3, figsize=(14, 4.7))

    fig, axes = panels()
    for ax, d in zip(axes, DATASETS):
        p = [r for r in rows if r["dataset"] == d]
        best = -1
        curve = []
        for r in p:
            x = r["trial"]
            y = r["best_validation_auc"]
            if r["status"] == "COMPLETE":
                best = max(best, y)
                ax.scatter(
                    x,
                    y,
                    color="#a35f18" if r["origin"] == "reference" else "#006b75",
                    s=32,
                )
            elif y is not None:
                ax.scatter(x, y, color="#8493a6", marker="x")
            curve.append(best)
        ax.step([r["trial"] for r in p], curve, where="post", color="#233951", lw=1)
        ax.set_title(labels[d])
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Study trial number")
    axes[0].set_ylabel("Best validation ROC-AUC")
    save(
        fig,
        "history",
        "Optimisation history",
        "Gold = imported full run. Teal = completed joint trial. Cross = incomplete trajectory. Line = best completed score, including references.",
    )
    completed = [r for r in rows if r["status"] == "COMPLETE"]
    fig, axes = panels()
    for ax, d in zip(axes, DATASETS):
        part = [r for r in completed if r["dataset"] == d]
        norm = plt.Normalize(
            min(r["objective"] for r in part), max(r["objective"] for r in part)
        )
        for r in sorted(part, key=lambda r: r["objective"]):
            y = [
                np.log2(r["width"] / 32) / 3,
                np.log(r["learning_rate"] / 1e-5) / np.log(500),
                r["dropout"] * 2,
                np.log2(r["maximum_batch_size"] / 16) / 3,
                norm(r["objective"]),
            ]
            ax.plot(
                y,
                alpha=0.85,
                color=plt.cm.viridis(0.85 * norm(r["objective"])),
                lw=1.6,
                ls="--" if r["origin"] == "reference" else "-",
            )
        ax.set_xticks(range(5), ["Width", "LR", "Dropout", "Cap", "AUC"])
        ax.set_yticks([])
        ax.set_ylim(-0.13, 1.13)
        ax.set_title(labels[d])
        ax.grid(axis="x", alpha=0.4)
        for i, (low, high) in enumerate(
            zip(
                ["32", "1e-5", "0", "16", f"{norm.vmin:.4f}"],
                ["256", ".005", ".5", "128", f"{norm.vmax:.4f}"],
            )
        ):
            ax.text(i, 1.04, high, ha="center", size=8)
            ax.text(i, -0.09, low, ha="center", size=8)
    save(
        fig,
        "parallel",
        "Parallel coordinates",
        "Completed runs. Dashed = references. Width, LR and training cap are log-scaled. AUC scale varies by dataset. EdNet-KT1 excludes width 256.",
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for col, d in enumerate(DATASETS):
        part = [r for r in completed if r["dataset"] == d]
        ys = [r["objective"] for r in part]
        for j, (x, y) in enumerate([(1, 2), (0, 3)]):
            ax = axes[j, col]
            for r in part:
                sc = ax.scatter(
                    r[keys[x]],
                    r[keys[y]],
                    c=[r["objective"]],
                    vmin=min(ys),
                    vmax=max(ys),
                    cmap="viridis",
                    marker="s" if r["origin"] == "reference" else "o",
                    edgecolors="#456",
                    s=55,
                    alpha=0.85,
                )
            if not j:
                ax.set_xscale("log")
                ax.set_title(labels[d])
            else:
                for k in ("x", "y"):
                    getattr(ax, "set_" + k + "scale")("log", base=2)
                    values = [32, 64, 128, 256] if k == "x" else [16, 32, 64, 128]
                    getattr(ax, "set_" + k + "ticks")(values, labels=values)
                ax.set_xlim(24, 345)
                ax.set_ylim(12, 170)
            ax.set_xlabel(names[x])
            ax.set_ylabel(names[y])
            fig.colorbar(sc, ax=ax)
    save(
        fig,
        "interactions",
        "Observed parameter pairs",
        "Colour = validation ROC-AUC within each dataset. Squares = references. Circles = joint trials. Overlapping points share coordinates. No interpolation.",
    )
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances

    imp = []
    fig, axes = panels()
    for ax, d in zip(axes, DATASETS):
        part = [r for r in completed if r["dataset"] == d and r["origin"] == "joint"]
        ax.set_title(labels[d])
        if len(part) < 10 or any(len(set(r[k] for r in part)) < 2 for k in keys):
            ax.text(
                0.5,
                0.5,
                f"Insufficient coverage\n{len(part)} completed joint trials",
                transform=ax.transAxes,
                ha="center",
            )
            ax.set_axis_off()
            continue
        study = optuna.create_study(direction="maximize")
        from scripts.tune_linear import distributions

        plan = load(Path("reports/linear-joint/plans") / (d + ".json"))
        dist = distributions(plan["grid"], plan["continuous"])
        for r in part:
            study.add_trial(
                optuna.trial.create_trial(
                    params={k: r[k] for k in keys},
                    distributions=dist,
                    value=r["objective"],
                )
            )
        importance = get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=42)
        )
        ax.barh(names, [importance[k] for k in keys], color="#006b75")
        ax.set_xlim(0, 1)
        imp.append(dict(dataset=d, n=len(part), **importance))
    if imp:
        export(out, "importance", imp)
        save(
            fig,
            "importance",
            "Exploratory fANOVA importance",
            "Normalised share for completed joint trials only. At least ten complete trials and variation in every parameter required. Adaptive sampling limits interpretation.",
        )
    else:
        plt.close(fig)
    fig, axes = panels()
    for ax, r in zip(axes, summary(rows)):
        vals = [r["baseline_auc"], r["best_new_auc"], r["objective"]]
        for i, v in enumerate(vals):
            if v is None:
                continue
            ax.scatter(i, v, s=70, color=["#9a5a16", "#08777d", "#304475"][i])
            ax.annotate(
                f"{v:.6f}",
                (i, v),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
            )
        ax.set_title(labels[r["dataset"]])
        ax.set_xticks(range(3), ["Baseline", "Best new", "Best overall"])
        ax.set_xlim(-0.5, 2.5)
        ax.margins(y=0.4)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Validation ROC-AUC")
    save(
        fig,
        "comparison",
        "Validation comparison",
        "Best overall includes comparable historical observations. Panels use independent scales. Full completed runs only.",
    )
    fig, ax = plt.subplots(figsize=(13, 3.3))
    ax.axis("off")
    table = ax.table(
        cellText=[
            [
                labels[r["dataset"]],
                r["trial"],
                r["origin"],
                r["width"],
                f"{r['learning_rate']:.7g}",
                f"{r['dropout']:.5g}",
                r["maximum_batch_size"],
                f"{r['objective']:.6f}",
            ]
            for r in summary(rows)
        ],
        colLabels=[
            "Dataset",
            "Trial",
            "Origin",
            "Width",
            "LR",
            "Dropout",
            "Cap",
            "Val. AUC",
        ],
        loc="center",
        cellLoc="center",
    )
    table.scale(1, 2)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#174c59" if not i else "#deeff0" if i % 2 else "#eef4f5")
        if not i:
            cell.get_text().set_color("white")
    save(
        fig,
        "best",
        "Best observed configurations",
        "Seed 42. Display values rounded. Exact settings are saved in best.json.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows, steps = collect(args.root)
    export(args.out, "trials", rows)
    export(args.out, "epochs", steps)
    export(args.out, "best", summary(rows))
    charts(rows, args.out)
