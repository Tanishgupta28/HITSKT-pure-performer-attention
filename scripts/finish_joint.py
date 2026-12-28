"""Resume reporting, validation selection and one-time evaluation for the joint studies.

Run as python -m scripts.finish_joint [--charts | --finish] from the repository.
Use the same environment and worker settings as the training queue.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

import torch
from ktbench.config import seed_everything
from ktbench.data.algebra2005 import AlgebraSessionTargets
from ktbench.data.session_store import SessionStore
from ktbench.models import HiTSKT
from scripts.joint_results import (
    charts,
    collect,
    export,
    keys,
    labels,
    load,
    plt,
    summary,
)
from scripts.replay_linear import IndexedTargets
from scripts.train_hitskt import _run_epoch
from scripts.tune_linear import DATASETS, write

R = Path("/workspace/hitskt-recovery")
W = R / "cla-joint-resumed"
B = R / "joint-before-resume-20261223"
D = Path("reports/linear-joint")
METRICS = ["roc_auc", "accuracy", "precision", "recall", "f1", "loss"]


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def guard():
    for d in DATASETS:
        if digest(R / "cla-joint" / d / "study.db") != digest(B / d / "study.db"):
            raise RuntimeError(
                f"Original study changed for {d}. Reconcile before proceeding."
            )


def atomic(path, lines):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def records():
    # Read a consistent snapshot. Optuna can initialise tables on load.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for d in DATASETS:
            dest = Path(tmp) / d
            dest.mkdir()
            with sqlite3.connect(f"file:{W/d}/study.db?mode=ro", uri=True) as src:
                with sqlite3.connect(dest / "study.db") as target:
                    src.backup(target)
        rows, steps = collect(Path(tmp))
    for row in rows:
        if row["dataset"] == "assist2012" and row["trial"] == 0:
            row["seconds"] = load(Path(row["source"]) / "final_results.json")[
                "runtime_seconds"
            ]
        if row["dataset"] == "ednet_kt1" and row["trial"] == 5:
            row["status"] = "INTERRUPTED"
        if row.get("duplicate_of") is not None:
            row["status"] = "DUPLICATE"
    for r in rows:
        for k in keys:
            r.setdefault(k, None)
    return rows, steps


def attempts(rows, d):
    # A resumed run includes all earlier epochs and their measured durations.
    effective = {}
    for r in rows:
        if r["dataset"] == d and r["origin"] == "joint" and r["status"] != "DUPLICATE":
            key = r["resume_id"] if r["resume_id"] is not None else r["trial"]
            effective[key] = r
    return list(effective.values())


def closed(rows, d):
    return [
        r for r in attempts(rows, d) if r["status"] in ("COMPLETE", "PRUNED", "FAIL")
    ]


def review(rows, d):
    first = closed(rows, d)[:10]
    if len(first) < 10:
        return 10, "Initial target pending."
    baseline = next(
        r["objective"] for r in rows if r["dataset"] == d and r["trial"] == 0
    )

    def peak(block):
        return max(
            (r["objective"] for r in block if r["status"] == "COMPLETE"), default=0
        )

    a, b = peak(first[:5]), peak(first[5:])
    widths = len({r["width"] for r in first if r["status"] == "COMPLETE"})
    caps = len({r["maximum_batch_size"] for r in first if r["status"] == "COMPLETE"})
    hrs = sum(r["seconds"] or 0 for r in first) / 3600
    reason = (
        f'First / last five best completed AUC {a or "N/A"} / {b or "N/A"}. '
        f"Completed runs cover {widths} widths and {caps} caps. First ten took {hrs:.2f} epoch hours."
    )
    if b > max(a, baseline):
        return (
            20,
            reason
            + " Recent improvement above baseline merits a second block for broader coverage.",
        )
    return (
        10,
        reason
        + " No late improvement above both early results and baseline to justify another block.",
    )


def number(v, spec=""):
    return "N/A" if v is None else format(v, spec)


def write_reports(rows, tests=None, note=None):
    now = stamp()
    best = summary(rows)
    lines = [
        "HiTSKT with Causal Linear Attention | Joint Optuna studies | " + now,
        "",
        "BEST marks the highest completed validation ROC-AUC including eligible imports.",
        "NEW marks the best new completed configuration. Dim is embedding width. Cap limits training batch size.",
        "BCE is measured at the best AUC epoch. Seconds cover recorded epochs or original historical runtime.",
        "EdNet #6 continues #5 from epoch 1. Resume durations and epochs include earlier work. Count each chain once.",
        "The runner marks the old SQLite entry FAIL on recovery. The table identifies #5 as interrupted.",
    ]
    report = [
        "HiTSKT with Causal Linear Attention | " + now,
        "",
        (
            "FINAL RESULTS"
            if tests and len(tests) == 3
            else "OPTIMISATION AND EVALUATION IN PROGRESS"
        ),
        note or "",
        "",
        "Dataset       Imports   Complete   Pruned   Failed   Active   Finished/target   Epoch hours",
    ]
    for r in best:
        d = r["dataset"]
        part = [x for x in rows if x["dataset"] == d]
        actual = attempts(rows, d)
        goal, why = review(rows, d)
        cnt = lambda state: sum(x["status"] == state for x in actual)
        hours = sum(x["seconds"] or 0 for x in actual) / 3600
        imports = sum(x["origin"] == "reference" for x in part)
        report.append(
            f"{labels[d]:13} {imports:7} {cnt('COMPLETE'):10} {cnt('PRUNED'):8} {cnt('FAIL'):8} {cnt('RUNNING'):8} {len(closed(rows,d)):10}/{goal:<5} {hours:13.2f}"
        )
        lines.extend(
            [
                "",
                f"{labels[d]} | {len(part)} Optuna records",
                "Rank Trial  Origin     Dim            Learning rate           Dropout rate   Cap     Best AUC      Val BCE   Best ep  Total ep    Seconds  Status       Resume ID",
            ]
        )
        for x in part:
            rank = (
                "BEST"
                if x["trial"] == r["trial"]
                else (
                    "NEW"
                    if x["origin"] == "joint" and x["objective"] == r["best_new_auc"]
                    else ""
                )
            )
            origin = "Imported" if x["origin"] == "reference" else "New"
            lines.append(
                f"{rank:4} {x['trial']:5}  {origin:9} {number(x.get('width')):>4} {number(x.get('learning_rate')):>24} {number(x.get('dropout')):>22} {number(x.get('maximum_batch_size')):>5} {number(x['best_validation_auc'],'.9f'):>12} {number(x['validation_loss'],'.9f'):>12} {number(x['best_epoch']):>9} {number(x['epochs']):>9} {number(x['seconds'],'.3f'):>10}  {x['status'].title():12} {number(x['resume_id']) if x['resume_id'] is not None else '-'}"
            )
    pilot = (
        (B / "optuna_trials.txt")
        .read_text()
        .split("Appendix |")[1]
        .split("Reading the records")[0]
    )
    lines.extend(
        [
            "",
            "Appendix |" + pilot.rstrip(),
            "",
            "Pilot #0 lacks per-epoch timing. Pilot #1 sums training and validation times for the first two epochs.",
            "Pilot #3 duplicated #2 and was pruned before training. N/A indicates unavailable data.",
            f"Sources include {W}/<dataset>/study.db and linked result.json and metrics.csv files.",
            "Original pilot database in /workspace/hitskt-recovery/cla-stage/optuna-assist2012/.",
        ]
    )
    atomic(Path("optuna_trials.txt"), lines)
    report.extend(
        [
            "",
            "VALIDATION LEADERS | Seed 42 | COMPLETE trials only",
            "Dataset      Selection    Origin      Trial   Dim             LR       Dropout   Cap    ROC-AUC        BCE   Best/total",
        ]
    )
    for r in best:
        d = r["dataset"]
        new = max(
            (x for x in attempts(rows, d) if x["status"] == "COMPLETE"),
            key=lambda x: x["objective"],
        )
        for x, tag in [(r, "Overall"), (new, "New")]:
            report.append(
                f"{labels[d]:12} {tag:12} {x['origin']:10} {x['trial']:6} {x['width']:5} {x['learning_rate']:14.8g} {x['dropout']:13.8g} {x['maximum_batch_size']:5} {x['objective']:10.7f} {x['validation_loss']:10.7f} {x['best_epoch']:6}/{x['epochs']}"
            )
        report.append(
            f"  Baseline {r['baseline_auc']:.7f}  Change {r['delta']:+.7f}  Checkpoint {r['checkpoint']}"
        )
    report.extend(["", "SEARCH REVIEW AND REMAINING WORK"])
    for d in DATASETS:
        goal, why = review(rows, d)
        n = len(closed(rows, d))
        report.append(
            f"{labels[d]} | {why} {max(0,goal-n)} attempts left to reach {goal}, including any active attempt."
        )
        for x in attempts(rows, d):
            if x["status"] == "RUNNING":
                report.append(
                    f"  SQLite RUNNING #{x['trial']} | saved epochs {x['epochs'] or 0} | best AUC {x['best_validation_auc']} | {x['source']}"
                )
        report.append(
            "  "
            + (
                "Locked"
                if (W / d / "locked.json").exists()
                else "Selection provisional"
            )
            + (
                " | evaluated"
                if (W / d / "heldout.json").exists()
                else " | held-out evaluation pending"
            )
        )
    report.extend(["", "HELD-OUT RESULTS | Fixed threshold 0.5"])
    if tests:
        report.append(
            "Dataset       Trial   ROC-AUC   Accuracy   Precision    Recall        F1       BCE"
        )
        for t in tests:
            report.append(
                f"{labels[t['dataset']]:12} {t['trial']:6} "
                + " ".join(f"{t[k]:9.6f}" for k in METRICS)
            )
    else:
        report.append(
            "No new held-out scores yet. Lock all three configurations by validation AUC before testing."
        )
    report.extend(
        [
            "",
            "METHOD AND RECOVERY",
            "Validation-only TPE and median pruning, seed 42, original session splits, Adam and masked BCE.",
            "Training batch cap varies under the 32,768-token budget. Evaluation cap stays 64. EdNet width 256 excluded after singleton OOM.",
            "The initial 10 attempts include prunes. Extend to 20 when the second five improve on the first five and the baseline.",
            "A second block doubles sampling. No third block scheduled given sequential GPU cost. All rankings are single-seed observations.",
            "Junyi historical replay matched AUC within 4.74e-9. Accuracy, precision, recall and F1 differed by more than 1e-6.",
            "There were 11 more correct predictions overall. The original per-target scores remain unavailable.",
            "At 16:46 UTC on 23 December EdNet #5 resumed as #6 after the original NFS locks remained held.",
            "The recovery copy restored model, Adam, RNG, history and early stopping from epoch 1. The original queue is separate.",
            "Use only the continuation below. Its queue checks the original databases for changes before further work.",
            f"Active study and checkpoint root {W}",
            f"Pre-resume snapshot {B}",
            f"Free storage at report time {shutil.disk_usage(W).free/2**30:.2f} GiB. H100 MIG capacity 40,320 MiB.",
            "See optuna_trials.txt for trial details. Reports and plots are under reports/linear-joint/.",
            "Importance requires ten new completed trials with variation in each parameter. Sparse panels are identified.",
            "After an interruption, verify the queue is idle before restarting with bash scripts/resume_joint.sh.",
        ]
    )
    atomic(Path("status.txt"), report)


def eligible(rows, d):
    if len(closed(rows, d)) < review(rows, d)[0]:
        raise RuntimeError("Search is unfinished")
    if any(r["status"] in ("RUNNING", "WAITING") for r in rows if r["dataset"] == d):
        raise RuntimeError("Unfinished Optuna record")


def candidates(rows):
    choices = []
    for r in summary(rows):
        d = r["dataset"]
        cfg = load(W / d / "study.json")
        path = Path(r["checkpoint"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload["epoch"] != r["best_epoch"]
            or payload["validation_roc_auc"] != r["objective"]
        ):
            raise ValueError("Checkpoint does not match selection")
        config = {**cfg["config"], **{k: r[k] for k in keys}}
        for k, v in payload["config"].items():
            if k in config and config[k] != v:
                raise ValueError(f"Checkpoint mismatch for {d} {k}")
        original = payload.get("experiment") or load(Path(r["source"]) / "config.json")
        for k in keys:
            if original[k] != config[k]:
                raise ValueError(f"Hyperparameter mismatch for {d} {k}")
        choices.append(
            dict(
                dataset=d,
                trial=r["trial"],
                origin=r["origin"],
                config=config,
                metadata=cfg["metadata"],
                best_epoch=r["best_epoch"],
                validation_auc=r["objective"],
                checkpoint=str(path),
                sha256=digest(path),
            )
        )
        del payload
    return choices


def lock_all(rows):
    for d in DATASETS:
        eligible(rows, d)
    choices = candidates(rows)
    for choice in choices:
        p = W / choice["dataset"] / "locked.json"
        if p.exists():
            if load(p) != choice:
                raise RuntimeError("Refusing to change locked configuration")
        else:
            write(p, choice)
    return choices


def evaluate(choice):
    d = choice["dataset"]
    dest = W / d / "heldout.json"
    cfg = choice["config"]
    if dest.exists():
        old = load(dest)
        if old["selection"] != choice:
            raise RuntimeError("Held-out selection mismatch")
        return old["metrics"]
    for ds in DATASETS:
        if not (W / ds / "locked.json").is_file():
            raise RuntimeError("Missing selection")
    checkpoint = choice["checkpoint"]
    if digest(checkpoint) != choice["sha256"] or load(W / d / "locked.json") != choice:
        raise RuntimeError("Lock mismatch")
    subprocess.run(
        [sys.executable, str(R / "verify_store.py"), d],
        env=dict(os.environ, R=str(R)),
        check=True,
    )
    seed_everything(cfg["seed"])
    store = SessionStore(R / d / "session_store")
    if digest(store.root / "metadata.json") != choice["metadata"]:
        raise RuntimeError("Store changed")
    cls = AlgebraSessionTargets if store.strict_timestamp_history else IndexedTargets
    data = cls(store, "test", history_sessions=cfg["history_sessions"])
    if cls is IndexedTargets:
        data.events = store.events_in_split(data.split)
    model = HiTSKT.from_checkpoint(checkpoint).cuda().eval()
    start = time.monotonic()
    metrics = _run_epoch(
        model,
        data,
        device=torch.device("cuda"),
        epoch=choice["best_epoch"],
        optimizer=None,
        workers=cfg["workers"],
        verify_target_coverage=True,
    )
    if digest(checkpoint) != choice["sha256"]:
        raise RuntimeError("Checkpoint changed")
    write(
        dest,
        dict(
            selection=choice,
            metrics=metrics,
            finished=stamp(),
            seconds=time.monotonic() - start,
        ),
    )
    return metrics


def early_importance(rows, steps, out):
    """Supplement the completion-only analysis at the last common epoch."""
    import optuna
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances
    from scripts.tune_linear import distributions

    cohort = [
        r
        for d in DATASETS
        for r in attempts(rows, d)
        if r["status"] in ("COMPLETE", "PRUNED")
    ]
    horizon = min(r["epochs"] for r in cohort)
    values = {
        (s["dataset"], s["trial"]): s["validation_auc"]
        for s in steps
        if s["epoch"] == horizon
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    stats, points = [], []
    for ax, d in zip(axes, DATASETS):
        part = [r for r in cohort if r["dataset"] == d]
        plan = load(D / "plans" / f"{d}.json")
        dist = distributions(plan["grid"], plan["continuous"])
        # Make an in-memory dataset of observed epoch scores. No optimisation.
        study = optuna.create_study(direction="maximize")
        for r in part:
            params = {k: r[k] for k in keys}
            score = values[d, r["trial"]]
            points.append(
                dict(
                    dataset=d,
                    trial=r["trial"],
                    status=r["status"],
                    epoch=horizon,
                    validation_auc=score,
                    **params,
                )
            )
            study.add_trial(
                optuna.trial.create_trial(
                    params=params, distributions=dist, value=score
                )
            )
        imp = get_param_importances(study, evaluator=FanovaImportanceEvaluator(seed=42))
        stats.append(dict(dataset=d, epoch=horizon, n=len(part), **imp))
        bars = ax.barh(
            ["Width", "Learning rate", "Dropout", "Training cap"],
            [imp[k] for k in keys],
            color="#316485",
        )
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_title(f"{labels[d]}  |  n = {len(part)}")
        ax.invert_yaxis()
    fig.suptitle(
        f"Exploratory fANOVA importance for validation ROC-AUC at epoch {horizon}",
        weight="bold",
        fontsize=15,
    )
    fig.text(
        0.025,
        0.04,
        "All new attempts at their last common epoch, including later prunes. Small adaptive samples limit interpretation. This analysis measures early performance only.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"importance-early.{ext}", dpi=240)
    plt.close(fig)
    export(out, "importance-early", stats)
    export(out, "importance-early-inputs", points)


def corrected_summary(rows):
    leaders = summary(rows)
    for leader in leaders:
        leader["new_hours"] = (
            sum(r["seconds"] or 0 for r in attempts(rows, leader["dataset"])) / 3600
        )
    return leaders


def tables(rows, steps, tests=None):
    out = D / ("final" if tests else "resumed")
    if out.exists():
        out = out.with_name(out.name + "-" + str(time.time_ns()))
    out.mkdir()
    for name, values in [
        ("trials", rows),
        ("epochs", steps),
        ("best", corrected_summary(rows)),
    ]:
        export(out, name, values)
    for d in DATASETS:
        export(out, d, [r for r in rows if r["dataset"] == d])
        if tests:
            shutil.copy2(W / d / "locked.json", out / (d + "-locked.json"))
            shutil.copy2(W / d / "heldout.json", out / (d + "-heldout.json"))
    charts(rows, out)
    if tests:
        early_importance(rows, steps, out)
        export(out, "heldout", tests)
        baseline = [
            dict(
                dataset=d,
                **load(Path("experiments/hitskt") / d / "full/final_results.json")[
                    "test"
                ],
            )
            for d in DATASETS
        ]
        export(out, "historical-test", baseline)
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
        for ax, k in zip(axes.flat, METRICS):
            for i, (before, after) in enumerate(zip(baseline, tests)):
                ax.plot([before[k], after[k]], [i, i], color="#657885", lw=2)
                ax.scatter(
                    before[k],
                    i,
                    s=74,
                    facecolors="none",
                    edgecolors="#ac6317",
                    label="Historical" if i == 0 else None,
                )
                ax.scatter(
                    after[k],
                    i,
                    s=25,
                    color="#006b75",
                    label="Selected" if i == 0 else None,
                )
                ax.annotate(
                    f"{after[k]:.6f} ({after[k]-before[k]:+.6f})",
                    (after[k], i),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
            ax.margins(x=0.5, y=0.32)
            ax.set_yticks(range(3), [labels[d] for d in DATASETS])
            ax.invert_yaxis()
            ax.set_title(
                {"roc_auc": "ROC-AUC", "loss": "BCE (lower is better)"}.get(
                    k, k.title()
                )
            )
        axes.flat[0].legend(loc="lower center", ncol=2, fontsize=8)
        fig.suptitle(
            "Held-out performance | Selected score and change from historical baseline"
        )
        for ext in ("png", "pdf"):
            fig.savefig(out / f"heldout.{ext}", dpi=240)
        plt.close(fig)
    print("Exported", out, flush=True)


def finish():
    guard()
    rows, steps = records()
    if any(len(closed(rows, d)) < 10 for d in DATASETS):
        raise RuntimeError("Initial queue incomplete. Resume the initial queue first.")
    for d in DATASETS:
        goal, reason = review(rows, d)
        print(d, goal, reason, flush=True)
        while len(closed(rows, d)) < goal:
            guard()
            if (W / d / "locked.json").exists() or shutil.disk_usage(
                W
            ).free < 13 * 2**30:
                raise RuntimeError("Study locked or insufficient free space")
            with (W / d / "queue.log").open("a") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.tune_linear",
                        d,
                        str(W / d),
                        "--root",
                        str(W / "data"),
                        "--study-plan",
                        str(D / "plans" / f"{d}.json"),
                        "--trials",
                        "1",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            rows, steps = records()
            write_reports(rows)
    guard()
    with (W / "data/linear.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        choices = lock_all(rows)
        tests = []
        write_reports(
            rows, note="All selections locked. Sequential final evaluation underway."
        )
        for choice in choices:
            guard()
            print(stamp(), "Evaluating", choice["dataset"], flush=True)
            metrics = evaluate(choice)
            tests.append(
                {k: choice[k] for k in ("dataset", "trial", "origin", "validation_auc")}
                | metrics
            )
            torch.cuda.empty_cache()
            write_reports(rows, tests, note="Final tables and plots pending.")
        tables(rows, steps, tests)
        write_reports(
            rows,
            tests,
            note="All three configurations locked and evaluated. Tables and figures in reports/linear-joint/final/.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts", action="store_true")
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    if args.finish:
        with (W / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finish()
    else:
        rows, steps = records()
        if not any((W / d / "locked.json").exists() for d in DATASETS):
            write_reports(rows)
        if args.charts:
            tables(rows, steps)
