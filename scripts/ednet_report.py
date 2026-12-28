"""Validation-only progress reports for EdNet's second block of ten attempts."""

import argparse
import csv
import datetime
import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3

W = Path("/workspace/hitskt-recovery/cla-joint-resumed")
D = W / "ednet_kt1"
E = W / "ednet-extension"
B = E / "before"
ROOT = Path("reports/linear-joint")
OUT = ROOT / "ednet-extension"
KEYS = ["width", "learning_rate", "dropout", "maximum_batch_size"]


def read(path):
    return json.loads(path.read_text())


def save(path, text):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def export(name, rows):
    save(OUT / (name + ".json"), json.dumps(rows, indent=2, allow_nan=False) + "\n")
    stream = io.StringIO()
    w = csv.DictWriter(
        stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
    )
    w.writeheader()
    w.writerows(rows)
    save(OUT / (name + ".csv"), stream.getvalue())


def collect():
    before = read(ROOT / "final/ednet_kt1.json")
    rows, steps = [], []
    with sqlite3.connect(f"file:{D}/study.db?mode=ro", uri=True) as c:
        c.execute("BEGIN")
        for tid, n, state, start, end, obj in c.execute(
            "SELECT trial_id,number,state,datetime_start,datetime_complete,value "
            "FROM trials LEFT JOIN trial_values USING(trial_id) ORDER BY number"
        ):
            attrs = {
                k: json.loads(v)
                for k, v in c.execute(
                    "SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?",
                    (tid,),
                )
            }
            params = {}
            for k, v, dist in c.execute(
                "SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?",
                (tid,),
            ):
                choices = json.loads(dist)["attributes"].get("choices")
                params[k] = choices[int(v)] if choices else v
            scores = dict(
                c.execute(
                    "SELECT step,intermediate_value FROM trial_intermediate_values WHERE trial_id=? ORDER BY step",
                    (tid,),
                )
            )
            steps.extend(
                dict(trial=n, epoch=e, validation_auc=v) for e, v in scores.items()
            )
            if n < 14:
                r = before[n].copy()
                assert r["trial"] == n and all(r[k] == params[k] for k in KEYS)
                assert r["best_validation_auc"] == max(scores.values())
                r["phase"] = "import" if n < 3 else "initial"
            else:
                rid = attrs.get("resume_id", n)
                p = D / str(rid)
                info = read(p / "result.json") if (p / "result.json").exists() else {}
                if "duplicate_of" in attrs:
                    state = "DUPLICATE"
                if state == "FAIL" and info.get("status") != "OOM":
                    state = "INTERRUPTED" if "reason" not in attrs else "FAILED"
                elif state == "FAIL":
                    state = "OOM"
                epoch = max(scores, key=scores.get) if scores else None
                history = {}
                if (p / "metrics.csv").exists():
                    with (p / "metrics.csv").open() as f:
                        history = {
                            int(i["epoch"]): i
                            for i in csv.DictReader(f)
                            if i["split"] == "validation" and int(i["epoch"]) in scores
                        }
                if state in ("COMPLETE", "PRUNED"):
                    assert len(history) == len(scores) == info["epochs"]
                    assert all(
                        scores[e] == float(i["roc_auc"]) for e, i in history.items()
                    )
                    assert info["best_validation_auc"] == scores[epoch]
                    assert info["status"] == state
                    assert all(info[k] == params[k] for k in KEYS)
                r = dict(
                    dataset="ednet_kt1",
                    phase="extension",
                    trial=n,
                    origin="joint",
                    status=state,
                    **{k: params.get(k) for k in KEYS},
                    seed=42,
                    best_validation_auc=scores.get(epoch),
                    validation_loss=(
                        float(history[epoch]["loss"]) if epoch in history else None
                    ),
                    best_epoch=epoch,
                    epochs=len(scores),
                    seconds=(
                        sum(float(i["seconds"]) for i in history.values())
                        if history
                        else None
                    ),
                    peak_allocated_bytes=max(
                        (int(i["allocated"]) for i in history.values()), default=None
                    ),
                    peak_reserved_bytes=max(
                        (int(i["reserved"]) for i in history.values()), default=None
                    ),
                    checkpoint=str(p / "best.pt") if (p / "best.pt").exists() else None,
                    objective=obj if state == "COMPLETE" else None,
                    source=str(p),
                    error=attrs.get("reason"),
                    duplicate_of=attrs.get("duplicate_of"),
                    resume_id=attrs.get("resume_id"),
                    started=start,
                    finished=end,
                )
            if state == "COMPLETE":
                assert obj == max(scores.values())
            rows.append(r)
    return rows, steps


def detail(row):
    if not row:
        return "No completed trial yet"
    return (
        f"#{row['trial']}  AUC {row['best_validation_auc']:.9f}  BCE {row['validation_loss']:.9f}  "
        f"epoch {row['best_epoch']}/{row['epochs']}\n"
        f"  width {row['width']}, LR {row['learning_rate']}, dropout {row['dropout']}, cap {row['maximum_batch_size']}"
    )


def fmt(v, form=""):
    return "N/A" if v is None else format(v, form)


def report(final):
    rows, steps = collect()
    locked = read(B / "locked.json")
    assert locked == read(D / "locked.json") and locked["trial"] == 0
    base = locked["validation_auc"]
    latest = {}
    for r in rows:
        if r["origin"] == "joint" and r["status"] not in ("DUPLICATE", "WAITING"):
            latest[r["resume_id"] if r["resume_id"] is not None else r["trial"]] = r
    new = [r for r in latest.values() if r["phase"] == "extension"]
    done = [r for r in new if r["status"] in ("COMPLETE", "PRUNED", "OOM")]
    complete = [r for r in done if r["status"] == "COMPLETE"]

    def best(seq):
        return max(
            (r for r in seq if r["status"] == "COMPLETE"),
            key=lambda r: r["objective"],
            default=None,
        )

    ext = best(new)
    overall = best(rows)
    joint = best(latest.values())
    prev = best(rows[:14][3:])
    hours = sum(r["seconds"] or 0 for r in new) / 3600
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    progress = f"{len(done)}/10 additional attempts finished | {10+len(done)}/20 EdNet attempts overall"
    active = [r for r in new if r["status"] == "RUNNING"]
    paused = (E / "PAUSE").exists()
    status = (
        "Complete"
        if len(done) == 10
        else ("Pause requested" if active else "Paused") if paused else "In progress"
    )
    lines = [
        f"HiTSKT | EdNet-KT1 validation-only extension | {now}",
        "",
        f"{status} | {progress}",
        f"Extension outcomes: {len(complete)} complete, {sum(r['status']=='PRUNED' for r in done)} pruned, "
        f"{sum(r['status']=='OOM' for r in done)} OOM. Recorded epoch hours {hours:.2f}.",
        f"Remaining additional attempts {10-len(done)}, counting any active attempt once.",
    ]
    for r in active:
        lines.append(
            f"SQLite RUNNING #{r['trial']} | saved epochs {r['epochs']} | best validation AUC {fmt(r['best_validation_auc'],'.9f')}"
        )
    lines += [
        "",
        "VALIDATION ROC-AUC | Completed trials only",
        "Previously locked selection (unchanged)  " + detail(rows[0]),
        "Best of initial ten  " + detail(prev),
        "Best of additional ten  " + detail(ext),
        "Best joint result over both blocks  " + detail(joint),
        "Best including imported references  " + detail(overall),
    ]
    if ext:
        lines.append(
            f"Best extension minus locked #0  {ext['objective']-base:+.9f}. Change versus initial joint best  {ext['objective']-prev['objective']:+.9f}."
        )
    lines += [
        "",
        "No held-out evaluation was run for this extension. The original selection, test",
        "metrics and final graphs remain under reports/linear-joint/final/. Any new",
        "test evaluation requires approval. ASSIST2012 and Junyi are unchanged.",
        "The existing TPE sampler, seed 42, median pruner, patience 5, 40-epoch ceiling,",
        "training batch caps and 32,768-token budget are unchanged. Widths 32/64/128,",
        "log LR 1e-5 to 0.005, dropout 0 to 0.5 and caps 16/32/64/128. Seed for",
        "each TPE invocation is 42 plus the prior record count, as in the initial study.",
        f"Study {D}/study.db",
        f"Queue, train and resource logs {E}/",
        f"Extension outputs {OUT}/",
        f"Free storage {shutil.disk_usage(W).free/2**30:.2f} GiB. Original EdNet checkpoint and evaluation lock preserved.",
    ]
    export("trials", rows)
    export("epochs", steps)
    export("additional", [r for r in rows if r["phase"] == "extension"])
    if final:
        assert len(done) == 10 and not active
        assert len({tuple(r[k] for k in KEYS) for r in latest.values()}) == 20
        lines += figures(rows, steps, list(latest.values()), base)
    lines += [
        "",
        "CONTROLS | Run from the project root",
        "Monitor    bash scripts/ednet_extension.sh status",
        f"Live logs  tail -F {E}/{{queue,train}}.log",
        "Stop       bash scripts/ednet_extension.sh stop",
        "Resume     bash scripts/ednet_extension.sh resume",
        "Stop requests a pause at the next saved epoch boundary. Wait for PAUSED in",
        "queue.log before resuming. A continuation may receive a new Optuna ID with",
        "the same resume ID. Checkpoints include optimizer, RNG and training history.",
        "Once 20 attempts finish, no further training is needed.",
    ]
    original = (B / "status.txt").read_text()
    overview = Path("reports/research-release/overview.txt")
    summary = overview.read_text().strip() + "\n\n" if overview.exists() else ""
    save(
        Path("status.txt"),
        summary
        + "\n".join(lines)
        + "\n\n--- ARCHIVED REPORT | 26 December, before extension ---\n\n"
        + original,
    )
    save(OUT / "report.txt", "\n".join(lines) + "\n")
    prior = (B / "optuna_trials.txt").read_text()
    text = [
        f"HiTSKT | EdNet-KT1 validation-only extension | {now}",
        progress,
        "Trial numbers 14 and above belong to the extension. Original tables follow below.",
        "EXT marks the highest completed extension AUC. Reference #0 remains locked.",
        "Total duration includes any resumed history. Count each resume chain once.",
        "Rank Trial  Origin     Dim            Learning rate           Dropout rate   Cap     Best AUC      Val BCE   Best ep  Total ep    Seconds  Status       Resume ID",
    ]
    for r in rows[14:]:
        rank = "EXT" if r == ext else ""
        text.append(
            f"{rank:4} {r['trial']:5}  Extension {fmt(r['width']):>4} {fmt(r['learning_rate']):>24} {fmt(r['dropout']):>22} {fmt(r['maximum_batch_size']):>5} {fmt(r['best_validation_auc'],'.9f'):>12} {fmt(r['validation_loss'],'.9f'):>12} {fmt(r['best_epoch']):>9} {r['epochs']:9} {fmt(r['seconds'],'.3f'):>10}  {r['status'].title():12} {fmt(r['resume_id']) if r['resume_id'] is not None else '-'}"
        )
    save(
        Path("optuna_trials.txt"),
        "\n".join(text)
        + "\n\n--- PRIOR STUDIES | Original ranking before extension ---\n"
        + prior,
    )
    print(now, progress, flush=True)


def figures(rows, steps, attempts, base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import optuna
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances
    from scripts.tune_linear import distributions

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    plan = read(D / "study.json")["plan"]
    dist = distributions(plan["grid"], plan["continuous"])
    colors = ["#455d79", "#147864", "#a35e23"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.formatter.useoffset": False,
            "pdf.fonttype": 42,
            "font.size": 10,
        }
    )

    def output(fig, name, title, foot):
        fig.suptitle(
            "EdNet-KT1   /   " + title, x=0.04, ha="left", weight="bold", fontsize=15
        )
        fig.text(0.04, 0.03, foot, fontsize=9, color="#344c61")
        fig.tight_layout(rect=(0.01, 0.1, 0.99, 0.93))
        for ext in ["pdf", "png"]:
            fig.savefig(OUT / f"{name}.{ext}", dpi=240)
        plt.close(fig)

    closed = [r for r in attempts if r["status"] == "COMPLETE"]
    eligible = [r for r in attempts if r["status"] in ("COMPLETE", "PRUNED")]
    blocks = [
        [r for r in closed if r["phase"] == phase] for phase in ["initial", "extension"]
    ]
    winners = [rows[0]] + [
        max(part, key=lambda r: r["objective"]) if part else None for part in blocks
    ]
    comp = []
    for label, r in zip(["Locked reference", "Initial ten", "Additional ten"], winners):
        if r:
            comp.append(
                dict(
                    group=label,
                    trial=r["trial"],
                    validation_auc=r["objective"],
                    vs_locked=r["objective"] - base,
                    bce=r["validation_loss"],
                    best_epoch=r["best_epoch"],
                    **{k: r[k] for k in KEYS},
                )
            )
    export("comparison", comp)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axvspan(10.5, 20.5, color="#eef5f4")
    ax.axhline(base, ls="--", color=colors[2], label=f"Locked #0  {base:.6f}")
    incumbent = 0
    track = []
    for i, r in enumerate(attempts, 1):
        if r in closed:
            incumbent = max(incumbent, r["objective"])
        track.append(incumbent)
    for state, marker, c in [("COMPLETE", "o", colors[1]), ("PRUNED", "x", colors[0])]:
        points = [
            (i, r["best_validation_auc"])
            for i, r in enumerate(attempts, 1)
            if r["status"] == state
        ]
        if points:
            x, y = zip(*points)
            ax.scatter(
                x, y, marker=marker, color=c, s=50, label=state.title(), zorder=3
            )
    ax.step(
        range(1, 21),
        track,
        where="post",
        lw=1.4,
        color=colors[1],
        label="Best completed joint AUC",
    )
    ax.set(
        xticks=range(1, 21),
        xlim=(0.5, 20.5),
        xlabel="Distinct joint attempt",
        ylabel="Best validation ROC-AUC",
    )
    ax.margins(y=0.16)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
    output(
        fig,
        "history",
        "Validation history",
        "Shading marks the ten additional attempts. Pruned trajectories are partial. The resumed attempt counts once.",
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, r in enumerate(comp):
        ax.scatter(i, r["validation_auc"], s=90, color=colors[i], zorder=3)
        ax.annotate(
            f"#{r['trial']}   {r['validation_auc']:.7f}",
            (i, r["validation_auc"]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xticks(range(len(comp)), [r["group"] for r in comp])
    ax.set_xlim(-0.5, len(comp) - 0.5)
    ax.margins(y=0.32)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("Validation ROC-AUC")
    output(
        fig,
        "comparison",
        "Best completed validation scores",
        "Each search block excludes imports. The original test selection remains locked.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, part, label in zip(
        axes, [attempts[:10], attempts[10:]], ["Initial ten", "Additional ten"]
    ):
        for r in part:
            curve = [s for s in steps if s["trial"] == r["trial"]]
            if curve:
                ax.plot(
                    [s["epoch"] for s in curve],
                    [s["validation_auc"] for s in curve],
                    ls="-" if r in closed else ":",
                    label=f"#{r['trial']}",
                )
        ax.axhline(base, color="#515d65", ls="--", lw=1)
        ax.set(title=label, xlabel="Epoch", ylabel="Validation ROC-AUC")
        ax.legend(ncol=2, fontsize=8, frameon=False)
    output(
        fig,
        "curves",
        "Validation by epoch",
        "Solid lines show completed trials. Dotted lines show pruned trials. Horizontal dashes mark the locked validation score.",
    )

    horizon = min(r["epochs"] for r in eligible)
    scores = {s["trial"]: s["validation_auc"] for s in steps if s["epoch"] == horizon}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    imp = []
    inputs = []
    notes = ["", "IMPORTANCE | Exploratory fANOVA, seed 42. Imports excluded."]
    for ax, group, title in zip(
        axes, [closed, eligible], ["Best AUC at completion", f"AUC at epoch {horizon}"]
    ):
        ax.set_title(f"{title}  |  n = {len(group)}")
        if len(group) < 10 or any(len({r[k] for r in group}) < 2 for k in KEYS):
            ax.text(
                0.5,
                0.5,
                "Insufficient coverage for fANOVA",
                transform=ax.transAxes,
                ha="center",
            )
            ax.set_axis_off()
            notes.append(
                f"{title} unavailable. Only {len(group)} observations or inadequate variation."
            )
            continue
        study = optuna.create_study(direction="maximize")
        for r in group:
            params = {k: r[k] for k in KEYS}
            score = r["objective"] if group is closed else scores[r["trial"]]
            study.add_trial(
                optuna.trial.create_trial(
                    params=params, distributions=dist, value=score
                )
            )
            inputs.append(
                dict(
                    measure=title,
                    trial=r["trial"],
                    status=r["status"],
                    score=score,
                    **params,
                )
            )
        values = get_param_importances(
            study, evaluator=FanovaImportanceEvaluator(seed=42)
        )
        imp.append(dict(measure=title, n=len(group), **values))
        bars = ax.barh(
            ["Width", "Learning rate", "Dropout", "Batch cap"],
            [values[k] for k in KEYS],
            color=colors[1] if group is closed else colors[0],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_xlim(0, 1.1)
        ax.invert_yaxis()
        notes.append(
            f"{title} (n={len(group)})  "
            + ", ".join(f"{k} {v:.1%}" for k, v in values.items())
        )
    export("importance-inputs", inputs)
    export("importance", imp)
    output(
        fig,
        "importance",
        "Hyperparameter importance",
        "Minimum ten observations and variation in every parameter. The common epoch includes later prunes and describes early performance only.",
    )
    notes += [
        "Full-fit importance requires at least ten completed trials and variation in every parameter.",
        "The shared epoch includes later prunes. Small adaptive samples limit interpretation.",
    ]
    return notes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (E / "report.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if args.final or not (OUT / "importance.json").exists():
            report(args.final)
