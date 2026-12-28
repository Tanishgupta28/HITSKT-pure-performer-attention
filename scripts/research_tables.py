"""Render paper tables from checked experiment exports, without any training imports."""

import argparse
import datetime
import json
from pathlib import Path
import sqlite3
import sys
import textwrap
import zipfile
from xml.etree import ElementTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.append("/workspace/hitskt-recovery/original-assist2012/XlsxWriter")
import xlsxwriter

root = Path("hyperparameter_tables")
J = Path("reports/linear-joint")
F = J / "final"
O = Path("reports/original-hitskt-assist2012")
names = {"assist2012": "ASSIST2012", "junyi": "Junyi", "ednet_kt1": "EdNet-KT1"}


def read(path):
    return json.loads(path.read_text())


def snapshot(live):
    results = read(F / "results.json")
    output = {}
    for d in names:
        hist = read(Path("experiments/hitskt") / d / "full/config.json")
        lock = read(F / f"{d}-locked.json")
        evals = read(F / f"{d}-heldout.json")
        assert evals["selection"] == lock
        plan = read(J / "plans" / f"{d}.json")
        rows = read(
            J / "ednet-extension/trials.json" if d == "ednet_kt1" else F / f"{d}.json"
        )
        if live:
            directory = live / d
            study = read(directory / "study.json")
            assert study["plan"] == plan
            with sqlite3.connect(f"file:{directory}/study.db?mode=ro", uri=True) as c:
                c.execute("BEGIN")
                assert c.execute("PRAGMA integrity_check").fetchone() == ("ok",)
                assert c.execute(
                    "SELECT direction FROM study_directions"
                ).fetchone() == ("MAXIMIZE",)
                data = c.execute(
                    "SELECT trial_id,number,state,value FROM trials LEFT JOIN trial_values USING(trial_id) ORDER BY number"
                ).fetchall()
                assert len(data) == len(rows)
                for (tid, n, state, val), r in zip(data, rows):
                    assert r["trial"] == n
                    assert (
                        r["status"] == state
                        or (
                            state == "FAIL"
                            and r["status"] in {"INTERRUPTED", "OOM", "FAILED"}
                        )
                        or (state == "PRUNED" and r["status"] == "DUPLICATE")
                    )
                    if state == "COMPLETE":
                        assert r["objective"] == val == r["best_validation_auc"]
                    for key, v, desc in c.execute(
                        "SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?",
                        (tid,),
                    ):
                        choices = json.loads(desc)["attributes"].get("choices")
                        assert r[key] == (choices[int(v)] if choices else v)
            for field in (
                "heads",
                "width",
                "feedforward_width",
                "learning_rate",
                "epoch_ceiling",
                "dropout",
                "maximum_batch_size",
            ):
                assert hist[field] == study["config"][field]
        assert hist["early_stopping_patience"] == 5
        joint = {}
        for r in rows:
            if r["origin"] == "joint" and r["status"] not in ("WAITING", "DUPLICATE"):
                joint[r["resume_id"] if r["resume_id"] is not None else r["trial"]] = r
        attempts = list(joint.values())
        complete = [r for r in attempts if r["status"] == "COMPLETE"]
        best = max(complete, key=lambda r: r["objective"])
        if live:
            cfg = read(Path(best["source"]) / "result.json")
            assert cfg["best_validation_auc"] == best["objective"]
            for key in ("width", "learning_rate", "dropout", "maximum_batch_size"):
                assert cfg[key] == best[key]
        selected = rows[lock["trial"]]
        assert selected["objective"] == lock["validation_auc"]
        baseline = read(Path("experiments/hitskt") / d / "full/final_results.json")
        assert baseline["best_validation_auc"] == rows[0]["objective"]
        result = next(x for x in results if x["dataset"] == d)
        assert result["test_roc_auc"] == evals["metrics"]["roc_auc"]
        output[d] = dict(
            plan=plan,
            config=lock["config"],
            baseline=rows[0],
            baseline_test=baseline["test"]["roc_auc"],
            best=best,
            selected=selected,
            test=evals["metrics"]["roc_auc"],
            imports=sum(x["origin"] == "reference" for x in rows),
            complete=len(complete),
            pruned=sum(x["status"] == "PRUNED" for x in attempts),
            active=sum(x["status"] == "RUNNING" for x in attempts),
            oom=sum(x["status"] == "OOM" for x in attempts),
            target=20,
        )
    return list(output.values())


def tables(live):
    rec = snapshot(live)
    pre = read(O / "preflight.json")
    a = pre["config"]["arguments"]
    original = (
        read(O / "final_results.json") if (O / "final_results.json").exists() else None
    )
    if original:
        assert read(O / "locked.json")["sha256"] == original["checkpoint_sha256"]
        assert original["test"]["targets"] == 901241
    label = (
        "Complete"
        if original
        else "Training" if (O / "epochs.json").exists() else "Queued"
    )
    asof = read(J / "ednet-extension/additional.json")
    state = f"EdNet extension through trial {asof[-1]['trial']} ({asof[-1]['status'].lower()})"
    prefix = ["Parameter", *names.values()]
    orig = []

    def one(key, value):
        orig.append([key, str(value), "—", "—"])

    one("Status", label)
    one("Attention", "Softmax + time weighting")
    for key, field in [
        ("Embedding dimension", "embedding_size"),
        ("Learning rate", "learning_rate"),
        ("Dropout", "dropout"),
        ("Batch size", "batch_size"),
        ("Attention heads", "n_head"),
    ]:
        one(key, a[field])
    one("Key / value per head", f"{a['d_k']} / {a['d_v']}")
    one("Feed-forward dimension", a["d_inner"])
    one("Encoder / decoder layers", "1 + 1 + 1 / 1")
    one("Prior sessions", "15 + session EOS")
    one("Action slots per session", "63 + EOS")
    one("Epoch ceiling / patience", f"{a['epoch_num']} / 5")
    one("Optimizer", "Adam")
    one("Loss", "BCE, batch sum")
    one("Seed", a["seed"])
    one("Token budget", "Fixed windows")
    one("Trainable parameters", f"{pre['config']['parameters']:,}")
    one(
        "Best validation ROC-AUC",
        f"{original['best_validation_auc']:.7f}" if original else "Pending",
    )
    one(
        "Held-out ROC-AUC",
        f"{original['test']['roc_auc']:.7f}" if original else "Pending",
    )
    yield (
        "01_original",
        "Original HiTSKT",
        "Official HiTSKT architecture",
        prefix,
        orig,
        "Only ASSIST2012 uses the official implementation. A dash means no corresponding run. Encoder depths refer to action, session and shifted correctness. Overlapping windows score each target once.",
    )
    for key, slug, name, title, foot in [
        (
            "baseline",
            "02_baseline",
            "CLA baseline",
            "Causal linear attention before optimisation",
            "Historic defaults from the full benchmark. Each batch respects the example cap and token budget. Action sequences retain their original lengths.",
        ),
        (
            "search",
            "03_search",
            "Optuna search",
            "Joint Optuna search space",
            state
            + ". Counts exclude imports and collapse resumptions. Pending includes running and unstarted attempts. Each sampler invocation uses seed 42 plus the existing record count.",
        ),
        (
            "best",
            "04_sampled",
            "Best sampled",
            "Best newly sampled configurations",
            state
            + ". Only completed new trials qualify. No additional test evaluation was run for these candidates. Exact decimals are in the companion JSON.",
        ),
        (
            "selected",
            "05_selected",
            "Locked selections",
            "Configurations locked for test evaluation",
            "All three winners were imported before sampling. Selection used validation ROC-AUC only. The EdNet extension has no effect on the original test lock.",
        ),
    ]:
        cols = []
        for i, r in enumerate(rec):
            search = key == "search"
            cfg = r["config"]
            t = r["baseline"] if search else r[key]
            grid = r["plan"]["grid"]
            h = cfg["heads"]
            val = {}
            if not search:
                val["Trial and origin"] = f"#{t['trial']}  " + (
                    "sampled" if key == "best" else "imported"
                )
            val["Embedding dimension"] = (
                ", ".join(map(str, grid["width"])) if search else t["width"]
            )
            val["Learning rate"] = (
                f"{grid['learning_rate'][0]:g} to {grid['learning_rate'][1]:g} (log)"
                if search
                else t["learning_rate"]
            )
            val["Dropout"] = (
                f"{grid['dropout'][0]:g} to {grid['dropout'][1]:g} (linear)"
                if search
                else t["dropout"]
            )
            val["Training batch cap"] = (
                ", ".join(map(str, grid["maximum_batch_size"]))
                if search
                else t["maximum_batch_size"]
            )
            val["Attention heads"] = h
            val["Key / value per head"] = (
                ("Both = width / " + str(h))
                if search
                else " / ".join([str(t["width"] // h)] * 2)
            )
            val["Feed-forward dimension"] = cfg["feedforward_width"]
            val["Encoder / decoder layers"] = (
                f"{cfg['action_layers']} + {cfg['session_layers']} + {cfg['correct_layers']} / {cfg['decoder_layers']}"
            )
            val["Prior sessions"] = cfg["history_sessions"]
            val["Action length"] = "Variable, untruncated"
            val["Epoch ceiling / patience"] = f"{cfg['epoch_ceiling']} / 5"
            val["Optimizer"] = "Adam"
            val["Loss"] = "Masked BCE, mean"
            val["Training seed"] = cfg["seed"]
            val["Token budget"] = f"{cfg['token_budget']:,}"
            if search:
                val["Objective"] = "Max. validation AUC"
                val["Sampler"] = "TPE, 3 startup, 24 EI"
                val["Pruner"] = "Median, 1 startup"
                val["Warm-up epochs"] = r["plan"]["pruning_warmup"]
                val["Imported full runs"] = r["imports"]
                val["Completed / pruned"] = f"{r['complete']} / {r['pruned']}"
                if any(item["oom"] for item in rec):
                    val["Out of memory"] = r["oom"]
                pending = r["target"] - r["complete"] - r["pruned"] - r["oom"]
                val["Pending (active)"] = f"{pending} ({r['active']})"
                val["Target attempts"] = r["target"]
                val["Best new validation AUC"] = f"{r['best']['objective']:.7f}"
                val["Locked validation AUC"] = f"{r['selected']['objective']:.7f}"
                val["Locked test ROC-AUC"] = f"{r['test']:.7f}"
            else:
                val["Best / total epochs"] = f"{t['best_epoch']} / {t['epochs']}"
                val["Validation ROC-AUC"] = f"{t['objective']:.7f}"
                val["Validation BCE"] = f"{t['validation_loss']:.7f}"
                val["Held-out ROC-AUC"] = (
                    "Not evaluated"
                    if key == "best"
                    else format(
                        r["baseline_test"] if key == "baseline" else r["test"], ".7f"
                    )
                )
            cols.append(val)
        yield (
            slug,
            name,
            title,
            prefix,
            [[k] + [str(c[k]) for c in cols] for k in cols[0]],
            foot,
        )
    (root / "evidence.json").write_text(
        json.dumps(
            {"official": pre["config"], "official_results": original, "studies": rec},
            indent=2,
        )
        + "\n"
    )


def render(t, workbooks, pdf):
    slug, sheet, title, cols, rows, note = t
    numeric_rows = rows
    rows = [
        (
            [row[0]] + [format(float(v), ".10g") for v in row[1:]]
            if row[0] in ("Learning rate", "Dropout")
            and slug in ("02_baseline", "04_sampled", "05_selected")
            else row
        )
        for row in numeric_rows
    ]
    n = len(rows)
    dark = "#17364C"
    teal = "#086764"
    pale = "#DEEFEB"
    fig = plt.figure(figsize=(10.8, 2.12 + 0.305 * n))
    height = fig.get_figheight()
    fig.text(
        0.036,
        1 - 0.30 / height,
        "H i T S K T     /     R E S E A R C H     T A B L E     " + slug[:2],
        fontsize=8,
        color=teal,
        weight="bold",
    )
    fig.text(0.035, 1 - 0.65 / height, title, fontsize=17, color=dark, weight="bold")
    ax = fig.add_axes([0.035, 0.86 / height, 0.93, (0.305 * n + 0.42) / height])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-n, 1.35)
    for j, vals in enumerate([cols] + rows):
        y = 1 - j
        highlight = vals[0] in (
            "Validation ROC-AUC",
            "Held-out ROC-AUC",
            "Locked test ROC-AUC",
            "Best validation ROC-AUC",
        )
        bg = dark if j == 0 else pale if highlight else "#F2F6F8" if j % 2 else "white"
        ax.add_patch(
            plt.Rectangle(
                (0, y - 1), 1, 1.35 if j == 0 else 1, facecolor=bg, edgecolor="none"
            )
        )
        for i, (x, v) in enumerate(zip([0.012, 0.407, 0.646, 0.883], vals)):
            s = ax.text(
                x,
                y - 0.5 + (0.17 if not j else 0),
                v,
                ha="left" if i == 0 else "center",
                va="center",
                fontsize=10.3 if i == 0 else 10.0,
                color="white" if not j else teal if highlight else dark,
                weight="bold" if not j or highlight else "normal",
            )
    ax.axhline(-n, color=dark, lw=1.6)
    fig.text(
        0.036,
        0.69 / height,
        textwrap.fill(note, 130),
        ha="left",
        va="top",
        fontsize=9,
        color="#395367",
        linespacing=1.45,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in ax.texts:
        box = item.get_window_extent(renderer)
        assert box.x0 >= ax.bbox.x0 and box.x1 <= ax.bbox.x1, (slug, item.get_text())
    fig.savefig(root / (slug + ".png"), dpi=400)
    fig.savefig(root / (slug + ".pdf"))
    pdf.savefig(fig)
    plt.close(fig)
    for book in workbooks:
        sh = book.add_worksheet(sheet)
        sh.hide_gridlines(2)
        sh.freeze_panes(3, 1)
        sh.set_paper(9)
        sh.fit_to_pages(1, 1)
        sh.set_margins(0.25, 0.25, 0.4, 0.4)
        sh.set_column(0, 0, 34)
        sh.set_column(1, 3, 28)
        sh.set_default_row(22)

        def fmt(bg, fg, bold=False, left=False, size=11, wrap=False):
            return book.add_format(
                dict(
                    bg_color=bg,
                    font_color=fg,
                    bold=bold,
                    align="left" if left else "center",
                    valign="vcenter",
                    font_size=size,
                    indent=1 if left else 0,
                    text_wrap=wrap,
                )
            )

        sh.merge_range(0, 0, 0, 3, title, fmt(dark, "white", True, True, 16))
        sh.set_row(0, 35)
        sh.merge_range(
            1, 0, 1, 3, "HiTSKT    /    Table " + slug[:2], fmt(pale, teal, True, True)
        )
        sh.write_row(2, 0, cols, fmt(teal, "white", True))
        for j, row in enumerate(numeric_rows, 3):
            hl = "AUC" in row[0]
            for k, v in enumerate(row):
                f = fmt(
                    pale if hl else "#F2F6F8" if j % 2 else "#FFFFFF",
                    teal if hl else dark,
                    hl,
                    k == 0,
                )
                try:
                    number = float(
                        v.replace(",", "") if v.count(",") == 1 and ", " not in v else v
                    )
                except ValueError:
                    sh.write_string(j, k, v, f)
                else:
                    f.set_num_format(
                        "0.0000000"
                        if hl or "BCE" in row[0]
                        else (
                            "#,##0"
                            if number.is_integer()
                            else (
                                "0.0#########E+00" if number < 0.001 else "0.0#########"
                            )
                        )
                    )
                    sh.write_number(j, k, number, f)
        sh.merge_range(
            n + 4, 0, n + 4, 3, note, fmt("#F2F6F8", dark, False, True, 10, True)
        )
        sh.set_row(n + 4, 53)

    def escape(v):
        return (
            v.replace("—", r"\textemdash{}")
            .replace("#", r"\#")
            .replace("_", r"\_")
            .replace("%", r"\%")
            .replace("&", r"\&")
        )

    tex = [
        r"% Requires booktabs, graphicx",
        r"\begin{table*}[tbp]",
        r"\centering\small",
        r"\caption{" + title + "}",
        r"\label{tab:hitskt-" + slug[3:] + "}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.09}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lccc@{}}",
        r"\toprule",
        " & ".join(r"\textbf{" + v + "}" for v in cols) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if row[0] in ("Objective", "Best / total epochs", "Best validation ROC-AUC"):
            tex.append(r"\midrule")
        tex.append(" & ".join(map(escape, row)) + r" \\")
    tex.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize "
            + escape(note)
            + r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    (root / (slug + ".tex")).write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify-live", type=Path)
    args = p.parse_args()
    root.mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    with (
        PdfPages(root / "all_tables.pdf") as pdf,
        xlsxwriter.Workbook(str(root / "all_tables.xlsx")) as book,
    ):
        for table in tables(args.verify_live):
            print(table[0], flush=True)
            with xlsxwriter.Workbook(str(root / (table[0] + ".xlsx"))) as single:
                render(table, [book, single], pdf)
    for file in root.glob("*.xlsx"):
        with zipfile.ZipFile(file) as z:
            assert z.testzip() is None
            for k in z.namelist():
                if k.endswith(".xml"):
                    ElementTree.fromstring(z.read(k))
