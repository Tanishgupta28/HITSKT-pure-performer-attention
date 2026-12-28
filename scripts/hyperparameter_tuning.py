"""Publish one CLA tuning table from the exported study histories, without training."""

import argparse
from datetime import datetime
import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

sys.path.append("/workspace/hitskt-recovery/original-assist2012/XlsxWriter")
import xlsxwriter

OUTPUT = Path("hyperparameter_tables")
NAME = "hyperparameter_tuning"
TITLE = "Hyperparameter tuning for HiTSKT with Causal Linear Attention"
DATASETS = {"assist2012": "ASSIST2012", "junyi": "Junyi", "ednet_kt1": "EdNet-KT1"}
JOINT = Path("reports/linear-joint")
PILOT = Path("reports/linear-stage/results/optuna-assist2012.json")
PARAMS = ("learning_rate", "width", "dropout", "maximum_batch_size")
HEADERS = (
    "Dataset",
    "Trial\nnumber",
    "Learning\nrate",
    "Embedding\ndimension",
    "Attention\nheads",
    "Dropout\nrate",
    "Maximum\nbatch size",
    "Best validation\nROC-AUC",
    "Trial\norigin",
    "Trial status",
)


def load(path):
    return json.loads(path.read_text())


def verify(directory, rows, heads, pilot=False):
    """Read a consistent SQLite snapshot and match every reported trial and peak."""
    assert load(directory / "study.json")["config"]["heads"] == heads
    with sqlite3.connect(
        (directory / "study.db").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        db.execute("BEGIN")
        assert db.execute("SELECT direction FROM study_directions").fetchall() == [
            ("MAXIMIZE",)
        ]
        trials = db.execute(
            """SELECT trial_id, number, state, value, max(intermediate_value),count(step)
                    FROM trials LEFT JOIN trial_values USING(trial_id)
                    LEFT JOIN trial_intermediate_values USING(trial_id)
                    GROUP BY trial_id ORDER BY number"""
        ).fetchall()
        for r, (tid, num, state, value, peak, steps) in zip(rows, trials, strict=True):
            assert num == r["number" if pilot else "trial"]
            assert state == {
                "INTERRUPTED": "FAIL",
                "OOM": "FAIL",
                "DUPLICATE": "PRUNED",
            }.get(r["status"], r["status"])
            params = {}
            for k, x, dist in db.execute(
                "SELECT param_name,param_value,distribution_json FROM trial_params WHERE trial_id=?",
                (tid,),
            ):
                choices = json.loads(dist)["attributes"].get("choices")
                params[k] = choices[int(x)] if choices else x
            if state == "WAITING":
                # A queued continuation has no sampled parameters or scores yet.
                rid = r["resume_id"]
                assert rid is not None and not params and not steps
                fixed = json.loads(
                    db.execute(
                        "SELECT value_json FROM trial_system_attributes WHERE trial_id=? AND key='fixed_params'",
                        (tid,),
                    ).fetchone()[0]
                )
                source = next(item for item in rows if item["trial"] == rid)
                assert fixed == {k: source[k] for k in PARAMS}
                assert (
                    json.loads(
                        db.execute(
                            "SELECT value_json FROM trial_user_attributes WHERE trial_id=? AND key='resume_id'",
                            (tid,),
                        ).fetchone()[0]
                    )
                    == rid
                )
                continue
            assert params == {k: r[k] for k in PARAMS}
            attrs = dict(
                db.execute(
                    "SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?",
                    (tid,),
                )
            )
            assert ("reference" in attrs) == (
                bool(r.get("reference")) if pilot else r["origin"] == "reference"
            )
            assert peak == (
                max(r["intermediate"].values(), default=None)
                if pilot
                else r["best_validation_auc"]
            ), num
            assert steps == (len(r["intermediate"]) if pilot else r["epochs"])
            if state == "COMPLETE":
                assert value == peak == r["objective"]


def records(live):
    groups = []
    for d, dataset in DATASETS.items():
        ednet = d == "ednet_kt1"
        trials = load(
            JOINT / ("ednet-extension/trials.json" if ednet else f"final/{d}.json")
        )
        contract = load(Path("reports/research-release/contracts") / (d + ".json"))
        heads = contract["config"]["heads"]
        assert heads == load(JOINT / "final" / f"{d}-locked.json")["config"]["heads"]
        if live:
            verify(live / d, trials, heads)
        valid = [r for r in trials if r["status"] == "COMPLETE"]
        best = max(valid, key=lambda r: r["best_validation_auc"])
        # An interrupted trial and its continuation represent one attempt.
        closed = {
            r["resume_id"] if r["resume_id"] is not None else r["trial"]
            for r in trials
            if r["origin"] == "joint" and r["status"] in {"COMPLETE", "PRUNED", "OOM"}
        }
        ongoing = len(closed) < 20 or any(
            r["status"] in {"RUNNING", "WAITING"} for r in trials
        )
        group = []

        def add(r, num, auc, origin, status, highlight=False):
            assert r["dataset"] == d and 0 <= auc <= 1
            group.append(
                (
                    (
                        dataset,
                        num,
                        r["learning_rate"],
                        r["width"],
                        heads,
                        r["dropout"],
                        r["maximum_batch_size"],
                        auc,
                        origin,
                        status,
                    ),
                    highlight,
                )
            )

        for r in trials:
            if r["best_validation_auc"] is None:
                continue
            status = r["status"].title()
            if r is best:
                status = "Provisional" if ongoing else "Selected"
            elif r["status"] == "RUNNING":
                status = f"Running ({r['epochs']} epochs)"
            elif r["resume_id"] is not None and r["status"] == "COMPLETE":
                status = "Complete (resumed)"
            add(
                r,
                r["trial"],
                r["best_validation_auc"],
                {"joint": "Optuna", "reference": "Imported"}[r["origin"]],
                status,
                r is best,
            )
        if d == "assist2012":
            pilot = load(PILOT)
            if live:
                verify(live.parent / "cla-stage/optuna-assist2012", pilot, heads, True)
            # The pilot reused two references and skipped a duplicate before training.
            prior = {tuple(r[k] for k in PARAMS) for r in trials}
            for r in pilot:
                if not r["intermediate"] or tuple(r[k] for k in PARAMS) in prior:
                    continue
                assert r["status"] == "COMPLETE" and not r.get("reference")
                add(
                    r,
                    "P" + str(r["number"]),
                    max(r["intermediate"].values()),
                    "Optuna",
                    "Pilot (2 epochs)",
                )
        assert sum(flag for _, flag in group) == 1
        groups.append(group)
        print(
            dataset,
            len(group),
            "rows, leader",
            best["trial"],
            best["best_validation_auc"],
        )
    return groups


def workbook(path, groups, notes):
    with xlsxwriter.Workbook(path) as book:
        book.set_properties({"title": TITLE})
        sheet = book.add_worksheet("Hyperparameter tuning")
        sheet.set_landscape()
        sheet.set_paper(9)
        sheet.set_print_scale(78)
        sheet.set_margins(0.32, 0.32, 0.65, 0.55)
        sheet.set_header('&C&"Times New Roman,Bold"&13' + TITLE)
        sheet.set_footer('&C&"Times New Roman,Regular"&10&P')
        sheet.hide_gridlines(2)
        sheet.freeze_panes(1, 2)
        sheet.repeat_rows(0)
        sheet.center_horizontally()

        def style(bold=False, number="General", header=False):
            return book.add_format(
                {
                    "font_name": "Times New Roman",
                    "font_size": 12,
                    "font_color": "black",
                    "bg_color": "white",
                    "bold": bold,
                    "border": 1,
                    "border_color": "black",
                    "align": "center",
                    "valign": "vcenter",
                    "text_wrap": header,
                    "num_format": number,
                }
            )

        formats = {
            (b, k): style(
                b,
                {2: "0.000000000000", 5: "0.0000000000", 7: "0.000000000"}.get(
                    k, "General"
                ),
            )
            for b in (False, True)
            for k in range(10)
        }
        sheet.set_row(0, 36)
        sheet.write_row(
            0, 0, [h.replace("\n", " ") for h in HEADERS], style(True, header=True)
        )
        for j, w in enumerate([16, 10, 20, 15, 12, 18, 14, 17, 12, 23]):
            sheet.set_column(j, j, w)
        index = 1
        breaks = []
        for group in groups:
            for row, bold in group:
                sheet.set_row(index, 18)
                for k, v in enumerate(row):
                    sheet.write(index, k, v, formats[bold, k])
                index += 1
            breaks.append(index)
        sheet.set_h_pagebreaks(breaks[:-1])
        for n, text in enumerate(notes):
            sheet.write_comment(0, [7, 1, 9][n], text, {"width": 340, "height": 70})


def display(r):
    precision = {2: 12, 5: 10, 7: 9}
    return [
        f"{x:.{precision[k]}f}" if k in precision else str(x) for k, x in enumerate(r)
    ]


def latex(groups, notes, continuous=False):
    page = "paperwidth=297mm,paperheight=500mm" if continuous else "a4paper,landscape"
    header = " & ".join(
        r"\textbf{\begin{tabular}{@{}c@{}}" + s.replace("\n", r"\\") + r"\end{tabular}}"
        for s in HEADERS
    )
    lines = [
        r"% Standalone paper table. Run pdfLaTeX twice. The longtable can also be included in a single-column landscape page.",
        r"\documentclass[10pt]{article}",
        r"\usepackage{times,longtable}",
        r"\usepackage[" + page + r",hmargin=10mm,vmargin=10mm]{geometry}",
        r"\pagestyle{empty}",
        r"\setlength{\tabcolsep}{7pt}",
        r"\setlength{\arrayrulewidth}{0.35pt}",
        r"\renewcommand{\arraystretch}{1.17}",
        r"\setlength{\LTcapwidth}{0.9\textwidth}",
        r"\setlength{\LTpre}{0pt}",
        r"\setlength{\LTpost}{4pt}",
        r"\begin{document}",
        r"\begin{longtable}{|c|c|c|c|c|c|c|c|c|c|}",
        r"\caption{\textbf{" + TITLE + r"}}\label{tab:hitskt-tuning}\\",
        r"\hline",
        header + r" \\ \hline",
        r"\endfirsthead",
        r"\caption[]{\textbf{" + TITLE + r"} (continued)}\\",
        r"\hline",
        header + r" \\ \hline",
        r"\endhead",
        r"\endfoot",
        r"\endlastfoot",
    ]
    for i, group in enumerate(groups):
        if i:
            lines.append(r"\hline" if continuous else r"\pagebreak")
        for row, bold in group:
            values = display(row)
            if bold:
                values = [r"\textbf{" + v + "}" for v in values]
            lines.append(" & ".join(values) + r" \\ \hline")
    lines.extend(
        [
            r"\end{longtable}",
            r"\noindent\makebox[\linewidth][c]{\parbox{675pt}{\small\textit{Notes.} "
            + " ".join(notes)
            + "}}",
            r"\end{document}",
        ]
    )
    return "\n".join(lines) + "\n"


def compile_table(folder, stem):
    for _ in range(2):
        process = subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                stem + ".tex",
            ],
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.returncode:
            raise RuntimeError(process.stdout[-1300:])
    if "Overfull" in process.stdout or (
        stem == "continuous" and "(1 page," not in process.stdout
    ):
        raise RuntimeError("Inspect table layout before publishing")
    for line in process.stdout.splitlines():
        if "Overfull" in line or "Warning" in line or "Output written" in line:
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-live", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError(
            "Run with Python assertions enabled for evidence verification."
        )
    report = JOINT / "ednet-extension/report.txt"
    heading = report.read_text().splitlines()[0]
    snapshot = datetime.strptime(heading.rsplit(" | ", 1)[1], "%Y-%m-%d %H:%M:%S UTC")
    groups = records(args.verify_live)
    if report.read_text().splitlines()[0] != heading:
        raise RuntimeError(
            "The EdNet export changed during verification. Refresh the table again."
        )
    notes = [
        f"Study snapshot on {snapshot:%d %B %Y at %H:%M UTC}. "
        "Bold rows have the highest validation ROC-AUC among completed full-study trials. Provisional denotes an ongoing study.",
        "P2 and P4 are two-epoch pilots.",
        "EdNet-KT1 trial 6 resumed trial 5. Pilot, pruned and unfinished trials show their best observed scores and are ineligible for selection.",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / (NAME + ".tex")).write_text(latex(groups, notes))
        (folder / "continuous.tex").write_text(latex(groups, notes, True))
        workbook(folder / (NAME + ".xlsx"), groups, notes)
        compile_table(folder, NAME)
        compile_table(folder, "continuous")
        subprocess.run(
            ["pdftoppm", "-singlefile", "-r", "360", "-gray", "continuous.pdf", "page"],
            cwd=folder,
            check=True,
        )
        with Image.open(folder / "page.pgm") as img:
            box = ImageOps.invert(img).getbbox()
            ImageOps.expand(img.crop(box), border=80, fill=255).save(
                folder / (NAME + ".png"), dpi=(360, 360)
            )
        for ext in ["xlsx", "tex", "pdf", "png"]:
            file = folder / (NAME + "." + ext)
            (OUTPUT / file.name).write_bytes(file.read_bytes())


if __name__ == "__main__":
    main()
