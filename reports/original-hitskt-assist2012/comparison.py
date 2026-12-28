"""Build the comparison from recorded aggregate metrics and selection locks."""

import csv
import json
from pathlib import Path

F = Path("reports/linear-joint/final")


def load(p):
    return json.loads(p.read_text())


names = {"assist2012": "ASSIST2012", "junyi": "Junyi", "ednet_kt1": "EdNet-KT1"}
fields = ["roc_auc", "accuracy", "precision", "recall", "f1", "mse", "loss"]
titles = ["ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "MSE", "BCE"]


def row(name, group, test, n):
    return dict(
        model=name,
        group=group,
        **{k: test.get(k) for k in fields},
        trainable_parameters=n,
    )


def comparisons(orig=None):
    ds = {}
    for d, title in names.items():
        test = load(F / f"{d}-heldout.json")
        assert test["selection"] == load(F / f"{d}-locked.json")
        hits = load(Path("experiments/hitskt") / d / "full/final_results.json")
        with open("reports/linear-width/results/width.csv") as stream:
            n = next(
                int(r["parameters"])
                for r in csv.DictReader(stream)
                if r["dataset"] == d
                and int(r["width"]) == test["selection"]["config"]["width"]
            )
        rows = [
            row("CLA selected", "Selected", test["metrics"], n),
            row("CLA default", "Baseline", hits["test"], hits["trainable_parameters"]),
        ]
        if d == "assist2012" and orig is not None:
            rows.append(
                row(
                    "Original HiTSKT",
                    "Official",
                    orig["test"],
                    orig["trainable_parameters"],
                )
            )
        for model in ["DKT", "DKVMN", "SAKT", "RKT"]:
            run = Path("experiments") / model.lower() / d / "full"
            if not (run / "_SUCCESS").exists():
                assert d == "ednet_kt1" and model == "DKT"
                rows.append(
                    row(
                        model,
                        "Incomplete",
                        {},
                        load(run / "config.json")["trainable_parameters"],
                    )
                )
                continue
            f = load(run / "final_results.json")
            assert (
                f["test"]["targets"] == test["metrics"]["targets"]
                and f["test"]["threshold"] == 0.5
                and f["seed"] == 42
            )
            rows.append(row(model, "Baseline", f["test"], f["trainable_parameters"]))
        for r in csv.DictReader(open("report_graphs/ablation/ablation_results.csv")):
            if r["dataset"] == d and r["status"] == "verified":
                f = load(
                    Path("report_graphs/ablation")
                    / r["evidence_directory"]
                    / "final_results.json"
                )
                assert (
                    f["test"]["targets"] == test["metrics"]["targets"]
                    and f["test"]["threshold"] == 0.5
                )
                rows.append(
                    row(
                        r["architecture"],
                        "Ablation",
                        f["test"],
                        f["trainable_parameters"],
                    )
                )
        ds[d] = rows

    return ds


def peak(rows, k):
    return (min if k in ("loss", "mse") else max)(
        r[k] for r in rows if r[k] is not None
    )


if __name__ == "__main__":
    import sys

    sys.path.append("/workspace/hitskt-recovery/original-assist2012/XlsxWriter")
    import xlsxwriter

    path = Path("reports/original-hitskt-assist2012")
    assert not (
        path / "final_results.json"
    ).exists(), "Use publish.py after official evaluation"
    ds = comparisons()
    ds["assist2012"].insert(
        2,
        row(
            "Original HiTSKT",
            "Pending",
            {},
            load(path / "preflight.json")["config"]["parameters"],
        ),
    )
    with xlsxwriter.Workbook("model_comparison.xlsx") as book:
        heading = book.add_format(
            {
                "bold": True,
                "bg_color": "#17364C",
                "font_color": "white",
                "valign": "vcenter",
            }
        )
        note = book.add_format(
            {
                "font_color": "#17364C",
                "text_wrap": True,
                "valign": "vcenter",
                "bg_color": "#EDF3F6",
            }
        )
        metric = book.add_format({"num_format": "0.0000000"})
        lead = book.add_format(
            {
                "num_format": "0.0000000",
                "bold": True,
                "bg_color": "#D7EFE8",
                "font_color": "#076461",
            }
        )
        count = book.add_format({"num_format": "#,##0"})
        for d, rows in ds.items():
            sh = book.add_worksheet(names[d])
            sh.hide_gridlines(2)
            sh.set_landscape()
            sh.fit_to_pages(1, 1)
            sh.freeze_panes(4, 2)
            sh.set_column(0, 0, 34)
            sh.set_column(1, 8, 15)
            sh.set_column(9, 9, 21)
            sh.set_default_row(23)
            sh.merge_range(
                0,
                0,
                0,
                9,
                names[d] + "    /    Held-out comparison    /    26 December 2026",
                heading,
            )
            sh.merge_range(
                1,
                0,
                1,
                9,
                "CLA denotes causal linear attention. Green marks the best value within 0.000001. Lower MSE and BCE are better. Missing test scores are excluded. "
                + {
                    "assist2012": "The official model passed CPU checks and awaits training and evaluation.",
                    "junyi": "Default threshold metrics use the original record. The replay discrepancy remains open.",
                    "ednet_kt1": "The selected and default models share a checkpoint. The extension uses validation only.",
                }[d],
                note,
            )
            sh.set_row(1, 42)
            sh.write_row(
                3, 0, ["Model", "Group"] + titles + ["Trainable parameters"], heading
            )
            for i, r in enumerate(rows, 4):
                sh.write_row(i, 0, [r["model"], r["group"]])
                for j, k in enumerate(fields, 2):
                    v = r[k]
                    if v is None:
                        sh.write(i, j, "—")
                    else:
                        sh.write_number(
                            i, j, v, lead if abs(v - peak(rows, k)) <= 1e-6 else metric
                        )
                sh.write_number(i, 9, r["trainable_parameters"], count)
            sh.autofilter(3, 0, 3 + len(rows), 9)
            print(d, len(rows), peak(rows, "roc_auc"))
