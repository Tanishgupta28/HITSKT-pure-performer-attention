"""Produce comparison artifacts from saved data only. Run from the project root."""

import csv, json, sys, io, hashlib, zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = Path("/workspace/hitskt-recovery/original-assist2012")
sys.path.insert(0, str(A / "XlsxWriter"))
import xlsxwriter

H = Path("reports/original-hitskt-assist2012")
F = Path("reports/linear-joint/final")


def load(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


orig = load(H / "final_results.json")
epochs = load(H / "epochs.json")
lock = load(H / "locked.json")
assert lock["sha256"] == digest(A / "best.pt") == orig["checkpoint_sha256"]
assert (
    orig["best_epoch"] == max(epochs, key=lambda x: x["validation"]["roc_auc"])["epoch"]
)
assert len(epochs) == orig["epochs_completed"]
assert orig["test"]["targets"] == 901241 and orig["test"]["threshold"] == 0.5
assert (
    orig["test_coverage"]["ordered_ids_sha256"]
    == load(
        Path(
            "report_graphs/ablation/evidence/assist2012/no_dropout/dataset_verification.json"
        )
    )["splits"]["test"]["ordered_event_id_sha256"]
)
for r in epochs:
    assert r["train"]["targets"] == 3353476 and r["validation"]["targets"] == 918746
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


ds = {}
for d, title in names.items():
    test = load(F / f"{d}-heldout.json")
    assert test["selection"] == load(F / f"{d}-locked.json")
    hits = load(Path("experiments/hitskt") / d / "full/final_results.json")
    n = (
        hits["trainable_parameters"]
        if d == "ednet_kt1"
        else load(Path(test["selection"]["checkpoint"]).parent / "result.json")[
            "parameters"
        ]
    )
    rows = [
        row("CLA selected", "Selected", test["metrics"], n),
        row("CLA default", "Baseline", hits["test"], hits["trainable_parameters"]),
    ]
    if d == "assist2012":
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
                row(r["architecture"], "Ablation", f["test"], f["trainable_parameters"])
            )
    ds[d] = rows


def peak(rows, k):
    return (min if k in ("loss", "mse") else max)(
        r[k] for r in rows if r[k] is not None
    )


def leader(rows, k):
    return " + ".join(
        r["model"] for r in rows if r[k] != None and abs(r[k] - peak(rows, k)) <= 1e-6
    )


def minus(a, b):
    return " ".join(f"{a[k]-b[k]:+10.7f}" for k in fields)


selected, default, official = ds["assist2012"][:3]
epoch = orig["best_epoch"]
info = [
    f"Original HiTSKT | ASSIST2012 | {orig['finished'][:10]}",
    "Official commit 928441f33a2b67d6e8e49990f26faee1ebd7cf69",
    f"Best validation AUC {orig['best_validation_auc']:.9f} at epoch {epoch} of {len(epochs)}. Seed 42.",
    f"Trainable parameters {orig['trainable_parameters']:,}. Training {orig['training_seconds']:.1f} seconds "
    f"({orig['training_seconds']/3600:.2f} h).",
    f"Training peak GPU allocation {orig['peak_allocated_bytes']/2**30:.2f} GiB, reserved {orig['peak_reserved_bytes']/2**30:.2f} GiB.",
    f"Test duration {orig['test_seconds']:.1f} seconds. {orig['test']['targets']:,} targets. Threshold 0.5.",
    "",
    f"{'Held-out comparison':<24}" + " ".join(f"{k:>10}" for k in titles),
]
for r in (official, default, selected):
    info.append(f"{r['model']:<24}" + " ".join(f"{r[k]:10.7f}" for k in fields))
info += [
    "",
    "Absolute differences, causal linear attention (CLA) minus original. Lower MSE and BCE are better.",
    f"{'Default minus original':<24}" + minus(default, official),
    f"{'Selected minus original':<24}" + minus(selected, official),
    "",
    "The matched comparison uses Adam LR 0.00005, width 256, FF 2048, one layer,",
    "four 64-dimensional heads, dropout 0.1, 15 history sessions, nominal batch 64,",
    "seed 42, 100-epoch limit and patience five. The selected CLA run uses LR 0.001.",
    "The selected comparison includes tuning. Neither isolates attention alone.",
    "Original uses a fixed action size of 64 including EOS, sliding overflow windows,",
    "question-attempt embeddings, and summed probability BCE. CLA uses variable lengths,",
    "a token-budget batch cap and mean logits BCE. Splits and scored events match.",
    "All outcomes are single-seed observations. No significance claim is made.",
    "See reports/original-hitskt-assist2012/README.md for provenance and verification.",
]
lines = info + [
    "",
    "PROJECT BENCHMARK | Test-set results",
    "* marks the strongest score including verified ablations. Ties use tolerance 1e-6.",
    "CLA default denotes the historical project HiTSKT with deterministic causal linear attention.",
    "Original HiTSKT is the official softmax model. Only ASSIST2012 has an official-model result.",
    "Ablation rows refer to CLA. All predictions use the common held-out targets within each dataset.",
]
for d, rows in ds.items():
    lines += [
        "",
        names[d] + " | Highest AUC: " + leader(rows, "roc_auc"),
        f"{'Model':<27}{'Group':<12}"
        + "".join(f"{k:>12}" for k in titles)
        + f"{'Trainable':>15}",
    ]
    for r in rows:
        vals = "".join(
            (
                "         N/A"
                if r[k] is None
                else f"{r[k]:11.7f}"
                + ("*" if abs(r[k] - peak(rows, k)) <= 1e-6 else " ")
            )
            for k in fields
        )
        lines.append(
            f"{r['model']:<27}{r['group']:<12}"
            + vals
            + f"{r['trainable_parameters']:15,}"
        )
    primary = [r for r in rows if r["group"] in ("Baseline", "Official")]
    other = primary + [r for r in rows if r["group"] == "Ablation"]
    top = max(primary, key=lambda r: r["roc_auc"])
    lines += [
        "",
        "CLA selected minus comparator in column order",
        f"{'Strongest primary AUC ('+top['model']+')':<39}"
        + "".join(f"{rows[0][k]-top[k]:+12.7f}" for k in fields),
    ]
    for label, group in [
        ("Strongest primary in each metric", primary),
        ("Strongest incl. ablations per metric", other),
    ]:
        lines.append(
            f"{label:<39}"
            + "".join(f"{rows[0][k]-peak(group,k):+12.7f}" for k in fields)
        )
    ext = max(
        (r for r in primary if r["model"] != "CLA default"), key=lambda r: r["roc_auc"]
    )
    lines.append(
        f"Highest primary AUC outside CLA: {ext['model']} {ext['roc_auc']:.7f}. Selected CLA difference {rows[0]['roc_auc']-ext['roc_auc']:+.7f}."
    )
notes = [
    "The ASSIST2012 preflight verified store hashes, target alignment, strict chronology, causal and padding masks.",
    "All three official-model target lists match the benchmark ordered event hashes. Test followed checkpoint locking.",
    "The EdNet CLA rows replay the same checkpoint and tie within 1e-6. The validation extension did not retest.",
    "EdNet DKT is incomplete. Only the no-dropout EdNet ablation has a verified test.",
    "Junyi default CUDA replay agrees in AUC. Four threshold metrics differ by up to 5.4e-6. Original values are retained.",
    "Archived baseline values match the benchmark index. Separate independent replay files are unavailable for some rows.",
    "The task is retrospective within-student correctness prediction. It does not establish real-time answer availability.",
    "History differs across models. DKT and DKVMN use 199 prior interactions, SAKT 99, RKT 49, HiTSKT 15 sessions.",
    "No comparable full AKT, ATKT or HawkesKT tests were found. Synthetic data and recommendation rankings are excluded.",
    "Sources: experiments/<model>/<dataset>/full/final_results.json and reports/combined_benchmark_results.csv",
    "reports/linear-joint/final/heldout.csv and the corresponding locked and heldout JSON files",
    "report_graphs/ablation/ablation_results.csv and its verified experiment folders",
    "reports/linear-width/junyi-discrepancy.md and reports/linear-stage/results/replays.csv",
    "reports/original-hitskt-assist2012/{preflight.json,locked.json,epochs.json,final_results.json,README.md}",
]
lines += ["", "VERIFICATION AND LIMITS", *notes]


def save(p, s):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(s)
    tmp.replace(p)


save(H / "overview.txt", "\n".join(info) + "\n")
with (H / "comparison.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(official))
    w.writeheader()
    w.writerows([official, default, selected])

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "pdf.fonttype": 42,
    }
)
for k, title, slug in [
    ("roc_auc", "ROC-AUC", "auc"),
    ("loss", "Binary cross-entropy per target", "loss"),
]:
    fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
    for split, c in [("train", "#325d8d"), ("validation", "#04816c")]:
        ax.plot(
            [r["epoch"] for r in epochs],
            [r[split][k] for r in epochs],
            "-o",
            color=c,
            label=split.title(),
            ms=4,
            lw=2,
        )
    ax.axvline(
        epoch,
        ls="--",
        color="#ba6428",
        lw=1.5,
        label=f"Best validation AUC, epoch {epoch}",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_title(
        "Original HiTSKT   /   ASSIST2012   /   " + title,
        loc="left",
        pad=16,
        weight="bold",
    )
    ax.set_xticks(range(1, len(epochs) + 1, max(1, len(epochs) // 14)))
    ax.grid(axis="y", alpha=0.23)
    ax.legend(frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(H / f"{slug}.{ext}", dpi=220)
    plt.close(fig)

book = xlsxwriter.Workbook(str(H / "model_comparison.xlsx"))


def style(**kw):
    return book.add_format(
        dict(font_name="Calibri", font_size=11, valign="vcenter", font_color="#18334A")
        | kw
    )


banner = style(
    bg_color="#14344F", font_color="white", bold=True, font_size=16, indent=1
)
subtitle = style(bg_color="#E8F2F6", text_wrap=True, indent=1)
head = style(
    bg_color="#216775", font_color="white", bold=True, align="center", text_wrap=True
)
note = style(text_wrap=True, indent=1)
num = "#,##0.0000000"
best = style(
    num_format=num, bg_color="#B8E9DB", font_color="#075A46", bold=True, align="center"
)
delta = style(
    num_format="+0.0000000;-0.0000000;0.0000000", align="center", bg_color="#FFF1D8"
)
formats = [
    (
        style(bg_color=c, indent=1),
        style(bg_color=c, num_format=num, align="center"),
        style(bg_color=c, num_format="#,##0", align="center"),
    )
    for c in ["#F2F6FA", "#FFFFFF"]
]


def sheet(name, caption, detail, widths):
    sh = book.add_worksheet(name)
    sh.hide_gridlines(2)
    sh.set_landscape()
    sh.fit_to_pages(1, 1)
    sh.set_zoom(85)
    sh.set_default_row(24)
    for i, width in enumerate(widths):
        sh.set_column(i, i, width)
    sh.merge_range(0, 0, 0, len(widths) - 1, caption, banner)
    sh.set_row(0, 36)
    sh.merge_range(1, 0, 1, len(widths) - 1, detail, subtitle)
    sh.set_row(1, 34)
    sh.freeze_panes(4, 1)
    return sh


def show(rows, sh):
    sh.write_row(3, 0, ["Model", "Group"] + titles + ["Trainable parameters"], head)
    sh.set_row(3, 35)
    for i, r in enumerate(rows, 4):
        txt, metric, integer = formats[i % 2]
        sh.write(i, 0, r["model"], txt)
        sh.write(i, 1, r["group"], txt)
        for j, k in enumerate(fields, 2):
            val = r[k]
            if val is None:
                sh.write(i, j, "N/A", txt)
            else:
                sh.write_number(
                    i, j, val, best if abs(val - peak(rows, k)) <= 1e-6 else metric
                )
        sh.write_number(i, 9, r["trainable_parameters"], integer)
    sh.autofilter(3, 0, 3 + len(rows), 9)


widths = [29, 17] + [15] * 7 + [20]
ss = sheet(
    "ASSIST2012 focus",
    "Original HiTSKT    /    ASSIST2012",
    "901,241 held-out targets. Green cells lead the three-way comparison. Lower MSE and BCE are better. CLA = HiTSKT with Causal Linear Attention.",
    widths,
)
show([official, default, selected], ss)
ss.merge_range(
    8,
    0,
    8,
    9,
    "Change from original HiTSKT    /    positive means a higher value",
    head,
)
ss.merge_range(9, 0, 9, 1, "Comparison", head)
ss.write_row(9, 2, titles + ["Learning rate"], head)
for i, (label, r, lr) in enumerate(
    [
        ("CLA default minus original", default, 5e-5),
        ("CLA selected minus original", selected, 0.001),
    ],
    10,
):
    ss.merge_range(i, 0, i, 1, label, formats[i % 2][0])
    for j, k in enumerate(fields, 2):
        ss.write_formula(
            i,
            j,
            "=" + chr(65 + j) + str(i - 4) + "-" + chr(65 + j) + "5",
            delta,
            r[k] - official[k],
        )
    ss.write(i, 9, lr, formats[i % 2][1])
for i, msg in enumerate(
    [
        info[2],
        info[3],
        info[4],
        info[5],
        "The matched baseline uses LR 0.00005. The selected configuration changes LR to 0.001. All use seed 42, width 256, four heads and dropout 0.1.",
        "Original uses fixed 64-slot windows and summed BCE. CLA uses dynamic token batching and mean BCE with logits. Interpret this as a system comparison.",
        "The other tabs show the complete benchmark, learning curves and evidence notes.",
    ],
    13,
):
    ss.merge_range(i, 0, i, 9, msg, subtitle if i % 2 else note)
    ss.set_row(i, 30)
for d, rows in ds.items():
    sh = sheet(
        names[d],
        names[d] + "    /    Held-out model comparison",
        "Green marks the best score, including verified ablations. Tolerance 0.000001. Lower MSE and BCE are better. Highest test AUC: "
        + leader(rows, "roc_auc"),
        widths,
    )
    show(rows, sh)
    p = len(rows) + 5
    sh.merge_range(
        p, 0, p, 9, "Selected CLA minus the strongest comparator for each metric", head
    )
    sh.merge_range(p + 1, 0, p + 1, 1, "Competitor pool", head)
    sh.write_row(p + 1, 2, titles, head)
    for j, (label, groups) in enumerate(
        [
            ("Primary including official", ("Official", "Baseline")),
            ("Primary and ablations", ("Official", "Baseline", "Ablation")),
        ]
    ):
        sh.merge_range(p + 2 + j, 0, p + 2 + j, 1, label, note)
        for ci, k in enumerate(fields, 2):
            sh.write(
                p + 2 + j,
                ci,
                rows[0][k] - peak([r for r in rows if r["group"] in groups], k),
                delta,
            )
    sh.merge_range(
        p + 5,
        0,
        p + 5,
        9,
        {"assist2012": notes[0], "junyi": notes[4], "ednet_kt1": notes[2]}[d],
        subtitle,
    )
sh = sheet(
    "Training",
    "ASSIST2012    /    Original HiTSKT training",
    "BCE per scored target. Selected epoch highlighted in green. Test observations are excluded from the learning curves.",
    [12, 17, 18, 16, 18, 17, 17, 17, 16],
)
sh.write_row(
    3,
    0,
    [
        "Epoch",
        "Training AUC",
        "Validation AUC",
        "Training BCE",
        "Validation BCE",
        "Epoch seconds",
        "Allocated GiB",
        "Reserved GiB",
        "Selection",
    ],
    head,
)
sh.set_row(3, 34)
for i, r in enumerate(epochs, 4):
    sel = r["epoch"] == epoch
    f, g, b = formats[i % 2]
    sh.write_number(i, 0, r["epoch"], b)
    for j, x in enumerate(
        [
            r["train"]["roc_auc"],
            r["validation"]["roc_auc"],
            r["train"]["loss"],
            r["validation"]["loss"],
            r["seconds"],
            r["peak_allocated"] / 2**30,
            r["peak_reserved"] / 2**30,
        ],
        1,
    ):
        sh.write_number(i, j, x, best if sel else g)
    sh.write(i, 8, "Selected" if sel else "", f)
for j, slug in enumerate(["auc", "loss"]):
    sh.insert_image(
        len(epochs) + 5 + 12 * j,
        0,
        str(H / f"{slug}.png"),
        {"x_scale": 0.71, "y_scale": 0.71},
    )
sh = sheet(
    "Method",
    "Evidence and interpretation",
    "All metrics are from completed runs. Refer to the saved experiment files for full precision.",
    [25, 25, 25, 25, 25, 25],
)
for i, t in enumerate([info[1]] + notes, 3):
    sh.merge_range(i, 0, i, 5, t, subtitle if i % 2 else note)
    sh.set_row(i, 35)
book.close()
with zipfile.ZipFile(H / "model_comparison.xlsx") as z:
    assert z.testzip() is None
    for name in z.namelist():
        if name.endswith(".xml"):
            ET.fromstring(z.read(name))
    assert (
        sum(
            name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            for name in z.namelist()
        )
        == 6
    )
shutil.copyfile(H / "model_comparison.xlsx", "model_comparison.xlsx")
save(Path("model_comparison.txt"), "\n".join(lines) + "\n")
save(
    Path("status.txt"),
    "\n".join(info)
    + "\n\nCompleted after EdNet finished. No original-model runs pending.\nCheckpoints "
    + str(A)
    + "/{best,last}.pt\nGraphs, test metrics, training history, adapter and commit hashes under "
    + str(H)
    + "/\nFull comparison in model_comparison.txt and model_comparison.xlsx.\n\n--- Prior status and EdNet extension ---\n"
    + (A / "after-ednet-status.txt").read_text(),
)
print("Verified workbook and published comparison.")
