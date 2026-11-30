"""Build this publication from a workspace with HiTSKT ablation run artifacts."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


DATASETS = {"assist2012": "ASSIST2012", "junyi": "Junyi", "ednet_kt1": "EdNet-KT1"}
VARIANTS = {
    "no_dropout": "No dropout",
    "no_position_encoding": "No positional encoding",
    "single_head": "Single attention head",
    "no_linear_attention": "Without attention",
    "no_layer_normalization": "No layer normalization",
}
METRICS = ("roc_auc", "accuracy", "precision", "recall", "f1", "mse", "loss", "targets", "threshold")
RUN_FIELDS = (
    "best_validation_auc", "best_epoch", "epochs_completed", "seed", "runtime_seconds",
    "total_parameters", "trainable_parameters", "gpu",
)
RUN_RECORDS = (
    "_SUCCESS", "config.json", "dataset_verification.json", "independent_evaluation.json",
    "final_results.json", "metrics.csv", "training.jsonl",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verified_run(run, dataset, variant, reference, config, result, replay, provenance):
    require(
        (config["dataset"], config["variant"]) == (result["dataset"], result["variant"])
        == (replay["dataset"], replay["variant"]) == (dataset, variant)
        and result["status"] == "complete" and result["best_checkpoint_reloaded"]
        and replay["verified"] and replay["device"] == "cuda"
        and replay["validation_and_test_target_ids_verified"]
        and config["baseline_sha256"] == reference["checkpoint_sha256"]
        and config["seed"] == result["seed"] == replay["seed"] == 42
        and replay["best_epoch"] == result["best_epoch"]
        and replay["test"] == result["test"]
        and replay["validation"]["roc_auc"] == result["best_validation_auc"]
        and provenance["session_store_files_sha256"] == reference["dataset_provenance"]["files_sha256"]
        and {split: item["targets"] for split, item in provenance["splits"].items()}
        == reference["dataset_stats"]["target_counts"],
        f"Inconsistent verification evidence in {run}",
    )

    history = read_csv(run / "metrics.csv")
    for split in ("validation", "test"):
        recorded, = (row for row in history if row["split"] == split
                     and int(row["epoch"]) == result["best_epoch"])
        require(
            {metric: float(recorded[metric]) for metric in METRICS} == replay[split]
            and replay[split]["targets"] == provenance["splits"][split]["targets"],
            f"{split} replay metrics differ in {run}",
        )
    require(sha256(run / "best_model.pt") == replay["checkpoint_sha256"],
            f"Replay checkpoint checksum differs in {run}")


def row(dataset, variant, status, base_auc, result=None, *, checkpoint="", evidence="", detail=""):
    result = result or {}
    test = result.get("test", {})
    return {
        "dataset": dataset,
        "variant": variant,
        "architecture": VARIANTS.get(variant, "Default HiTSKT"),
        "status": status,
        "status_detail": detail,
        "baseline_test_roc_auc": base_auc,
        "test_roc_auc_delta_pp": 100 * (test["roc_auc"] - base_auc) if test else None,
        **{f"test_{key}": test.get(key) for key in METRICS},
        **{key: result.get(key) for key in RUN_FIELDS},
        "checkpoint_sha256": checkpoint,
        "evidence_directory": evidence,
    }


def copy_records(source, destination, files):
    destination.mkdir(parents=True, exist_ok=True)
    for name in files:
        copyfile(source / name, destination / name)


def collect(source, output, require_complete):
    runs = source / "experiments/ablation/hitskt"
    manifest = read_json(source / "report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json")
    benchmark = read_csv(source / "reports/final_results.csv")
    preflight = read_json(runs / "preflight.json")
    require(preflight["status"] == "verified", "The CUDA preflight has not been verified")

    count = sum((runs / dataset / variant / "_SUCCESS").is_file()
                for dataset in DATASETS for variant in VARIANTS)
    require(not require_complete or count == len(DATASETS) * len(VARIANTS),
            "One or more ablations are still pending")

    evidence = output / "evidence"
    copy_records(runs, evidence, ("preflight.json",))
    rows = {}
    for dataset in DATASETS:
        references = source / "experiments/hitskt" / dataset / "full"
        historical = manifest["datasets"][dataset]
        baseline = read_json(references / "final_results.json")
        original, = (item for item in benchmark if (item["dataset"], item["model"]) == (dataset, "HiTSKT"))
        base_auc = baseline["test"]["roc_auc"]
        preflight_baseline = preflight["datasets"][dataset]
        require(
            base_auc == historical["test_roc_auc"] == float(original["test_auc"])
            == preflight_baseline["baseline_test_auc"]
            and baseline["best_epoch"] == historical["checkpoint_epoch"]
            == preflight_baseline["baseline_epoch"]
            and historical["checkpoint_sha256"] == preflight_baseline["baseline_checkpoint_sha256"]
            and preflight_baseline["default_training_and_eval_logits_bitwise_equal"]
            and sha256(references / "best_model.pt") == historical["checkpoint_sha256"],
            f"Benchmark baseline records disagree for {dataset}",
        )
        path = evidence / dataset / "default"
        copy_records(references, path, ("config.json", "final_results.json"))
        rows[dataset, "default"] = row(
            dataset, "default", "historical_baseline", base_auc, baseline,
            checkpoint=historical["checkpoint_sha256"], evidence=path.relative_to(output).as_posix(),
            detail="Retained benchmark result with baseline parity verified by the CUDA preflight.",
        )
        for variant in VARIANTS:
            run = runs / dataset / variant
            if not (run / "_SUCCESS").is_file():
                detail = "No local run artifacts recorded."
                if (run / "_TEST_EVALUATED").is_file():
                    detail = "Training and test evaluation recorded. Independent replay is pending."
                elif (run / "last_model.pt").is_file():
                    detail = "Training checkpoint saved. Final evaluation and independent replay are pending."
                elif (run / "config.json").is_file():
                    detail = "Run initialized. Final evaluation and independent replay are pending."
                rows[dataset, variant] = row(dataset, variant, "pending", base_auc, detail=detail)
                continue
            config, result, replay, provenance = (read_json(run / name) for name in (
                "config.json", "final_results.json", "independent_evaluation.json", "dataset_verification.json"))
            verified_run(run, dataset, variant, historical, config, result, replay, provenance)
            path = evidence / dataset / variant
            copy_records(run, path, RUN_RECORDS)
            rows[dataset, variant] = row(
                dataset, variant, "verified", base_auc, result, checkpoint=replay["checkpoint_sha256"],
                evidence=path.relative_to(output).as_posix(), detail="Independent CUDA replay matched validation and test metrics.",
            )
    return rows


def report(rows):
    verified = sum(item["status"] == "verified" for item in rows.values())
    total = len(DATASETS) * len(VARIANTS)
    lines = [
        "# HiTSKT architectural ablation study", "",
        f"**{verified} of {total} ablations independently verified.** "
        "The three historical default HiTSKT runs provide the comparison baselines.", "",
        "## Held-out test ROC-AUC", "",
        "| Architecture | ASSIST2012 | Junyi | EdNet-KT1 |",
        "|---|---:|---:|---:|",
    ]
    for variant, name in {"default": "Default HiTSKT", **VARIANTS}.items():
        cells = []
        for dataset in DATASETS:
            item = rows[dataset, variant]
            if item["status"] == "pending":
                cells.append("Pending")
            elif variant == "default":
                cells.append(f'{item["test_roc_auc"]:.4f}')
            else:
                cells.append(f'{item["test_roc_auc"]:.4f} ({item["test_roc_auc_delta_pp"]:+.3f} pp)')
        lines.append("| " + " | ".join((name, *cells)) + " |")

    lines.extend(["", "Parentheses show the change from default ROC-AUC in percentage points (pp). "
                  "The [CSV](ablation_results.csv) also includes accuracy, precision, recall, F1, MSE, "
                  "binary cross-entropy loss, target counts, training metadata and evidence paths.", "",
                  "## Findings", ""])
    for dataset, name in DATASETS.items():
        available = [rows[dataset, v] for v in VARIANTS if rows[dataset, v]["status"] == "verified"]
        if not available:
            continue
        lowest = min(available, key=lambda item: item["test_roc_auc_delta_pp"])
        highest = max(available, key=lambda item: item["test_roc_auc_delta_pp"])
        lines.append(
            f'- **{name}.** {lowest["architecture"]} yielded {lowest["test_roc_auc"]:.4f} test ROC-AUC '
            f'({lowest["test_roc_auc_delta_pp"]:+.3f} pp) '
            + ("and is the only verified ablation on this dataset." if len(available) == 1 else
               f'and had the lowest score among the {len(available)} verified variants. '
               f'{highest["architecture"]} had the highest ablation score at {highest["test_roc_auc"]:.4f} '
               f'({highest["test_roc_auc_delta_pp"]:+.3f} pp).')
        )

    if verified < total:
        lines.extend(["", "## Pending experiments", ""])
        for (dataset, variant), item in rows.items():
            if item["status"] == "pending":
                lines.append(f'- **{DATASETS[dataset]} · {VARIANTS[variant]}.** {item["status_detail"]}')

    lines.extend([
        "", "## Experimental design and verification", "",
        "Each ablation was trained from scratch with seed 42. The runs reused the default model’s "
        "dataset-specific splits, ordered supervised targets, session grouping, causal and padding masks, "
        "shifted correctness, Adam optimizer and binary cross-entropy with logits. Strict improvements in "
        "validation ROC-AUC selected the checkpoint. Threshold-based test metrics use 0.5.", "",
        "- **No dropout.** All dropout probabilities were set to zero.",
        "- **No positional encoding.** Sinusoidal position encoding was removed from all four stages.",
        "- **Single attention head.** All attention operations used one head at the original embedding width.",
        "- **Without attention.** The four stages bypassed attention and retained their feed-forward residuals. "
        "Removing decoder cross-attention disabled retrieval of historical context and disconnected the encoder "
        "outputs from the training loss.",
        "- **No layer normalization.** All LayerNorm modules were replaced with identity operations.", "",
        "The [CUDA preflight](evidence/preflight.json) records default-model parity on bounded examples and "
        "variant checks. For each verified ablation, a separate CUDA evaluation reloaded the selected checkpoint "
        "and reproduced the validation and test metrics over the complete target sets. The [evidence directory]"
        "(evidence/) contains each run’s configuration, dataset fingerprints, replay record, epoch metrics and "
        "training log. The baseline entries contain the historical benchmark configurations and results. "
        "Checkpoint SHA-256 values identify the weights used for the comparisons.", "",
        "These are single-seed estimates on fixed splits. Small observed changes have no accompanying estimate "
        "of run-to-run variability. The attention ablation measures the impact of disabling attention and "
        "contextual retrieval together. A comparison with softmax attention would require a separate experiment.", "",
        "## Figures", "",
        "[ASSIST2012](assist2012_ablation.png) · [Junyi](junyi_ablation.png) · "
        "[EdNet-KT1](ednet_kt1_ablation.png) · [Combined](combined_ablation.png)", "",
        "To refresh this publication from a workspace containing the run artifacts, run "
        "`python report_graphs/ablation/generate_ablation.py --source /path/to/workspace`. "
        "Use `--require-complete` for the final 15-run publication.", "",
    ])
    return "\n".join(lines)


def plots(rows, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#192d42",
                         "axes.labelcolor": "#192d42", "xtick.color": "#41556b", "font.size": 10})
    deltas = [item["test_roc_auc_delta_pp"] for item in rows.values() if item["status"] == "verified"]
    lower, upper = min(-1, min(deltas, default=0)), max(0.5, max(deltas, default=0))
    padding = 0.08 * (upper - lower)

    def panel(ax, dataset, show_labels):
        baseline = rows[dataset, "default"]["test_roc_auc"]
        verified = sum(rows[dataset, v]["status"] == "verified" for v in VARIANTS)
        ax.set_title(f"{DATASETS[dataset]}\nDefault {baseline:.4f}  ·  {verified}/{len(VARIANTS)} verified",
                     loc="left", linespacing=1.6, fontweight="bold", pad=13)
        ax.set_xlim(lower - padding, upper + 2.6 * padding)
        ax.set_ylim(len(VARIANTS) - 0.4, -0.6)
        ax.set_yticks(range(len(VARIANTS)), list(VARIANTS.values()) if show_labels else [""] * len(VARIANTS))
        ax.tick_params(axis="both", length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MultipleLocator(2 if lower <= -6 else 1))
        ax.grid(axis="x", color="#dce4ec", linewidth=0.7)
        ax.axvline(0, color="#66788a", linewidth=1)
        for index, variant in enumerate(VARIANTS):
            item = rows[dataset, variant]
            if item["status"] == "pending":
                ax.text(0.03, index, "Pending", transform=ax.get_yaxis_transform(),
                        color="#56687b", va="center", fontstyle="italic")
                continue
            delta = item["test_roc_auc_delta_pp"]
            color = "#a4374c" if delta < 0 else "#116c70"
            ax.barh(index, delta, color=color, height=0.38)
            ax.scatter(delta, index, color=color, s=14, zorder=3)
            ax.annotate(f"{delta:+.3f}", (delta, index), xytext=(5, 0), textcoords="offset points",
                        color=color, va="center", fontsize=9,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6})

    for dataset in DATASETS:
        fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
        panel(ax, dataset, True)
        ax.set_xlabel("Change in test ROC-AUC from default (percentage points)")
        fig.savefig(output / f"{dataset}_ablation.png", dpi=220, facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(13.7, 4.1), layout="constrained")
    for index, (dataset, ax) in enumerate(zip(DATASETS, axes)):
        panel(ax, dataset, index == 0)
    fig.suptitle("HiTSKT ablations across three benchmarks", fontweight="bold", fontsize=15)
    fig.supxlabel("Change in test ROC-AUC from default (percentage points)", fontsize=10)
    fig.savefig(output / "combined_ablation.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    rows = collect(args.source.resolve(), output, args.require_complete)
    with (output / "ablation_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(rows.values())).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    (output / "ablation_report.md").write_text(report(rows), encoding="utf-8")
    plots(rows, output)


if __name__ == "__main__":
    main()
