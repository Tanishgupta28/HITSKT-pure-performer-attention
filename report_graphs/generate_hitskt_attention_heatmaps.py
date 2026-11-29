#!/usr/bin/env python3
"""Inspect verified benchmark HiTSKT checkpoints; never train or replace attention.

Run from a checkout: python report_graphs/generate_hitskt_attention_heatmaps.py --dataset all
Missing dependencies produce an explicit report and exit status 2. Available datasets
are still processed. No placeholder images or substituted checkpoints are produced.
"""
from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import traceback
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

NAMES = {"assist2012": "ASSIST2012", "junyi": "Junyi", "ednet_kt1": "EdNet-KT1"}
HASHES = {
    "assist2012": "7b400654fe6b6d704b9892ed12dc7d8c39ec96d15a37c9fbe7f195cac691023e",
    "junyi": "2308c5bf0c850da1e55daf802a0853a30fac45eeed071c7162c68fc17bfa3bdd",
    "ednet_kt1": "58d4b1f393d0fa8ec372ba8bcc00cc8b7168d37817d4badfd26ee42abffd03c8",
}
EPOCHS = {"assist2012": 23, "junyi": 32, "ednet_kt1": 30}
ATOL, RTOL = 2e-5, 2e-5
SEED = 42
COMPONENTS = {"action_encoder": "Action Encoder", "session_encoder": "Session Encoder",
              "correct_padding_encoder": "Correct/Padding Encoder", "decoder": "Decoder cross-attention"}
SELECTION = (
    "Rank test-cohort learners by SHA-256('42:<processed learner ID>'), digest-byte order. "
    "For each learner choose the earliest test session with >=16 available response-group boundaries and at least one "
    "historical session of >=15 actions, retaining the original last <=15 completed sessions. "
    "Merge equal target timestamps (and adjacent same-bundle EdNet rows) into response groups. "
    "Require all retained historical outcomes to be available before the target begins. "
    "Only group-start queries with all previous outcomes available are display-eligible. "
    "EdNet availability uses prefix-max delivery-plus-elapsed closure; exclude recurring noncontiguous bundles. "
    "Select the latest retained historical session of >=15 actions for the Action plot. "
    "Use its first 15 actions, all real historical sessions for the Session plot, shifted "
    "the second through sixteenth eligible group-start positions for Correct/Padding, "
    "and the first fifteen for Decoder. These target-level positions may be nonconsecutive; "
    "the complete original target session is preserved and crops are not renormalized. "
    "Take the first five eligible distinct learners; student_01 is representative. "
    "Selection never consults model outputs or attention values."
)


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def source_digest(path):
    """Compare executable source across Git's Windows/Unix newline conversion."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def inference_code_digest(path):
    """Fingerprint inference, export and individual-figure code independently
    of comparison layout, report prose and CLI orchestration.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    excluded = {"main", "combined_figure", "write_reports", "inference_code_digest"}
    nodes = [node for node in tree.body
             if not (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in excluded)
             and not (isinstance(node, ast.Import) and any(alias.name == "ast" for alias in node.names))]
    normalized = ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)
    return hashlib.sha256(normalized.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


def close(actual, expected, name, atol=ATOL, rtol=RTOL):
    error = float((actual - expected).abs().max().item()) if actual.numel() else 0.0
    require(torch.allclose(actual, expected, atol=atol, rtol=rtol),
            f"{name}: maximum absolute error {error:.9g}, atol={atol}, rtol={rtol}")
    return error


def checkpoint_info(root, dataset, path):
    """Verify the actual files, completed experiment, and validation selection."""
    with (root / "reports/final_results.csv").open(newline="") as stream:
        row, = [r for r in csv.DictReader(stream) if (r["dataset"], r["model"]) == (dataset, "HiTSKT")]
    exp = root / row["experiment_directory"]
    require(exp == root / "experiments/hitskt" / dataset / "full", "Unexpected experiment directory")
    config, result, stats = [read_json(exp / n) for n in ("config.json", "final_results.json", "dataset_stats.json")]
    require((exp / "_SUCCESS").is_file() and result["status"] == "complete"
            and result["best_checkpoint_reloaded"], "Incomplete validation-selected experiment")
    for field in ("dataset", "model", "best_epoch", "epochs_completed", "best_validation_auc", "seed", "total_parameters"):
        require(str(result[field]) == row[field] and result[field] == config[field], f"Experiment mismatch: {field}")
    require(float(row["test_auc"]) == result["test"]["roc_auc"], "Historical test AUC mismatch")
    require(result["best_epoch"] == EPOCHS[dataset], "Unexpected historical epoch")
    require(int(row["test_examples"]) == result["test"]["targets"] == stats["target_counts"]["test"], "Test count mismatch")
    with (exp / "metrics.csv").open(newline="") as stream:
        metrics = list(csv.DictReader(stream))
    val = [r for r in metrics if r["split"] == "validation"]
    require([int(r["epoch"]) for r in val] == list(range(1, result["epochs_completed"] + 1)), "Epoch log mismatch")
    best = max(val, key=lambda r: float(r["roc_auc"]))
    require(int(best["epoch"]) == result["best_epoch"] and float(best["roc_auc"]) == result["best_validation_auc"],
            "Validation argmax differs from checkpoint selection")
    evidence = root / "report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json"
    historical_manifest = read_json(evidence)
    historic = historical_manifest["datasets"][dataset]
    for source in ("ktbench/models/hitskt.py", "ktbench/models/performer.py", "ktbench/batching.py", "ktbench/data/session_store.py"):
        require(source_digest(root / source) == historical_manifest["source_sha256"][source],
                f"Model/data implementation differs from historical verification: {source}")
    require(historic["checkpoint_sha256"] == HASHES[dataset], "Historical checkpoint reference mismatch")
    info = {"checkpoint": f"experiments/hitskt/{dataset}/full/best_model.pt", "expected_sha256": HASHES[dataset],
            "best_epoch": result["best_epoch"], "recorded_test_auc": result["test"]["roc_auc"],
            "experiment_config": config, "dataset_stats": stats, "benchmark_records_verified": True,
            "implementation_source_matches_historical": True, "source_comparison": "SHA-256 after CRLF-to-LF conversion only"}
    if not path.is_file():
        return None, {**info, "checkpoint_missing": True}
    sha = digest(path)
    require(sha == HASHES[dataset], f"Checkpoint SHA-256 mismatch: {dataset}")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(payload["format_version"] == 1 and payload["epoch"] == result["best_epoch"]
            and payload["validation_roc_auc"] == result["best_validation_auc"] and payload["seed"] == SEED,
            "Checkpoint payload metadata mismatch")
    for key, value in payload["config"].items():
        expected = stats[{"num_questions": "questions", "num_skills": "skills"}[key]] if key in ("num_questions", "num_skills") else config[key]
        require(value == expected, f"Checkpoint configuration mismatch: {key}")
    model = HiTSKT.from_checkpoint(path, map_location="cpu").eval()
    require(sum(p.numel() for p in model.parameters()) == int(row["total_parameters"]), "Parameter count mismatch")
    require(all(not m.training for m in model.modules()), "Dropout or another module is in training mode")
    require(config["history_sessions"] == 15 and not config["action_truncation"] and not config["action_chunking"], "History protocol mismatch")
    return model, {**info, "checkpoint_sha256": sha, "checkpoint_config": payload["config"],
                   "parameters": sum(p.numel() for p in model.parameters()), "eval_dropout_disabled": True}


def open_store(root, dataset, path, info):
    historical = read_json(root / "report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json")["datasets"][dataset]
    expected = historical["dataset_provenance"]["files_sha256"]
    missing = [name for name in expected if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"data/processed/{dataset}/full/session_store/: missing " + ", ".join(missing))
    hashes = {name: digest(path / name) for name in expected}
    require(hashes == expected, f"{dataset}: session store differs from historical fingerprints")
    store = SessionStore(path)
    for stat, key in (("interactions", "interactions"), ("students", "students"), ("questions", "num_questions"), ("skills", "num_skills")):
        require(info["dataset_stats"][stat] == store.metadata[key], f"Dataset count mismatch: {stat}")
    if dataset == "assist2012":
        require(store.strict_timestamp_history, "ASSIST2012 requires strict timestamp history")
        event = path.parent / "events/part-00000.parquet"
        require(event.is_file() and digest(event) == store.metadata["events_sha256"], "ASSIST2012 original event fingerprint mismatch")
    provenance = {"files_sha256": hashes, "all_historical_fingerprints_match": True, "metadata": store.metadata}
    if dataset == "ednet_kt1" and (path / "timing_provenance.json").is_file():
        auxiliary = read_json(path / "timing_provenance.json")
        require(auxiliary["source_kt1_sha256"] == "0d13933f90201c5101c7fe8659e44474fa049e3fb93181a8ba6fb3e63267b535"
                and auxiliary["source_contents_sha256"] == "aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7"
                and auxiliary["all_eleven_historical_store_files_exact"], "Auxiliary source provenance mismatch")
        require(all(digest(path / name) == sha for name, sha in auxiliary["files_sha256"].items()), "Auxiliary timing hash mismatch")
        provenance["timing_reconstruction"] = auxiliary
    targets = RollingSessionDataset(store, "test", history_sessions=15)
    return store, targets, provenance


def choose_students(store, targets, dataset, timing):
    by_student = {}
    for raw in targets.targets:
        session = int(raw)
        by_student.setdefault(int(store.session_student[session]), []).append(session)
    ranked = sorted(by_student, key=lambda learner: hashlib.sha256(f"{SEED}:{learner}".encode()).digest())
    chosen = []
    for learner in ranked:
        for session in by_student[learner]:
            start, stop = map(int, store.session_offsets[session:session + 2])
            if stop - start < 16:
                continue
            lo, hi = targets._history_bounds(session)
            eligible = [h for h in range(lo, hi) if store.session_length(h) >= 15]
            if not eligible:
                continue
            times = store.timestamp_ms[start:stop]
            context_start = int(store.session_offsets[lo])
            if np.any(np.diff(times) < 0) or np.any(store.timestamp_ms[context_start:start] >= times[0]):
                continue
            joined = times[1:] == times[:-1]
            if timing is not None:
                ready, bundles = timing.for_student(store, context_start, stop)
                offset = start - context_start
                bundle_starts = bundles[np.r_[True, bundles[1:] != bundles[:-1]]]
                if len(np.unique(bundle_starts)) != len(bundle_starts):
                    continue
                if np.any(ready[:offset] >= times[0]) or (offset and bundles[offset] == bundles[offset - 1]):
                    continue
                joined |= bundles[offset + 1:] == bundles[offset:-1]
                target_ready = ready[offset:]
            else:
                target_ready = times
            boundaries = np.r_[0, np.flatnonzero(~joined) + 1]
            prior_ready = np.maximum.accumulate(target_ready)
            safe = [int(p) for p in boundaries if p == 0 or prior_ready[p - 1] < times[p]]
            if len(safe) < 16:
                continue
            chosen.append({"target_session": session, "history_start": lo, "history_stop": hi,
                           "action_session": eligible[-1], "correct_positions": safe[1:16],
                           "decoder_positions": safe[:15]})
            break
        if len(chosen) == 5:
            return chosen
    raise ValueError(f"Only {len(chosen)} eligible learners; require five without relaxing causality")


class EdNetTiming:
    """Same aligned original-shard timing read as the knowledge-state generator."""
    def __init__(self, events):
        import pyarrow.parquet as pq
        self.files = []
        self.starts = [0]
        self.cache = {}
        for path in sorted(events.glob("*.parquet")):
            metadata = pq.ParquetFile(path).metadata
            for group in range(metadata.num_row_groups):
                self.files.append((path, group))
                self.starts.append(self.starts[-1] + metadata.row_group(group).num_rows)
        require(bool(self.files), "EdNet timing shards unavailable")

    def for_student(self, store, lo, hi):
        import pyarrow.parquet as pq
        require(self.starts[-1] == len(store.correct), "EdNet timing row count mismatch")
        keys = ("timestamp", "question_id", "skill_id", "correct", "elapsed_time", "solving_id")
        values = {k: [] for k in keys}
        first = int(np.searchsorted(self.starts, lo, side="right") - 1)
        last = int(np.searchsorted(self.starts, hi - 1, side="right"))
        for i in range(first, last):
            if i not in self.cache:
                path, group = self.files[i]
                table = pq.ParquetFile(path).read_row_group(group, columns=list(keys))
                if len(self.cache) >= 4:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[i] = {k: table[k].to_numpy() for k in keys}
            begin, end = self.starts[i:i + 2]
            for k in keys:
                values[k].append(self.cache[i][k][max(lo - begin, 0):min(hi, end) - begin])
        fields = {k: np.concatenate(v) for k, v in values.items()}
        for k, array in (("timestamp", store.timestamp_ms), ("question_id", store.question),
                         ("skill_id", store.skill), ("correct", store.correct)):
            require(np.array_equal(fields[k], array[lo:hi]), f"Misaligned EdNet timing: {k}")
        require((fields["elapsed_time"] >= 0).all(), "Negative elapsed time")
        return fields["timestamp"] + fields["elapsed_time"], fields["solving_id"]


class RebuiltEdNetTiming:
    """Full-length source-aligned auxiliary arrays from the verified rebuilder."""
    def __init__(self, store):
        self.store = store
        self.elapsed = np.load(store.root / "timing_elapsed_time.npy", mmap_mode="r")
        self.solving = np.load(store.root / "timing_solving_id.npy", mmap_mode="r")
        require(self.elapsed.shape == self.solving.shape == store.timestamp_ms.shape, "Timing array shape mismatch")

    def for_student(self, store, lo, hi):
        require((self.elapsed[lo:hi] >= 0).all(), "Negative elapsed time")
        return store.timestamp_ms[lo:hi] + self.elapsed[lo:hi], self.solving[lo:hi]


class AttentionInspector:
    """Read-only hooks capture genuine q/k/v projections from the original forward.

    Reconstruct every row of every batch element, including EOS and padding.
    Quadratic coefficients are materialized in bounded query chunks only here.
    """
    def __init__(self, model, action_row):
        self.model, self.action_row = model, action_row
        self.handles, self.pending, self.matrices, self.checks = [], {}, {}, {}

    def __enter__(self):
        for name, module in self.model.named_modules():
            if not isinstance(module, CausalLinearAttention):
                continue
            state = {}
            self.pending[name] = state
            for key in ("query", "key", "value"):
                def projection_hook(mod, inputs, output, state=state, key=key):
                    state[key] = output.detach()
                self.handles.append(getattr(module, key).register_forward_hook(projection_hook))
            def output_hook(mod, inputs, output, state=state):
                state["pre_output"] = inputs[0].detach()
            self.handles.append(module.output.register_forward_hook(output_hook))
            def attention_hook(mod, args, kwargs, output, name=name, state=state):
                self.inspect(name, mod, state, kwargs, output)
            self.handles.append(module.register_forward_hook(attention_hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.pending.clear()

    def inspect(self, name, module, state, kwargs, output):
        require(kwargs.get("causal", True), "Unexpected non-causal attention")
        require(not module.training and not module.dropout.training, "Attention dropout enabled")
        q = F.elu(module._heads(state["query"])) + 1.0
        k = F.elu(module._heads(state["key"])) + 1.0
        v = module._heads(state["value"])
        qm, km = kwargs["query_mask"], kwargs["key_mask"]
        valid = km[:, None, :, None].to(k.dtype)
        k, v = k * valid, v * valid
        # Exactly the original prefix-sum denominator and clamp, without softmax.
        denominator_raw = torch.einsum("bhld,bhld->bhl", q, k.cumsum(dim=2))
        denominator = denominator_raw.clamp_min(1e-6)
        reconstructed = torch.zeros_like(v)
        record = {"output_max_abs_error": 0.0, "pre_output_max_abs_error": 0.0,
                  "normalization_max_abs_error": 0.0, "future_max_weight": 0.0,
                  "padding_max_weight": 0.0, "all_finite_nonnegative": True,
                  "batch_shape": list(q.shape), "clamped_valid_rows": 0}
        selected = self.action_row if name.startswith("action_encoder.") else 0
        n = int(qm[selected].sum())
        chosen = torch.empty(module.heads, n, n, dtype=q.dtype)
        length = q.shape[2]
        for b in range(len(q)):
            for begin in range(0, length, 64):
                end = min(length, begin + 64)
                similarity = torch.matmul(q[b, :, begin:end], k[b].transpose(-1, -2))
                allowed = torch.arange(length)[None, :] <= torch.arange(begin, end)[:, None]
                similarity = similarity.masked_fill(~allowed[None], 0.0)
                weights = similarity / denominator[b, :, begin:end, None]
                weights = weights * qm[b, None, begin:end, None]
                require(torch.isfinite(weights).all() and (weights >= 0).all(), "Non-finite or negative coefficients")
                require(torch.count_nonzero(weights.masked_select(~allowed[None].expand_as(weights))) == 0, "Future attention nonzero")
                require(torch.count_nonzero(weights[..., ~km[b]]) == 0, "Padded keys receive weight")
                expected = denominator_raw[b, :, begin:end] / denominator[b, :, begin:end] * qm[b, None, begin:end]
                error = close(weights.sum(-1), expected, name + " full-row normalization", atol=2e-6, rtol=2e-6)
                record["normalization_max_abs_error"] = max(record["normalization_max_abs_error"], error)
                reconstructed[b, :, begin:end] = weights @ v[b]
                if b == selected and begin < n:
                    chosen[:, begin:min(end, n)] = weights[:, :min(end, n) - begin, :n]
        record["clamped_valid_rows"] = int(((denominator_raw < 1e-6) & qm[:, None]).sum())
        merged = reconstructed.transpose(1, 2).contiguous().view(output.shape)
        masked_original = state["pre_output"] * qm[..., None]
        record["pre_output_max_abs_error"] = close(merged, masked_original, name + " coefficient-times-V")
        projected = module.output(merged) * qm[..., None]
        record["output_max_abs_error"] = close(projected, output, name + " output projection")
        self.matrices[name] = chosen.numpy().copy()
        self.checks[name] = record
        state.clear()


def verify_causality(model, example, batch, baseline, collate, positions):
    errors = []
    require(batch.target_correct_input[0, :len(example.target)].tolist() == [4, *list(example.target.correct[:-1])],
            "BOS/shift mismatch")
    # Flipping the true answer at position p and every later response must leave
    # all predictions through p unchanged. Re-collate to test the original shift.
    tested = [positions[0], positions[len(positions) // 2], positions[-1]]
    for p in tested:
        labels = list(example.target.correct)
        labels[p:] = [1 - y for y in labels[p:]]
        changed = replace(example, target=Session(example.target.question_ids, example.target.skill_ids, labels))
        errors.append(close(model(collate([changed]))[0, :p + 1], baseline[0, :p + 1],
                            "Target/future answer isolation", atol=1e-6, rtol=1e-6))
    # Stored target labels are metric-only and are never model inputs.
    altered_labels = replace(batch, target_labels=torch.zeros_like(batch.target_labels))
    errors.append(close(model(altered_labels), baseline, "Metric-label isolation", atol=0, rtol=0))
    return {"positions_0_based": tested, "max_logit_difference": max(errors),
            "shift_and_bos_verified": True, "metric_labels_unused": True}


def figure(path, values, title, component, labels, dpi):
    """Render unmodified saved values and verify every cell's raster color."""
    fig = plt.figure(figsize=(5.8, 5.35), dpi=dpi)
    ax = fig.add_axes([.16, .19, .65, .64])
    image = ax.imshow(values, cmap="Reds", norm=Normalize(0, 1), interpolation="nearest", aspect="equal")
    if component == "action_encoder":
        xlabel, ylabel = "Past Exercises", "Query Exercises"
    elif component == "session_encoder":
        xlabel, ylabel = "Historical Sessions (Keys)", "Historical Sessions (Queries)"
    elif component == "correct_padding_encoder":
        xlabel, ylabel = "Previous Outcomes (Keys)", "Shifted Correctness Queries"
    else:
        xlabel, ylabel = "Correctness Memory (Keys)", "Target Question Queries"
    xlabels, ylabels = labels
    ax.set(xticks=range(len(xlabels)), yticks=range(len(ylabels)), xticklabels=xlabels, yticklabels=ylabels,
           xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(labelsize=8, length=2.5)
    if component in ("correct_padding_encoder", "decoder"):
        plt.setp(ax.get_xticklabels(), rotation=50, ha="right", rotation_mode="anchor")
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    fig.suptitle(title, x=.49, y=.955, fontsize=11, linespacing=1.5)
    cb = fig.colorbar(image, cax=fig.add_axes([.855, .22, .026, .58]))
    cb.set_label("Attention Weight", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    require(np.array_equal(np.asarray(image.get_array()), values), "Plot array differs from saved matrix")
    fig.canvas.draw()
    bounds = list(ax.get_window_extent().bounds)
    fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Description": "Verified causal ELU+1 HiTSKT attention; scale 0..1"})
    plt.close(fig)
    with Image.open(path) as png:
        png.load()
        require(png.format == "PNG" and min(png.info["dpi"]) >= 299, "PNG format or DPI check failed")
        pixels = np.asarray(png.convert("RGB"))
        left, bottom, width, height = bounds
        color = matplotlib.colormaps["Reds"](Normalize(0, 1)(values), bytes=True)[..., :3].astype(int)
        largest = 0
        for i in range(len(ylabels)):
            y = pixels.shape[0] - 1 - int(bottom + (1 - (i + .5) / len(ylabels)) * height)
            for j in range(len(xlabels)):
                x = int(left + (j + .5) / len(xlabels) * width)
                largest = max(largest, int(np.max(np.abs(pixels[y, x].astype(int) - color[i, j]))))
        require(largest <= 1, f"PNG cell color differs from numerical matrix: {largest}")
        return {"pixels": [png.width, png.height], "dpi": list(png.info["dpi"]),
                "cell_color_max_uint8_difference": largest, "matrix_exactly_plotted": True}


def export_component(folder, name, full, dataset, student, dpi, choice):
    component = name.split(".")[0]
    layer = name.split(".")[2]
    base = f"{component}_layer{int(layer) + 1}"
    full_path = folder / (base + "_full_heads.npy")
    np.save(full_path, full, allow_pickle=False)
    require(np.array_equal(np.load(full_path, allow_pickle=False), full), "Full matrix readback failed")
    if component == "session_encoder":
        positions = np.arange(full.shape[1] - 1)
    elif component == "correct_padding_encoder":
        positions = np.asarray(choice["correct_positions"])  # Keep omitted BOS/context mass in normalization.
    elif component == "decoder":
        positions = np.asarray(choice["decoder_positions"])
    else:
        positions = np.arange(15)
    crop = full[:, positions[:, None], positions]
    np.save(folder / (base + "_crop_heads.npy"), crop, allow_pickle=False)
    xlabels = [str(i + 1) for i in positions]
    ylabels = xlabels
    if component == "correct_padding_encoder":
        xlabels = ylabels = [f"r{i}" for i in positions]
    elif component == "decoder":
        xlabels = ["BOS" if i == 0 else f"r{i}" for i in positions]
        ylabels = [f"q{i + 1}" for i in positions]
    records = []
    for h in [None, *range(len(crop))]:
        label = "mean" if h is None else f"head{h + 1:02d}"
        matrix = crop.mean(0) if h is None else crop[h]
        csv_path = folder / f"{base}_{label}.csv"
        np.savetxt(csv_path, matrix, delimiter=",", fmt="%.17g")
        restored = np.loadtxt(csv_path, delimiter=",", ndmin=2)
        require(np.array_equal(restored.astype(matrix.dtype), matrix), "CSV numerical readback failed")
        png_path = folder / f"{base}_{label}.png"
        title = f"{NAMES[dataset]} · {student}\n{COMPONENTS[component]} · " + ("Mean across heads" if h is None else f"Head {h + 1}")
        rendered = figure(png_path, matrix, title, component, (xlabels, ylabels), dpi)
        records.append({"png": png_path.name, "csv": csv_path.name, "head": label,
                        "dimensions": list(matrix.shape), "render_verification": rendered})
    mean = crop.mean(0)
    return {"component": component, "layer": int(layer) + 1, "full_shape_heads_queries_keys": list(full.shape),
            "full_matrix": full_path.name, "displayed_positions_0_based": positions.tolist(),
            "omitted_positions_0_based": sorted(set(range(full.shape[1])) - set(positions.tolist())),
            "crop_renormalized": False, "color_scale": [0, 1], "colormap": "Reds", "figures": records,
            "mean_crop_row_sum_range": [float(mean.sum(1).min()), float(mean.sum(1).max())],
            "mean_crop_diagonal_range": [float(mean.diagonal().min()), float(mean.diagonal().max())],
            "last_displayed_row_peak_key_position_0_based": int(positions[np.argmax(mean[-1])]),
            "last_displayed_row_recent_five_displayed_key_mass": float(mean[-1, -5:].sum()),
            "last_displayed_row_mean_weights": mean[-1].tolist()}


@torch.inference_mode()
def generate_dataset(root, dataset, store_path, checkpoint, output, dpi, entry):
    model, verified = checkpoint_info(root, dataset, checkpoint)
    entry.update(verified)
    dependencies = []
    if model is None:
        dependencies.append(f"experiments/hitskt/{dataset}/full/best_model.pt (SHA-256 {HASHES[dataset]})")
    if not (store_path / "_SUCCESS").is_file():
        dependencies.append(f"data/processed/{dataset}/full/session_store/ (complete historically fingerprinted store)")
    if dataset == "ednet_kt1" and not list((store_path.parent / "events").glob("*.parquet")) and not (store_path / "timing_provenance.json").is_file():
        dependencies.append("data/processed/ednet_kt1/full/events/*.parquet or verified rebuilt timing arrays (elapsed_time and solving_id)")
    if dependencies:
        entry.update(status="unavailable", missing_dependencies=dependencies)
        return
    store, targets, provenance = open_store(root, dataset, store_path, entry)
    entry["dataset_provenance"] = provenance
    timing = None
    if dataset == "ednet_kt1":
        # Original, read-only shard loader aligns delivery/bundle timing with the store.
        timing = RebuiltEdNetTiming(store) if "timing_reconstruction" in provenance else EdNetTiming(store_path.parent / "events")
    choices = choose_students(store, targets, dataset, timing)
    require(choices == choose_students(store, targets, dataset, timing), "Selection repeat mismatch")
    entry.update(selection_repeated_identically=True, students=[])
    collate = lambda examples: collate_hitskt(examples, num_questions=model.config.num_questions, num_skills=model.config.num_skills)
    for ordinal, choice in enumerate(choices, 1):
        student = f"student_{ordinal:02d}"
        print(f"{dataset}: extracting {student}", flush=True)
        session = choice["target_session"]
        history = [store.session(i) for i in range(choice["history_start"], choice["history_stop"])]
        example = SessionExample(history, store.session(session), 2)
        batch = collate([example])
        baseline = model(batch)
        with AttentionInspector(model, choice["action_session"] - choice["history_start"]) as inspector:
            inspected = model(batch)
        parity = close(inspected, baseline, "Hook prediction parity", atol=0, rtol=0)
        causality = verify_causality(model, example, batch, baseline, collate, choice["decoder_positions"])
        folder = output / "attention_heatmaps" / dataset / student
        folder.mkdir(parents=True, exist_ok=True)
        components = [export_component(folder, name, matrix, dataset, student, dpi, choice) for name, matrix in inspector.matrices.items()]
        record = {"student": student, "historical_sessions": len(history),
                  "historical_session_lengths": [len(h) for h in history], "target_session_length": len(example.target),
                  "selected_action_history_ordinal_1_based": choice["action_session"] - choice["history_start"] + 1,
                  "target_session_ordinal_1_based": int(store.session_number[session]),
                  "target_split": "test", "displayed_group_boundaries_availability_verified": True,
                  "hook_prediction_max_logit_difference": parity, "causality": causality,
                  "attention_checks": inspector.checks, "components": components}
        write_json(folder / "verification.json", record)
        entry["students"].append(record)
        if ordinal == 1:
            shutil.copyfile(folder / "action_encoder_layer1_mean.png", output / f"{dataset}_hitskt_attention_heatmap.png")
            shutil.copyfile(folder / "action_encoder_layer1_mean.csv", output / f"{dataset}_hitskt_attention_heatmap.csv")
    entry["status"] = "verified"
    require(digest(checkpoint) == HASHES[dataset], "Checkpoint changed during inspection")
    entry["checkpoint_unchanged_after_run"] = True


def combined_figure(output, dpi, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.4 * len(datasets) + .2, 4.4), dpi=dpi)
    plotted = []
    for ax, dataset in zip(axes, datasets):
        label = NAMES[dataset]
        matrix = np.loadtxt(output / f"{dataset}_hitskt_attention_heatmap.csv", delimiter=",")
        artist = ax.imshow(matrix, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        require(np.array_equal(artist.get_array(), matrix), "Combined plot differs from CSV")
        plotted.append((ax, matrix))
        ax.set(title=label, xlabel="Past Exercises", ylabel="Query Exercises",
               xticks=range(15), yticks=range(15), xticklabels=range(1, 16), yticklabels=range(1, 16))
        ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.055, right=.86, bottom=.17, top=.87, wspace=.30)
    fig.colorbar(axes[0].images[0], cax=fig.add_axes([.90, .20, .015, .61]), label="Attention Weight")
    filename = "hitskt_attention_heatmaps_all_datasets.png" if len(datasets) == 3 else "hitskt_attention_heatmaps_available_datasets.png"
    fig.canvas.draw()
    bounds = [list(ax.get_window_extent().bounds) for ax, _ in plotted]
    fig.savefig(output / filename, dpi=dpi, facecolor="white")
    plt.close(fig)
    with Image.open(output / filename) as png:
        pixels = np.asarray(png.convert("RGB"))
        error = 0
        for (_, values), (left, bottom, width, height) in zip(plotted, bounds):
            color = matplotlib.colormaps["Reds"](Normalize(0, 1)(values), bytes=True)[..., :3].astype(int)
            for i in range(15):
                y = pixels.shape[0] - 1 - int(bottom + (1 - (i + .5) / 15) * height)
                for j in range(15):
                    x = int(left + (j + .5) / 15 * width)
                    error = max(error, int(np.max(np.abs(pixels[y, x].astype(int) - color[i, j]))))
        require(error <= 1 and min(png.info["dpi"]) >= 299, "Combined PNG readback failed")
    return {"file": filename, "datasets": datasets, "cell_color_max_uint8_difference": error}


def write_reports(output, manifest):
    folder = output / "attention_heatmaps"
    status = "\n".join(f"| {NAMES[k]} | {v['status']} | {v.get('best_epoch', '—')} | {v.get('recorded_test_auc', '—')} |"
                       for k, v in manifest["datasets"].items())
    missing = "\n".join(f"- **{NAMES[k]}**: {d}" for k, v in manifest["datasets"].items() for d in v.get("missing_dependencies", []))
    errors = [check["output_max_abs_error"] for v in manifest["datasets"].values()
              for s in v.get("students", []) for check in s["attention_checks"].values()]
    maxerror = max(errors) if errors else None
    numerical_rows = []
    for dataset, entry in manifest["datasets"].items():
        for component in COMPONENTS:
            checks = [c for s in entry.get("students", []) for name, c in s["attention_checks"].items()
                      if name.startswith(component + ".")]
            if checks:
                numerical_rows.append(f"| {NAMES[dataset]} | {COMPONENTS[component]} | "
                    f"{max(c['pre_output_max_abs_error'] for c in checks):.9g} | "
                    f"{max(c['output_max_abs_error'] for c in checks):.9g} | "
                    f"{max(c['normalization_max_abs_error'] for c in checks):.9g} |")
        dataset_folder = folder / dataset
        dataset_folder.mkdir(exist_ok=True)
        (dataset_folder / "STATUS.md").write_text(f"# {NAMES[dataset]}\n\nStatus: **{entry['status']}**.\n\n" +
            "\n".join("- Missing: " + item for item in entry.get("missing_dependencies", [])) + "\n", encoding="utf-8", newline="\n")
    readme = f"""# Verified HiTSKT attention heatmaps

CPU inference from the original validation-selected benchmark checkpoints. This run's status is **{manifest['status']}**.

| Dataset | Status | Best epoch | Recorded test ROC-AUC |
|---|---|---:|---:|
{status}

{missing}

Only verified datasets have figures. The three-dataset comparison is written only when all three datasets verify; missing datasets never receive placeholder panels. Test AUCs above are existing benchmark records, not a new full-cohort evaluation.

When two datasets verify, `hitskt_attention_heatmaps_available_datasets.png` provides an explicitly two-dataset comparison. ASSIST2017 is excluded even though an additional HiTSKT row exists in the benchmark CSV.

Each dataset has five anonymous students under `<dataset>/student_01/` through `student_05/`. The first is the representative primary figure; the other four are supplementary. Each component and trained layer has one mean and one figure per head, exact crop CSVs, a full `[head, query, key]` NPY including EOS/BOS where present, a cropped head NPY, and a verification JSON. Primary images and CSVs are one directory above this README. See [METHODOLOGY.md](METHODOLOGY.md), [VERIFICATION.md](VERIFICATION.md), [CAPTIONS.md](CAPTIONS.md), and [PAPER_SUBSECTION.md](PAPER_SUBSECTION.md).

## Reproduce

```bash
python report_graphs/generate_hitskt_attention_heatmaps.py --dataset all --threads 2
python report_graphs/generate_hitskt_attention_heatmaps.py --dataset junyi --threads 2
```

Options `--repo-root`, `--processed-root`, `--checkpoint-root`, `--store DATASET=PATH`, and `--output` support external source/data locations without modifying originals. Default output is `report_graphs/`. Exit status 2 means at least one requested dataset is unavailable or failed verification. The script never trains, uses CUDA, changes model code, or rewrites experiment files. No raw learner identifiers, absolute machine paths, or observed answer sequences are exported.

`--reuse-verified` rechecks every relevant output, checkpoint and store hash and requires identical benchmark source, software, thread count, DPI and inference/individual-figure code. It can regenerate comparison layout and prose without repeating unchanged inference. Each dataset retains the SHA-256 of its actual extraction generator. When present, `provenance/extraction_generator.py` is the exact archived extraction source.
"""
    methodology = r"""# Methodology

For each head, actual linear projections from the unmodified trained forward pass give
\(q_i=\phi(W_Qx_i), k_j=\phi(W_Kz_j), v_j=W_Vz_j\), where \(\phi(x)=\mathrm{ELU}(x)+1\).
The equivalent coefficient is

\[
A_{ij}=m_i^Q\,\mathbf1[j\leq i]\,m_j^K\,
\frac{q_i^\top k_j}{\max(q_i^\top\sum_{t\leq i}m_t^K k_t,10^{-6})}.
\]

This uses the original prefix-sum denominator, causal mask, key mask and query mask. There is no softmax, random feature map, FAVOR+ projection or square-root scaling. The exact head output is \(\sum_j A_{ij}m_j^Kv_j\); concatenate heads, apply the original output projection and query mask. Hooks observe real q/k/v projections and output-projection inputs during inference; all model modules run in evaluation mode. Coefficients are reconstructed in query chunks while every original input, special token and permitted historical session remains in the original model computation.

## Architectural interpretation

- **Action:** exercise interaction embeddings (question + skill + observed response), within a completed historical session. Display its first 15 actions. Action diagonal weights legitimately include that historical exercise's response; these are completed history, not target answer inputs.
- **Session:** completed session EOS representations. Display every retained real historical session, up to 15; hide the terminal session EOS in the figure but retain it in the full matrix and computation.
- **Correct/Padding:** the completed-history state plus shifted correctness embeddings. Display the second through sixteenth eligible response-group starts; a tick rN identifies the previous outcome at shifted position N. BOS at position 0 and intervening positions are omitted from the crop. Rows generally sum below one because all omitted valid keys remain in the original denominator. These are already available outcomes, rather than answers to the corresponding target prediction.
- **Decoder:** target question + skill + position queries attend to encoded shifted-correctness memory. Display the first fifteen eligible response-group starts. Query tick qN is target-session exercise N; key tick rN is the memory at shifted position N, and BOS labels position 0. This is cross-attention, not direct exercise self-attention. The inclusive causal diagonal is safe because correctness has been shifted.

Every full NPY contains all valid positions, including special tokens, for the selected batch element and attention layer. All other historical batch elements and all padding are numerically verified too. Full valid rows sum to their unclamped denominator divided by the clamped denominator; padded-query rows are zero. Crops are never renormalized. EOS is after all displayed queries and cannot influence them through causal attention. Correct/Padding's omitted BOS contribution is explicitly retained in normalization. The mean uses an unweighted arithmetic mean across trained heads within one layer, never across students or datasets.

## Deterministic selection and availability

""" + SELECTION + "\n\nThe benchmark holds out later sessions within learners; these are held-out test interactions, not necessarily unseen student identities. Displayed target queries start response groups, so tied current-group outcomes are excluded by the original positional causal mask. EdNet timing comes from the original processed shards or the full-length source-aligned auxiliary arrays created by the verified rebuilder. Its bundle completion is estimated by delivery plus elapsed time, not an exact feedback timestamp. No causal claim about unobserved feedback timing is made. All target-session actions remain in inference, with causal masks ensuring later actions cannot affect earlier displayed queries.\n\nOn Windows the script imports the exact original HiTSKT/Performer source modules through a package namespace, bypassing only the unrelated RKT imports in the package initializer that require Unix resource. No HiTSKT class, trained parameter or forward implementation is replaced.\n\nAll PNGs use Reds, fixed linear limits [0,1], nearest-neighbor rendering, and 600 DPI by default. The exact plot arrays are read back from lossless numerical exports and checked; each cell center in each individual PNG is compared to the expected colormap byte value. Source, checkpoint, store and output hashes are recorded. No visual reference image was present among this chat's supplied files; styling follows the written figure specification.\n"
    verification = f"""# Verification

Run status: **{manifest['status']}**. Largest absolute attention-output reconstruction error including the original output projection: **{maxerror}**.

Float32 output comparison tolerance: `atol={ATOL}`, `rtol={RTOL}` per element. Full-row coefficient normalization tolerance: `atol=2e-6`, `rtol=2e-6`. Hook prediction parity is required to be exactly zero. Target/future response intervention comparisons use `atol=1e-6`, `rtol=1e-6` on logits.

Every processed attention call verifies finite nonnegative coefficients, exactly zero future and padded-key weights, complete valid-row normalization with the original `1e-6` clamp, coefficient-times-value reconstruction before projection, and reconstruction after the original projection and final query mask. The check covers all historical session batch elements, all heads, all valid positions, EOS/BOS, and padded positions. Figures are exported only after model prediction parity and response-causality checks pass. Model parameters and architecture are unmodified. Each PNG is decoded and its resolution and every matrix-cell color checked. Each CSV/NPY is read back and compared to the actual plot array.

{missing}

The [manifest](reproducibility_manifest.json) and each student's `verification.json` contain the actual per-call maximum errors, complete dimensions, omitted positions, row-sum ranges, color scales and fingerprints. Unavailable datasets have no numerical reconstruction result. Research observations must be limited to verified datasets.

| Dataset | Component | Maximum error before output projection | Maximum error after output projection | Maximum full-row normalization error |
|---|---|---:|---:|---:|
{chr(10).join(numerical_rows)}
"""
    captions = "# Figure captions\n\n"
    for dataset, entry in manifest["datasets"].items():
        if entry["status"] != "verified":
            continue
        captions += (f"**{NAMES[dataset]} primary.** Mean across {entry['checkpoint_config']['heads']} trained Action Encoder heads "
            "for the first 15 chronological interactions in a completed historical session of deterministic test-cohort student_01. "
            "Rows are query exercises; columns are historical exercise keys. ELU+1 coefficients use the original causal masks and denominator, "
            "with the complete original history retained during inference. The upper triangle is exactly zero. Colors use a common linear [0,1] Reds scale.\n\n")
    captions += "**Component/head supplements.** Attention in the Action and Session self-attention stages, shifted Correct/Padding self-attention, and Decoder cross-attention. Correct/Padding crops omit BOS without renormalizing; Decoder keys explicitly include BOS. Full matrices retain the special tokens. Students 02–05 use the same deterministic rule and color scale.\n"
    if "combined_figure" in manifest:
        labels = ", ".join(NAMES[d] for d in manifest["combined_figure"]["datasets"])
        captions += (f"\n**Combined available-dataset comparison ({labels}).** Representative Action Encoder means for the verified datasets, "
                     "using the same 15-exercise crop and fixed [0,1] Reds scale. Each panel is an individual selected student's case; "
                     "differences do not estimate population-level dataset effects. ASSIST2012 is omitted when its checkpoint is unavailable.\n")
    paper = r"""# Attention Heatmaps

We visualize internal attention coefficients of the validation-selected HiTSKT benchmark to examine how its hierarchy weights available information. For each head, the trained query and key projections are transformed by \(\phi(x)=\mathrm{ELU}(x)+1\). Although inference computes linear attention using prefix sums, equivalent coefficients can be reconstructed as
\[
a_{ij}=\frac{\mathbf1[j\le i]m_j\,\phi(q_i)^\top\phi(k_j)}
{\max\{\phi(q_i)^\top\sum_{t\le i}m_t\phi(k_t),10^{-6}\}},
\]
with padded queries set to zero. Multiplying these coefficients by the original projected values and applying the original output projection reproduces the model's attention output within the documented floating-point tolerance. This formulation does not use softmax or FAVOR+ random projections.

The lower triangle expresses the permitted chronological information flow: a query cannot attend to a future key. The Action Encoder weights completed exercise interactions; the Session Encoder weights completed session representations. Correct/Padding inputs contain previous outcomes through a one-position shift, while the Decoder uses target-question queries and shifted-correctness memory keys. Consequently the Decoder's diagonal is permitted without exposing the target answer. Special tokens and the configured historical context remain in inference; cropped figures are not renormalized.

Five test-cohort students are selected deterministically for each available dataset, without inspecting attention. The representative is the first eligible student; other students and individual heads appear in the supplement. These are illustrative case studies drawn from genuine held-out sessions, rather than estimates of population-level dataset differences.

"""
    for dataset, entry in manifest["datasets"].items():
        if entry["status"] != "verified":
            continue
        parts = entry["students"][0]["components"]
        action = next(c for c in parts if c["component"] == "action_encoder")
        correct = next(c for c in parts if c["component"] == "correct_padding_encoder")
        paper += (f"For {NAMES[dataset]}, the representative Action mean diagonal ranges from "
                  f"{action['mean_crop_diagonal_range'][0]:.5f} to {action['mean_crop_diagonal_range'][1]:.5f}. "
                  f"For its fifteenth query, the largest coefficient is assigned to historical exercise "
                  f"{action['last_displayed_row_peak_key_position_0_based'] + 1}; the five most recent displayed keys "
                  f"receive total weight {action['last_displayed_row_recent_five_displayed_key_mass']:.5f}. "
                  f"The displayed Correct/Padding row sums range from {correct['mean_crop_row_sum_range'][0]:.5f} "
                  f"to {correct['mean_crop_row_sum_range'][1]:.5f}, reflecting omitted BOS and intervening key positions. "
                  "Full head matrices and per-student statistics accompany the figures.\n\n")
    if any(v["status"] != "verified" for v in manifest["datasets"].values()):
        paper += "The requested three-dataset comparison is incomplete because some original dependencies are unavailable. We make no observed-pattern claim for unavailable datasets and provide no fabricated comparison panel.\n\n"
    paper += "Attention weights describe internal information weighting. They do not by themselves establish causal feature importance or actual skill mastery. These attention matrices are distinct from the earlier knowledge-state heatmaps, which visualized predicted correctness over skill-specific question banks.\n"
    latex = "% Requires \\usepackage{graphicx}. Include only files actually generated.\n"
    for dataset, entry in manifest["datasets"].items():
        if entry["status"] == "verified":
            latex += ("\\begin{figure}[t]\n  \\centering\n  \\includegraphics[width=\\linewidth]{report_graphs/"
                      + dataset + "_hitskt_attention_heatmap.png}\n  \\caption{Verified " + NAMES[dataset]
                      + " HiTSKT Action Encoder attention, averaged across heads, for 15 completed historical interactions. "
                      "Rows are queries and columns are keys; the causal upper triangle is zero.}\n  \\label{fig:" + dataset + "-attention}\n\\end{figure}\n\n")
    if "combined_figure" in manifest:
        latex += ("\\begin{figure}[t]\n  \\centering\n  \\includegraphics[width=\\linewidth]{report_graphs/"
                  + manifest["combined_figure"]["file"] + "}\n  \\caption{Representative HiTSKT Action Encoder attention for the verified datasets, "
                  "averaged across heads on a common [0,1] scale. Each panel depicts 15 chronological completed historical interactions. "
                  "These student case studies do not establish population differences.}\n  \\label{fig:hitskt-attention-comparison}\n\\end{figure}\n")
    for name, value in {"README.md": readme, "METHODOLOGY.md": methodology, "VERIFICATION.md": verification,
                        "CAPTIONS.md": captions, "PAPER_SUBSECTION.md": paper, "figures.tex": latex}.items():
        (folder / name).write_text(value, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=["all", *NAMES], default=["all"])
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--store", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--source-revision", default=None)
    parser.add_argument("--reuse-verified", action="store_true", help="Reuse figures only after identical code/source/software and complete checkpoint/store/output hash rechecks")
    args = parser.parse_args()
    require(args.dpi >= 300 and args.threads > 0, "Require >=300 DPI and positive thread count")
    root = args.repo_root.resolve()
    sys.path.insert(0, str(root))
    if sys.platform == "win32" and "ktbench.models" not in sys.modules:
        # The repository package initializer eagerly imports unrelated RKT code
        # requiring Unix's resource module. Load the original HiTSKT source
        # modules through a package namespace without that unrelated initializer.
        namespace = types.ModuleType("ktbench.models")
        namespace.__path__ = [str(root / "ktbench/models")]
        namespace.__package__ = "ktbench.models"
        sys.modules["ktbench.models"] = namespace
    global HiTSKT, CausalLinearAttention, Session, SessionExample, SessionStore, RollingSessionDataset, collate_hitskt
    from ktbench.models.hitskt import HiTSKT
    from ktbench.models.performer import CausalLinearAttention
    from ktbench.batching import Session, SessionExample, collate_hitskt
    from ktbench.data.session_store import SessionStore, RollingSessionDataset
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    datasets = list(NAMES) if "all" in args.dataset else list(dict.fromkeys(args.dataset))
    output = (args.output or root / "report_graphs").resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "attention_heatmaps").mkdir(exist_ok=True)
    processed = args.processed_root or root / "data/processed"
    checkpoints = args.checkpoint_root or root / "experiments/hitskt"
    stores = {}
    for override in args.store:
        key, path = override.split("=", 1)
        require(key in NAMES, "Unknown dataset in --store")
        stores[key] = Path(path)
    source_paths = ["ktbench/models/hitskt.py", "ktbench/models/performer.py", "ktbench/batching.py",
                    "ktbench/data/session_store.py", "scripts/train_hitskt.py", "reports/final_results.csv",
                    "report_graphs/generate_hitskt_knowledge_state_heatmaps.py",
                    "report_graphs/knowledge_state_heatmaps/VERIFICATION.md",
                    "report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json"]
    manifest = {"status": "running", "device": "cpu", "seed": SEED, "threads": args.threads, "dpi": args.dpi,
                "source_revision": args.source_revision, "selection_rule": SELECTION,
                "output_tolerances": {"absolute": ATOL, "relative": RTOL},
                "software": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__, "matplotlib": matplotlib.__version__},
                "source_sha256": {p: source_digest(root / p) for p in source_paths},
                "source_raw_sha256": {p: digest(root / p) for p in source_paths},
                "source_hash_policy": "Source comparison canonicalizes CRLF to LF only; checkpoint and dataset fingerprints always use unmodified bytes",
                "inference_and_individual_figure_code_sha256": inference_code_digest(Path(__file__)),
                "generator_sha256": digest(Path(__file__)), "datasets": {}}
    previous_path = output / "attention_heatmaps/reproducibility_manifest.json"
    previous = read_json(previous_path) if args.reuse_verified and previous_path.is_file() else {}
    for dataset in datasets:
        entry = manifest["datasets"][dataset] = {"status": "running"}
        print(f"{dataset}: verifying original checkpoint and data", flush=True)
        try:
            store_path = stores.get(dataset, processed / dataset / "full/session_store")
            checkpoint = checkpoints / dataset / "full/best_model.pt"
            old = previous.get("datasets", {}).get(dataset, {})
            same_code = (previous.get("generator_sha256") == manifest["generator_sha256"] or
                         previous.get("inference_and_individual_figure_code_sha256") == manifest["inference_and_individual_figure_code_sha256"])
            reusable = (old.get("status") == "verified" and same_code
                        and previous.get("source_sha256") == manifest["source_sha256"]
                        and previous.get("software") == manifest["software"] and previous.get("dpi") == args.dpi
                        and previous.get("threads") == args.threads)
            if reusable:
                relevant = {p: sha for p, sha in previous["files_sha256"].items()
                            if p.startswith(f"attention_heatmaps/{dataset}/") or p.startswith(f"{dataset}_hitskt_attention_heatmap.")}
                require(bool(relevant) and all((output / p).is_file() and digest(output / p) == sha for p, sha in relevant.items()),
                        "Existing verified output hashes changed; rerun without --reuse-verified")
                _, checked = checkpoint_info(root, dataset, checkpoint)
                require(not checked.get("checkpoint_missing"), "Cached dataset checkpoint now missing")
                open_store(root, dataset, store_path, checked)
                entry.update(old)
                entry.setdefault("attention_extraction_generator_sha256", previous.get("original_extraction_generator_sha256", previous["generator_sha256"]))
                entry["reused_after_complete_hash_recheck"] = True
                print(f"{dataset}: reused after code, checkpoint, store and output rechecks", flush=True)
            else:
                generate_dataset(root, dataset, store_path, checkpoint, output, args.dpi, entry)
                if entry["status"] == "verified":
                    entry["attention_extraction_generator_sha256"] = manifest["generator_sha256"]
        except Exception as exc:
            entry.update(status="verification_failed", error=str(exc))
            traceback.print_exc()
        print(f"{dataset}: {entry['status']}", flush=True)
    all_verified = all(v["status"] == "verified" for v in manifest["datasets"].values())
    manifest["status"] = "verified" if all_verified else "partial"
    snapshot = output / "attention_heatmaps/provenance/extraction_generator.py"
    if snapshot.is_file():
        manifest["preserved_extraction_source"] = {"file": snapshot.relative_to(output).as_posix(), "sha256": digest(snapshot)}
    available = [k for k in NAMES if k in manifest["datasets"] and manifest["datasets"][k]["status"] == "verified"]
    if len(available) >= 2:
        manifest["combined_figure"] = combined_figure(output, args.dpi, available)
    if len(available) == 3:
        manifest["combined_three_dataset_figure"] = "generated"
    else:
        manifest["combined_three_dataset_figure"] = "not generated: all three verified datasets required"
    write_reports(output, manifest)
    # The manifest intentionally excludes its own hash.
    files = [p for p in output.rglob("*") if p.is_file() and "__pycache__" not in p.parts and "knowledge_state" not in p.as_posix()
             and ("attention_heatmaps" in p.parts or "attention_heatmap" in p.name or p.name == "rebuild_ednet_attention_store.py")
             and p.name != "reproducibility_manifest.json"]
    manifest["files_sha256"] = {p.relative_to(output).as_posix(): digest(p) for p in sorted(files)}
    write_json(output / "attention_heatmaps/reproducibility_manifest.json", manifest)
    print(f"Run status: {manifest['status']}", flush=True)
    return 0 if all_verified else 2


if __name__ == "__main__":
    raise SystemExit(main())
