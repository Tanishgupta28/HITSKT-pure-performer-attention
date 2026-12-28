"""Validation-only experiments for HiTSKT with Causal Linear Attention."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import sys
import time
from pathlib import Path

import optuna
import torch

from ktbench.config import seed_everything
from ktbench.data.session_store import SessionStore, RollingSessionDataset
from ktbench.data.algebra2005 import AlgebraSessionTargets
from ktbench.hitskt_registry import HITSKT_TRAINING_CONFIGS, HITSKT_COMMON_CONFIG
from ktbench.models import HiTSKT, HiTSKTConfig
from ktbench.training import (
    ValidationAUCEarlyStopping,
    capture_rng_state,
    restore_rng_state,
)
from scripts.train_baseline import _verify_finite_resume_state
from scripts.train_hitskt import _run_epoch

NAME = "HiTSKT with Causal Linear Attention"
DATASETS = ("assist2012", "junyi", "ednet_kt1")
GRID = dict(
    width=[32, 64, 128, 256],
    learning_rate=[1e-5, 5e-5, 1e-4, 5e-4, 0.001, 0.005],
    dropout=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    maximum_batch_size=[16, 32, 64, 128],
)


def profile(dataset, overrides):
    cfg = {
        **HITSKT_COMMON_CONFIG,
        **HITSKT_TRAINING_CONFIGS[dataset],
        **overrides,
        "model": NAME,
    }
    if not (
        cfg["width"] > 0
        and cfg["width"] % cfg["heads"] == 0
        and cfg["maximum_batch_size"] > 0
        and 0 <= cfg["dropout"] < 1
        and 0 < cfg["learning_rate"] < math.inf
        and 0 <= cfg["seed"] < 2**32
    ):
        raise ValueError("Invalid width, batch cap, dropout, LR or seed")
    return cfg


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def record(out, rows):
    flat = [
        {
            "epoch": r["epoch"],
            "split": s,
            **r[s],
            "seconds": r["seconds"],
            "allocated": r["allocated"],
            "reserved": r["reserved"],
        }
        for r in rows
        for s in ("train", "validation")
    ]
    if flat:
        tmp = out / "metrics.csv.tmp"
        with tmp.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=flat[0])
            writer.writeheader()
            writer.writerows(flat)
        tmp.replace(out / "metrics.csv")


def run(store, cfg, out, device, limit=None, resume=False, trial=None):
    if limit is not None and not 1 <= limit < cfg["epoch_ceiling"]:
        raise ValueError("Pilot must be shorter than the original ceiling")
    cfg = dict(
        cfg,
        metadata_sha256=hashlib.sha256(
            (store.root / "metadata.json").read_bytes()
        ).hexdigest(),
        device=device.type,
    )
    if (cfg["dataset"] == "assist2012") != store.strict_timestamp_history:
        raise ValueError("incompatible chronology")
    config = out / "config.json"
    last = out / "last.pt"
    best = out / "best.pt"
    status = out / "result.json"
    if out.exists():
        if not resume or json.loads(config.read_text()) != cfg:
            raise ValueError("Existing run or resume configuration mismatch")
        if status.exists() and json.loads(status.read_text())["status"] in (
            "COMPLETE",
            "PRUNED",
        ):
            raise ValueError("Terminal experiment")
    else:
        out.mkdir(parents=True)
        write(config, cfg)
    result = dict(
        **cfg,
        experiment_id=out.name,
        status="RUNNING",
        pilot_epochs=limit,
        checkpoint=str(best),
        command=shlex.join(sys.orig_argv),
    )
    with (out / "commands.txt").open("a") as f:
        print(result["command"], file=f)
    write(status, result)
    rows = []
    control = ValidationAUCEarlyStopping()
    started = time.monotonic()
    try:
        seed_everything(cfg["seed"])
        cls = (
            AlgebraSessionTargets
            if store.strict_timestamp_history
            else RollingSessionDataset
        )
        train, val = [
            cls(store, s, history_sessions=cfg["history_sessions"])
            for s in ("train", "validation")
        ]
        keys = (
            "width",
            "heads",
            "feedforward_width",
            "dropout",
            "action_layers",
            "session_layers",
            "decoder_layers",
            "correct_layers",
        )
        model = HiTSKT(
            HiTSKTConfig(
                num_questions=store.metadata["num_questions"],
                num_skills=store.metadata["num_skills"],
                **{k: cfg[k] for k in keys},
            )
        ).to(device)
        result["parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=True)
            if saved["experiment"] != cfg:
                raise ValueError("Checkpoint mismatch")
            _verify_finite_resume_state(saved)
            model.load_state_dict(saved["state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            rows = saved["history"]
            for r in rows:
                control.step(r["epoch"], r["validation"]["roc_auc"])
            restore_rng_state(saved["rng_state"])
            del saved

        def sync():
            # Rebuild on resume too, in case the last save preceded a crash.
            # Adam and RNG are needed only for the latest epoch.
            if control.best_epoch == len(rows):
                tmp = out / "best.tmp"
                torch.save(
                    dict(
                        **model.checkpoint(),
                        epoch=control.best_epoch,
                        validation_roc_auc=control.best_validation_auc,
                        experiment=cfg,
                    ),
                    tmp,
                )
                tmp.replace(best)
            record(out, rows)
            result.update(
                epochs=len(rows),
                best_epoch=control.best_epoch,
                best_validation_auc=control.best_validation_auc,
                validation_loss=rows[control.best_epoch - 1]["validation"]["loss"],
                training_seconds=sum(r["seconds"] for r in rows),
                peak_allocated=max(r["allocated"] for r in rows),
                peak_reserved=max(r["reserved"] for r in rows),
            )
            write(status, result)

        if rows:
            if trial is not None:
                for row in rows:
                    trial.report(row["validation"]["roc_auc"], row["epoch"])
            if limit is not None and limit < len(rows):
                raise ValueError("Cannot resume to a shorter pilot")
            sync()
        for epoch in range(len(rows) + 1, (limit or cfg["epoch_ceiling"]) + 1):
            if control.should_stop:
                break
            # Optional cooperative pause. The previous epoch has been saved,
            # reported and checked for pruning. The study requeues these params.
            pause = os.environ.get("HITSKT_PAUSE_FILE")
            if trial is not None and pause and Path(pause).exists():
                raise KeyboardInterrupt("Pause requested at epoch boundary")
            if (
                shutil.disk_usage(out).free
                < 10 * 2**30 + result["parameters"] * 16 + 64 * 2**20
            ):
                raise OSError("Insufficient free checkpoint space")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            row = {"epoch": epoch}
            for split, data, opt in (
                ("train", train, optimizer),
                ("validation", val, None),
            ):
                values = _run_epoch(
                    model,
                    data,
                    device=device,
                    epoch=epoch,
                    optimizer=opt,
                    workers=cfg["workers"],
                    sampler_seed=cfg["seed"],
                    training_batch_size=cfg["maximum_batch_size"],
                )
                if not all(math.isfinite(x) for x in values.values()):
                    raise FloatingPointError(split)
                row[split] = values
            score = row["validation"]["roc_auc"]
            control.step(epoch, score)
            payload = model.checkpoint()
            payload.update(
                epoch=epoch,
                validation_roc_auc=score,
                experiment=cfg,
                optimizer_state_dict=optimizer.state_dict(),
                rng_state=capture_rng_state(),
                history=rows,
            )
            _verify_finite_resume_state(payload)
            row.update(
                seconds=time.monotonic() - t,
                allocated=(
                    torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
                ),
                reserved=(
                    torch.cuda.max_memory_reserved() if device.type == "cuda" else 0
                ),
            )
            rows.append(row)
            torch.save(payload, out / "last.tmp")
            (out / "last.tmp").replace(last)
            sync()
            print(json.dumps(row), flush=True)
            if trial is not None:
                trial.report(score, epoch)
                if (
                    trial.should_prune()
                    and not control.should_stop
                    and epoch < cfg["epoch_ceiling"]
                ):
                    raise optuna.TrialPruned()
        result["status"] = "PILOT" if limit else "COMPLETE"
        return control.best_validation_auc
    except BaseException as exc:
        result.update(
            error=repr(exc),
            status=(
                "PRUNED"
                if isinstance(exc, optuna.TrialPruned)
                else (
                    "OOM"
                    if isinstance(exc, torch.cuda.OutOfMemoryError)
                    else (
                        "INTERRUPTED"
                        if isinstance(exc, KeyboardInterrupt)
                        else "FAILED"
                    )
                )
            ),
        )
        if device.type == "cuda":
            result["failure_peak_reserved"] = torch.cuda.max_memory_reserved()
        raise
    finally:
        result["invocation_seconds"] = time.monotonic() - started
        write(status, result)


def distributions(grid, continuous=None):
    result = {}
    for k, v in grid.items():
        scale = (continuous or {}).get(k)
        if scale is None:
            result[k] = optuna.distributions.CategoricalDistribution(v)
        else:
            if (
                k not in ("dropout", "learning_rate")
                or scale not in ("log", "linear")
                or len(v) != 2
            ):
                raise ValueError("Invalid search distribution")
            result[k] = optuna.distributions.FloatDistribution(*v, log=scale == "log")
    return result


def allowed(params, grid, continuous):
    return all(
        (v[0] <= params[k] <= v[1] if k in continuous else params[k] in v)
        for k, v in grid.items()
    )


def import_controls(study, cfg, grid, limit, continuous=None):
    """Seed a new study using existing comparable validation curves only."""
    d = cfg["dataset"]
    sources = (
        Path("experiments/hitskt") / d / "full",
        Path("report_graphs/ablation/evidence") / d / "no_dropout",
    )
    for source in sources:
        baseline = json.loads((source / "config.json").read_text())
        if not (source / "_SUCCESS").exists() or any(
            cfg[k] != baseline[k]
            for k in (
                "seed",
                "width",
                "heads",
                "feedforward_width",
                "maximum_batch_size",
                "token_budget",
                "bucket_size",
                "learning_rate",
                "history_sessions",
                "weight_decay",
                "epoch_ceiling",
                "optimizer",
            )
        ):
            raise ValueError("Reference trial is not comparable")
        if any(t.params == {k: baseline[k] for k in grid} for t in study.trials):
            continue
        with (source / "metrics.csv").open() as f:
            scores = {
                int(r["epoch"]): float(r["roc_auc"])
                for r in csv.DictReader(f)
                if r["split"] == "validation"
                and (not limit or int(r["epoch"]) <= limit)
            }
        study.add_trial(
            optuna.trial.create_trial(
                params={k: baseline[k] for k in grid},
                distributions=distributions(grid, continuous),
                value=max(scores.values()),
                intermediate_values=scores,
                user_attrs={"reference": str(source)},
            )
        )


def load_plan(path, cfg):
    plan = json.loads(path.read_text())
    grid = plan["grid"]
    if (
        plan["dataset"] != cfg["dataset"]
        or plan["seed"] != cfg["seed"]
        or set(grid) != set(GRID)
    ):
        raise ValueError("Study plan mismatch")
    continuous = plan.get("continuous", {})
    distributions(grid, continuous)
    if not allowed(cfg, grid, continuous):
        raise ValueError("Missing baseline")
    for key, values in grid.items():
        if len(set(values)) != len(values):
            raise ValueError("Missing baseline or duplicate setting")
        for value in values:
            if key in ("maximum_batch_size", "width") and type(value) != int:
                raise ValueError(key)
            profile(cfg["dataset"], dict(cfg, **{key: value}))
    if cfg["dataset"] == "ednet_kt1" and max(grid["width"]) > 128:
        raise ValueError("Unsafe EdNet-KT1 width")
    return plan


def import_full_runs(study, plan, cfg, fingerprint):
    """Only register matching, complete validation trajectories."""
    grid = plan["grid"]
    continuous = plan.get("continuous", {})
    for run in plan["completed_runs"]:
        source = Path(run)
        row = json.loads((source / "result.json").read_text())
        if (
            row["status"] != "COMPLETE"
            or row["metadata_sha256"] != fingerprint
            or row["pilot_epochs"] is not None
        ):
            raise ValueError("Non-comparable run")
        if any(row[k] != v for k, v in cfg.items() if k not in GRID):
            raise ValueError("Fixed hyperparameters changed")
        params = {k: row[k] for k in grid}
        if not allowed(params, grid, continuous):
            raise ValueError("Reference outside search space")
        if any(t.params == params for t in study.trials):
            continue
        with (source / "metrics.csv").open() as f:
            scores = {
                int(r["epoch"]): float(r["roc_auc"])
                for r in csv.DictReader(f)
                if r["split"] == "validation"
            }
        control = ValidationAUCEarlyStopping()
        for epoch in range(1, row["epochs"] + 1):
            if control.should_stop:
                raise ValueError("Invalid stopping history")
            control.step(epoch, scores[epoch])
        if (
            len(scores) != row["epochs"]
            or control.best_epoch != row["best_epoch"]
            or control.best_validation_auc != row["best_validation_auc"]
            or not (control.should_stop or len(scores) == cfg["epoch_ceiling"])
        ):
            raise ValueError("Incomplete validation evidence")
        study.add_trial(
            optuna.trial.create_trial(
                params=params,
                distributions=distributions(grid, continuous),
                value=control.best_validation_auc,
                intermediate_values=scores,
                user_attrs={"reference": run},
            )
        )


def study_run(store, cfg, root, device, limit, count, reference=False, plan=None):
    root.mkdir(parents=True, exist_ok=True)
    grid = {k: sorted(set(v + [cfg[k]])) for k, v in GRID.items()}
    grid["width"] = [w for w in grid["width"] if w % cfg["heads"] == 0]
    if plan:
        if limit is not None:
            raise ValueError("Full study plans cannot be used for pilots")
        grid = plan["grid"]
    contract = dict(
        config=cfg,
        limit=limit,
        grid=grid,
        metadata=hashlib.sha256(
            (store.root / "metadata.json").read_bytes()
        ).hexdigest(),
    )
    if plan:
        contract["plan"] = plan
    path = root / "study.json"
    if path.exists():
        if json.loads(path.read_text()) != contract:
            raise ValueError("Study protocol changed")
    else:
        write(path, contract)
    uri = "sqlite:///" + str((root / "study.db").resolve())
    prior_count = (
        len(optuna.load_study(storage=uri, study_name=cfg["dataset"]).trials)
        if (root / "study.db").exists()
        else 0
    )
    study = optuna.create_study(
        direction="maximize",
        study_name=cfg["dataset"],
        storage=uri,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(
            seed=(cfg["seed"] + prior_count) % 2**32,
            n_startup_trials=3,
            n_ei_candidates=24 if (plan or {}).get("continuous") else 4,
        ),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=1, n_warmup_steps=plan["pruning_warmup"] if plan else 1
        ),
    )
    continuous = (plan or {}).get("continuous", {})
    if plan or (reference and not study.trials):
        import_controls(study, cfg, grid, limit, continuous)
    if plan:
        import_full_runs(study, plan, cfg, contract["metadata"])
    # Exclusive study lock in main means a RUNNING trial belongs to an interrupted call.
    for old in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(old.number, state=optuna.trial.TrialState.FAIL)
        if set(old.params) == set(grid):
            study.enqueue_trial(
                old.params,
                user_attrs={"resume_id": old.user_attrs.get("resume_id", old.number)},
            )

    def objective(trial):
        chosen = {
            k: (
                trial.suggest_float(k, *v, log=continuous[k] == "log")
                if k in continuous
                else trial.suggest_categorical(k, v)
            )
            for k, v in grid.items()
        }
        out = root / str(trial.user_attrs.get("resume_id", trial.number))
        trial.set_user_attr("directory", str(out))
        for old in study.get_trials(
            states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
        ):
            if old.params == chosen:
                trial.set_user_attr("duplicate_of", old.number)
                raise optuna.TrialPruned("duplicate configuration")
        try:
            if (out / "result.json").exists():
                prior = json.loads((out / "result.json").read_text())
                if prior["status"] in ("COMPLETE", "PILOT"):
                    return prior["best_validation_auc"]
            return run(
                store,
                {**cfg, **chosen},
                out,
                device,
                limit,
                resume=out.exists(),
                trial=trial,
            )
        except KeyboardInterrupt:
            study.enqueue_trial(chosen, user_attrs={"resume_id": int(out.name)})
            raise
        except Exception as e:
            trial.set_user_attr("reason", repr(e))
            raise

    study.optimize(
        objective,
        n_trials=count,
        catch=(torch.cuda.OutOfMemoryError, FloatingPointError, ValueError),
        gc_after_trial=True,
    )
    return study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("/workspace/hitskt-recovery"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int)
    p.add_argument("--pilot-epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--trials", type=int, help="Run this many additional Optuna trials")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--study-plan", type=Path)
    for k in GRID:
        p.add_argument("--" + k.replace("_", "-"), type=type(GRID[k][0]))
    a = p.parse_args()
    if a.trials is not None and (
        a.trials < 0 or a.resume or any(getattr(a, k) is not None for k in GRID)
    ):
        p.error("Use --trials with baseline settings. Study resume is automatic.")
    if a.study_plan and (a.trials is None or a.pilot_epochs):
        p.error("Study plans require a full study")
    if a.reference and not a.trials:
        p.error("--reference requires --trials")
    base = json.loads(
        (Path("experiments/hitskt") / a.dataset / "full/config.json").read_text()
    )
    overrides = {k: getattr(a, k) for k in GRID if getattr(a, k) is not None}
    cfg = profile(
        a.dataset,
        dict(
            dataset=a.dataset,
            seed=a.seed,
            workers=base["workers"] if a.workers is None else a.workers,
            **overrides,
        ),
    )
    store = SessionStore(a.root / a.dataset / "session_store")
    expected = json.loads(
        (
            Path("report_graphs/ablation/evidence")
            / a.dataset
            / "no_dropout/dataset_verification.json"
        ).read_text()
    )
    if (
        hashlib.sha256((store.root / "metadata.json").read_bytes()).hexdigest()
        != expected["session_store_files_sha256"]["metadata.json"]
    ):
        raise ValueError("Wrong dataset metadata")
    with (a.root / "linear.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device("cuda")
        if a.trials is not None:
            study_run(
                store,
                cfg,
                a.output,
                device,
                a.pilot_epochs,
                a.trials,
                a.reference,
                load_plan(a.study_plan, cfg) if a.study_plan else None,
            )
        else:
            run(store, cfg, a.output, device, a.pilot_epochs, a.resume)


if __name__ == "__main__":
    main()
