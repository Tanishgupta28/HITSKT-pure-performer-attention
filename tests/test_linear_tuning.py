import json

import optuna
import pytest
import torch

from scripts import tune_linear as t
from test_session_store import _processed_fixture, build_session_store


@pytest.fixture
def setup(tmp_path):
    build_session_store(_processed_fixture(tmp_path / "data"), tmp_path / "store")
    cfg = t.profile(
        "junyi",
        dict(
            dataset="junyi",
            seed=11,
            workers=0,
            width=16,
            feedforward_width=32,
            maximum_batch_size=2,
        ),
    )
    return t.SessionStore(tmp_path / "store"), cfg


def test_exact_resume_no_holdout(setup, tmp_path, monkeypatch):
    store, cfg = setup
    splits = []
    original = t.RollingSessionDataset

    def guard(store, split, **kwargs):
        splits.append(split)
        assert split in ("train", "validation")
        return original(store, split, **kwargs)

    monkeypatch.setattr(t, "RollingSessionDataset", guard)

    def train(path, limit, resume=False):
        return t.run(store, cfg, tmp_path / path, torch.device("cpu"), limit, resume)

    train("a", 2)
    train("b", 1)
    train("b", 2, True)
    assert splits == ["train", "validation"] * 3
    a, b = [torch.load(tmp_path / p / "last.pt", weights_only=True) for p in ("a", "b")]
    assert all(torch.equal(a["state_dict"][k], v) for k, v in b["state_dict"].items())
    assert a["history"][-1]["validation"] == b["history"][-1]["validation"]
    with pytest.raises(ValueError):
        train("b", 2)
    cfg["seed"] += 1
    with pytest.raises(ValueError):
        train("b", 2, True)


def test_early_stopping_and_oom(setup, tmp_path, monkeypatch):
    store, cfg = setup
    monkeypatch.setattr(t, "_run_epoch", lambda *a, **kw: dict(roc_auc=0.75, loss=0.5))
    out = tmp_path / "flat"
    t.run(store, cfg, out, torch.device("cpu"))
    r = json.loads((out / "result.json").read_text())
    assert (r["epochs"], r["best_epoch"], r["status"]) == (6, 1, "COMPLETE")

    def fail(*a, **kw):
        raise torch.cuda.OutOfMemoryError()

    monkeypatch.setattr(t, "_run_epoch", fail)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        t.run(store, cfg, tmp_path / "oom", torch.device("cpu"))
    assert json.loads((tmp_path / "oom/result.json").read_text())["status"] == "OOM"


def test_optuna_restart_and_pruning(setup, tmp_path, monkeypatch):
    store, cfg = setup
    path = tmp_path / "study"
    for score in [0.8, 0.6]:
        monkeypatch.setattr(
            t, "_run_epoch", lambda *a, **kw: dict(roc_auc=score, loss=0.7)
        )
        study = t.study_run(store, cfg, path, torch.device("cpu"), 1, 1, False)
    assert study.best_value == 0.8
    assert study.trials[1].state == optuna.trial.TrialState.PRUNED
    assert study.trials[1].intermediate_values == {1: 0.6}
    with pytest.raises(ValueError):
        t.study_run(store, cfg, path, torch.device("cpu"), 2, 1)


@pytest.mark.parametrize("dataset", t.DATASETS)
def test_control_import(dataset):
    cfg = t.profile(dataset, dict(seed=42, dataset=dataset))
    grid = {k: sorted(set(v + [cfg[k]])) for k, v in t.GRID.items()}
    study = optuna.create_study(direction="maximize")
    t.import_controls(study, cfg, grid, 2)
    assert len(study.trials) == 2
    assert {x.params["dropout"] for x in study.trials} == {0.0, 0.1}
    for x in study.trials:
        assert set(x.intermediate_values) == {1, 2}
        assert x.value == max(x.intermediate_values.values())


def test_optuna_interrupted_trial_continues_from_last(setup, tmp_path, monkeypatch):
    store, cfg = setup
    path = tmp_path / "interrupted"
    seen = []

    def step(*args, epoch, **kwargs):
        seen.append(epoch)
        if len(seen) == 3:
            raise KeyboardInterrupt()
        return dict(roc_auc=0.6 + epoch * 0.01, loss=0.6)

    monkeypatch.setattr(t, "_run_epoch", step)
    with pytest.raises(KeyboardInterrupt):
        t.study_run(store, cfg, path, torch.device("cpu"), 2, 1)
    study = t.study_run(store, cfg, path, torch.device("cpu"), 2, 1)
    assert seen == [1, 1, 2, 2, 2]
    assert study.trials[0].params == study.trials[1].params
    assert study.trials[1].intermediate_values == {1: 0.61, 2: 0.62}
    assert study.best_value == 0.62


def test_compact_best_and_resume_payload(setup, tmp_path):
    store, cfg = setup
    out = tmp_path / "compact"
    t.run(store, cfg, out, torch.device("cpu"), 1)
    best = torch.load(out / "best.pt", weights_only=True)
    last = torch.load(out / "last.pt", weights_only=True)
    assert "rng_state" in last and "optimizer_state_dict" in last
    assert "optimizer_state_dict" not in best and "rng_state" not in best
    restored = t.HiTSKT.from_checkpoint(out / "best.pt")
    assert all(
        torch.equal(v, last["state_dict"][k]) for k, v in restored.state_dict().items()
    )


@pytest.mark.parametrize("dataset", t.DATASETS)
def test_joint_plan(dataset):
    from pathlib import Path

    cfg = t.profile(dataset, dict(dataset=dataset, seed=42))
    plan = t.load_plan(Path("reports/linear-joint/plans") / (dataset + ".json"), cfg)
    dist = t.distributions(plan["grid"], plan["continuous"])
    assert dist["learning_rate"].log and not dist["dropout"].log
    assert dist["learning_rate"].low == 1e-5 and dist["learning_rate"].high == 0.005
    assert dist["dropout"].low == 0 and dist["dropout"].high == 0.5
    assert (256 in dist["width"].choices) == (dataset != "ednet_kt1")
    assert t.allowed(
        dict(cfg, learning_rate=0.000753, dropout=0.234),
        plan["grid"],
        plan["continuous"],
    )
    assert not t.allowed(
        dict(cfg, learning_rate=0.006), plan["grid"], plan["continuous"]
    )
