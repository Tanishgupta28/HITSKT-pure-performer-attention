"""Check a frozen 28 December recovery tree. Never open a source study for writing."""

import argparse, os, json, sqlite3, hashlib, csv, shutil, tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import optuna
from pathlib import Path
from collections import Counter
import torch
from scripts.train_baseline import _verify_finite_resume_state
from ktbench.models import HiTSKT
from ktbench.training import restore_rng_state, ValidationAUCEarlyStopping

torch.set_num_threads(2)
assert not torch.cuda.is_available()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("recovery", type=Path)
R = parser.parse_args().recovery.resolve()
if not __debug__ or not R.is_dir():
    raise RuntimeError("An existing recovery root and assertions are required")
D = R / "cla-joint-resumed" / "ednet_kt1"
trial = D / "17"
read = lambda p: json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


studies = sorted(R.rglob("study.db"))
assert len(studies) == 11 and (R / "cla-joint-resumed/ednet-extension/PAUSE").exists()
for db in studies:
    assert not any(Path(str(db) + ext).exists() for ext in ("-journal", "-wal", "-shm"))
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as c:
        assert c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert not c.execute("pragma foreign_key_check").fetchall()
        print(
            "DB",
            db.relative_to(R),
            c.execute("select state,count(*) from trials group by state").fetchall(),
        )
        if db == D / "study.db":
            print(
                "tail",
                c.execute(
                    "select number,state,trial_id from trials order by number desc limit 4"
                ).fetchall(),
            )
            tid = c.execute("select trial_id from trials where number=17").fetchone()[0]
            scores = dict(
                c.execute(
                    "select step,intermediate_value from trial_intermediate_values where trial_id=?",
                    (tid,),
                )
            )
            print(
                "next",
                c.execute(
                    "select number,key,value_json from trials join trial_user_attributes using(trial_id) where state='WAITING'"
                ).fetchall(),
            )
            print(
                "params",
                c.execute(
                    "select number,key,value_json from trials join trial_system_attributes using(trial_id) where state='WAITING'"
                ).fetchall(),
            )
r = read(trial / "result.json")
cfg = read(trial / "config.json")
assert sha(R / "ednet_kt1/session_store/metadata.json") == r["metadata_sha256"]
last = torch.load(trial / "last.pt", map_location="cpu", weights_only=True)
best = torch.load(trial / "best.pt", map_location="cpu", weights_only=True)
assert last["experiment"] == best["experiment"] == cfg
model = HiTSKT.from_checkpoint(trial / "best.pt")
assert sum(p.numel() for p in model.parameters()) == r["parameters"]
model.load_state_dict(last["state_dict"], strict=True)
opt = torch.optim.Adam(
    model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
)
opt.load_state_dict(last["optimizer_state_dict"])
assert len(opt.state) > 0 and opt.param_groups[0]["lr"] == cfg["learning_rate"]
for param, state in opt.state.items():
    assert param.shape == state["exp_avg"].shape == state["exp_avg_sq"].shape
_verify_finite_resume_state(last)
restore_rng_state(last["rng_state"])
gpu = last["rng_state"]["torch_cuda"]
assert len(gpu) == 1 and gpu[0].dtype == torch.uint8 and gpu[0].numel() > 0
stop = ValidationAUCEarlyStopping()
rows = last["history"]
metrics = list(csv.DictReader((trial / "metrics.csv").open()))
assert len(rows) == last["epoch"] == r["epochs"] == len(scores) == len(metrics) // 2
for i, row in enumerate(rows, 1):
    assert i == row["epoch"]
    val = row["validation"]["roc_auc"]
    assert scores[i] == val
    for part, met in zip(
        ["train", "validation"], metrics[2 * i - 2 : 2 * i], strict=True
    ):
        assert met["split"] == part and int(met["epoch"]) == i
        assert (
            float(met["roc_auc"]) == row[part]["roc_auc"]
            and float(met["loss"]) == row[part]["loss"]
        )
    stop.step(i, val)
assert best["epoch"] == r["best_epoch"] == stop.best_epoch
assert (
    best["validation_roc_auc"] == r["best_validation_auc"] == stop.best_validation_auc
)
print(
    "RESTORED",
    r["status"],
    last["epoch"],
    stop.best_epoch,
    stop.best_validation_auc,
    stop.consecutive_epochs_without_improvement,
    stop.should_stop,
    len(opt.state),
    gpu[0].numel(),
)
for name in ("best.pt", "last.pt"):
    print(name, sha(trial / name))
print("No optimizer step, training, evaluation or CUDA access.")

assert (
    r["status"] == "INTERRUPTED"
    and r["epochs"] == 11
    and stop.consecutive_epochs_without_improvement == 1
    and not stop.should_stop
)
with tempfile.TemporaryDirectory() as tmp:
    testdb = Path(tmp) / "study.db"
    db = D / "study.db"
    original_sha = sha(db)
    shutil.copyfile(db, testdb)
    study = optuna.load_study(
        study_name="ednet_kt1", storage="sqlite:///" + str(testdb)
    )
    trials = study.get_trials(deepcopy=False)
    assert (
        len(trials) == 19
        and trials[17].state.name == "FAIL"
        and trials[18].state.name == "WAITING"
    )
    assert (
        trials[18].user_attrs["resume_id"] == 17
        and trials[18].system_attrs["fixed_params"] == trials[17].params
    )
    t = study.ask(fixed_distributions=trials[17].distributions)
    assert (
        t.number == 18
        and t.params == trials[17].params
        and t.user_attrs["resume_id"] == 17
    )
    assert all(cfg[k] == v for k, v in t.params.items())
    for i, score in sorted(scores.items()):
        t.report(score, i)
    assert study.trials[18].intermediate_values == scores
    assert sha(db) == original_sha
    print(
        "Disposable copy selected waiting trial 18, resume_id 17. Parameters and 11 prior scores match. Next epoch 12."
    )
