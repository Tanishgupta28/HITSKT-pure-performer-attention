"""One local, CPU-only publication after the two existing queues finish."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R = Path("/workspace/hitskt-recovery")
A = R / "original-assist2012"
W = R / "cla-joint-resumed"
H = Path("reports/original-hitskt-assist2012")
E = Path("reports/linear-joint/ednet-extension")
D = Path("reports/research-release")
BRANCH = "research/optuna-optimization"
REMOTE = "https://github.com/Tanishgupta28/HITSKT-pure-performer-attention.git"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def guard(base):
    require(
        git("branch", "--show-current") == BRANCH and git("rev-parse", "HEAD") == base,
        "The checkout changed. Leave the follow-up for review.",
    )
    require(git("remote", "get-url", "--push", "origin") == REMOTE, "Origin changed")
    require(not git("diff", "--cached", "--name-only"), "The index is in use")


def ready():
    return (
        (H / "final_results.json").is_file()
        and (E / "importance.json").is_file()
        and (W / "ednet-extension/queue.log").read_text().rstrip().endswith(" FINISHED")
        and (A / "queue.log")
        .read_text()
        .rstrip()
        .endswith(" original HiTSKT evaluation complete")
    )


def read(p):
    return json.loads(p.read_text())


def publish(base):
    guard(base)
    require(ready(), "Both existing jobs must have finished")
    changed = set(git("diff", "--name-only").splitlines())
    for filename in changed:
        require(
            filename in ("status.txt", "optuna_trials.txt", "prompt.txt")
            or Path(filename).parent == E,
            "Review local edits before publication",
        )
    require(
        (A / "after-ednet-status.txt").read_bytes() == Path("status.txt").read_bytes(),
        "Status changed during official training",
    )
    result = read(H / "final_results.json")
    lock = read(H / "locked.json")
    require(
        result["dataset"] == "assist2012"
        and result["seed"] == 42
        and result["best_validation_auc"] == lock["best_validation_auc"]
        and result["best_epoch"] == lock["best_epoch"]
        and read(H / "config.json")
        == lock["config"]
        == read(H / "preflight.json")["config"],
        "The official run and its lock differ",
    )
    ext = read(E / "additional.json")
    done = [r for r in ext if r["status"] in ("COMPLETE", "PRUNED", "OOM")]
    require(
        len(done) == 10 and not any(r["status"] in ("RUNNING", "WAITING") for r in ext),
        "Unfinished extension",
    )
    require(
        "20/20 EdNet attempts overall" in (E / "report.txt").read_text(),
        "Missing final report",
    )
    for path, args in [
        (H / "publish.py", []),
        ("scripts/research_tables.py", ["--verify-live", str(W)]),
        ("scripts/hyperparameter_tuning.py", ["--verify-live", str(W)]),
        ("scripts/checkpoint_manifest.py", []),
    ]:
        subprocess.run([sys.executable, "-B", str(path), *args], check=True)

    guard(base)
    study = read(Path("hyperparameter_tables/evidence.json"))["studies"][2]
    best = study["best"]
    summary = (
        f"Official HiTSKT on ASSIST2012 finished {result['finished'][:10]} UTC. "
        f"Best validation ROC-AUC was {result['best_validation_auc']:.7f} at epoch {result['best_epoch']}. "
        f"Test ROC-AUC was {result['test']['roc_auc']:.7f} on 901,241 targets. "
        f"All 20 EdNet attempts closed. The best newly sampled validation ROC-AUC was "
        f"{best['objective']:.7f} at trial #{best['trial']}. The extension did not change the test lock."
    )
    overview = D / "overview.txt"
    old = overview.read_text()
    current = (
        "HiTSKT with Causal Linear Attention | Project status | "
        + result["finished"][:10]
        + " UTC\n\n"
        + summary
        + "\n\nCOMPLETED\n"
        + old.split("COMPLETED\n", 1)[1].split("ONGOING AND PENDING")[0]
        + "INTERRUPTIONS AND LIMITATIONS"
        + old.split("INTERRUPTIONS AND LIMITATIONS", 1)[1]
    )
    overview.write_text(current)
    Path("status.txt").write_text(
        current
        + "\n"
        + (H / "overview.txt").read_text()
        + "\n"
        + (E / "report.txt").read_text()
        + "\n--- Initial studies before extension ---\n\n"
        + (W / "ednet-extension/before/status.txt").read_text()
    )
    docs = [
        Path(x)
        for x in [
            "README.md",
            "project-memory/CURRENT_STATE.md",
            "project-memory/NEXT_CHECKPOINT.md",
            "project-memory/README.md",
        ]
    ] + [D / "README.md"]
    for path in docs:
        title, prior = path.read_text().split("\n", 1)
        path.write_text(
            title
            + "\n\n## Completed research update\n\n"
            + summary
            + "\n\nSee model_comparison.xlsx, status.txt and hyperparameter_tables/ at the project root. "
            "The queue instructions below describe the earlier snapshot. Both jobs are complete.\n\n"
            "## Archived 28 December snapshot\n" + prior
        )

    paths = docs + [
        overview,
        D / "checkpoints.csv",
        Path("status.txt"),
        Path("optuna_trials.txt"),
        Path("model_comparison.xlsx"),
        Path("model_comparison.txt"),
    ]
    paths += [
        H / name
        for name in (
            "config.json epochs.json metrics.csv locked.json final_results.json "
            "comparison.csv overview.txt auc.png auc.pdf loss.png loss.pdf model_comparison.xlsx"
        ).split()
    ]
    paths += [E / "report.txt"]
    paths += [
        E / f"{name}.{ext}"
        for name in (
            "epochs",
            "trials",
            "additional",
            "comparison",
            "importance-inputs",
            "importance",
        )
        for ext in ("csv", "json")
    ]
    paths += [
        E / f"{name}.{ext}"
        for name in ("history", "comparison", "curves", "importance")
        for ext in ("png", "pdf")
    ]
    paths += [
        Path(x)
        for x in git("ls-files", "hyperparameter_tables").splitlines()
        if not x.endswith(".md")
    ]
    for p in paths:
        require(
            p.is_file()
            and p.resolve() == Path.cwd() / p
            and 0 < p.stat().st_size < 10_000_000,
            f"Review missing or unexpected artifact {p}",
        )
        if p.suffix in (".json", ".csv", ".txt", ".md", ".tex"):
            text = p.read_text().lower()
            require(
                not any(
                    k in text
                    for k in (
                        '"student_id":',
                        '"user_id":',
                        '"event_ids":',
                        "ghp_",
                        "github_pat_",
                        "-----begin private key",
                        "authorization: bearer",
                    )
                ),
                f"Review {p}",
            )
    guard(base)
    git("add", "--", *paths)
    print(
        git(
            "-c",
            "user.name=Codex",
            "-c",
            "user.email=codex@users.noreply.github.com",
            "commit",
            "--only",
            "-m",
            "Report verified original ASSIST2012 evaluation and completed EdNet validation extension",
            "--",
            *paths,
        )
    )
    tip = git("rev-parse", "HEAD")
    require(
        git("rev-parse", tip + "^") == base
        and git("remote", "get-url", "--push", "origin") == REMOTE,
        "Review the follow-up before pushing",
    )
    print("Local follow-up", tip, flush=True)
    ref = "refs/heads/" + BRANCH
    git("push", "origin", tip + ":" + ref)
    require(
        git("ls-remote", "--heads", "origin", ref).split()[0] == tip,
        "Verify remote ref",
    )
    print("Published", tip, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", metavar="EXPECTED_COMMIT")
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", GIT_TERMINAL_PROMPT="0", PYTHONPATH=str(Path.cwd())
    )
    if not args.watch:
        guard(git("rev-parse", "HEAD"))
        print(
            "Completion checks passed"
            if ready()
            else "Waiting for both completion markers"
        )
    else:
        require(
            __debug__ and not os.environ.get("PYTHONOPTIMIZE"),
            "Enable verification assertions",
        )
        guard(args.watch)
        with (A / "publication.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print("Waiting for both completion markers at", args.watch, flush=True)
            while not ready():
                time.sleep(300)
            publish(args.watch)
