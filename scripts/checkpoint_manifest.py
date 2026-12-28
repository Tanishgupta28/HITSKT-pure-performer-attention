"""Hash stable research checkpoints, omitting ongoing runs and symlinks."""

import csv, hashlib, json
from pathlib import Path

root = Path("/workspace/hitskt-recovery")
dest = Path("reports/research-release/checkpoints.csv")
rows = []
for path in sorted(root.rglob("*.pt")):
    if path.is_symlink() or path.resolve() != path:
        continue
    result = path.parent / "result.json"
    state = json.loads(result.read_text())["status"] if result.exists() else "archived"
    if state == "RUNNING" and "cla-joint-resumed" in path.parts:
        continue
    if "original-assist2012" in path.parts:
        if not Path("reports/original-hitskt-assist2012/final_results.json").exists():
            continue
        state = "COMPLETE"
    if state == "RUNNING":
        state = "interrupted snapshot"
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if before.st_mtime_ns != path.stat().st_mtime_ns:
        raise RuntimeError(f"Checkpoint changed while reading {path.name}")
    rows.append((str(path), before.st_size, digest, state))
with dest.with_suffix(".tmp").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["path", "bytes", "sha256", "state"])
    w.writerows(rows)
dest.with_suffix(".tmp").replace(dest)
print(len(rows), sum(r[1] for r in rows))
