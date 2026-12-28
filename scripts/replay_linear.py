"""Independent CUDA replay for the two rolling-session benchmarks."""

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from ktbench.config import seed_everything
from ktbench.data.session_store import SessionStore, RollingSessionDataset
from ktbench.models import HiTSKT
from scripts.train_hitskt import _run_epoch


class IndexedTargets(RollingSessionDataset):
    def __getitem__(self, index):
        example = super().__getitem__(index)
        start = int(self.store.session_offsets[self.targets[index]])
        return dataclasses.replace(example, event_start=start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["junyi", "ednet_kt1"])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--historical-loader",
        action="store_true",
        help="Use uninstrumented rolling dataset and original worker count",
    )
    args = p.parse_args()
    d = args.dataset
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    run = Path("experiments/hitskt") / d / "full"
    checkpoint = run / "best_model.pt"
    expected = json.loads(
        Path(
            "report_graphs/knowledge_state_heatmaps/reproducibility_manifest.json"
        ).read_text()
    )["datasets"][d]["checkpoint_sha256"]

    def digest():
        with checkpoint.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    before = digest()
    if before != expected or not (run / "_SUCCESS").exists():
        raise ValueError("Original checkpoint or run integrity failed")
    with (dest / "splits.log").open("x") as log:
        subprocess.run(
            [sys.executable, str(args.root / "verify_store.py"), d],
            stdout=log,
            check=True,
        )
    seed_everything()
    store = SessionStore(args.root / d / "session_store")
    cfg = json.loads((run / "config.json").read_text())
    workers = cfg["workers"] if args.historical_loader else 0
    dataset_cls = RollingSessionDataset if args.historical_loader else IndexedTargets
    ds = dataset_cls(store, "test", history_sessions=cfg["history_sessions"])
    if not args.historical_loader:
        ds.events = store.events_in_split(ds.split)
    ref = json.loads((run / "final_results.json").read_text())
    model = HiTSKT.from_checkpoint(checkpoint).cuda().eval()
    near = torch.zeros(3, device="cuda", dtype=torch.long)
    if args.historical_loader:

        def near_threshold(module, inputs, output):
            probs = torch.sigmoid(output.masked_select(inputs[0].target_metric_mask))
            for i, distance in enumerate((1e-6, 1e-5, 1e-4)):
                near[i] += ((probs - 0.5).abs() <= distance).sum()

        model.register_forward_hook(near_threshold)
    start = time.monotonic()
    metrics = _run_epoch(
        model,
        ds,
        device=torch.device("cuda"),
        epoch=ref["best_epoch"],
        optimizer=None,
        workers=workers,
        verify_target_coverage=not args.historical_loader,
    )
    delta = {k: v - ref["test"][k] for k, v in metrics.items()}
    after = digest()
    result = dict(
        dataset=d,
        before=before,
        workers=workers,
        within_1e6_1e5_1e4_of_threshold=(
            near.tolist() if args.historical_loader else None
        ),
        instrumented_ids=not args.historical_loader,
        after=after,
        metrics=metrics,
        delta=delta,
        verified=before == after and all(abs(x) <= 1e-6 for x in delta.values()),
        seconds=time.monotonic() - start,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    (dest / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)
    if not result["verified"]:
        raise ValueError("replay discrepancy")


if __name__ == "__main__":
    main()
