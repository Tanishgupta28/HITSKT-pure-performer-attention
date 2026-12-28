"""Measure the largest individual history in each eligible split before a width trial."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from ktbench.batching import collate_hitskt
from ktbench.metrics import masked_bce_loss
from scripts.tune_linear import (
    SessionStore,
    RollingSessionDataset,
    HiTSKTConfig,
    HiTSKT,
    profile,
    seed_everything,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["junyi", "ednet_kt1"])
    p.add_argument("width", type=int)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    store = SessionStore(a.root / a.dataset / "session_store")
    cfg = profile(a.dataset, dict(width=a.width, seed=42))
    seed_everything(42)
    settings = HiTSKTConfig(
        num_questions=store.metadata["num_questions"],
        num_skills=store.metadata["num_skills"],
        **{k: cfg[k] for k in ("heads", "width", "feedforward_width", "dropout")},
    )
    m = HiTSKT(settings).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=cfg["learning_rate"])
    result = dict(
        dataset=a.dataset,
        width=a.width,
        parameters=sum(x.numel() for x in m.parameters()),
        status="PASS",
        measurements=[],
    )
    started = time.monotonic()
    try:
        for split in ("train", "validation"):
            ds = RollingSessionDataset(store, split, history_sessions=15)
            ids = ds.targets
            count = np.minimum(store.session_number[ids] - 1, 15)
            sizes = np.zeros(len(ids), dtype=np.int64)
            for j in range(1, 16):
                mask = count >= j
                idx = ids[mask] - j
                sizes[mask] = np.maximum(
                    sizes[mask],
                    store.session_offsets[idx + 1] - store.session_offsets[idx] + 1,
                )
            largest = (sizes * count).argmax()
            longest = (
                store.session_offsets[ids + 1] - store.session_offsets[ids]
            ).argmax()
            for i in dict.fromkeys([largest, longest]):
                batch = collate_hitskt(
                    [ds[int(i)]],
                    num_questions=settings.num_questions,
                    num_skills=settings.num_skills,
                )
                slots = batch.history_question.numel()
                outer = slots * a.width * a.width // cfg["heads"] * 4
                row = dict(
                    split=split,
                    history_slots=slots,
                    target_slots=batch.target_question.numel(),
                    outer_product_bytes=outer,
                )
                result["measurements"].append(row)
                if 2 * outer > torch.cuda.get_device_properties(0).total_memory:
                    result["status"] = "INFEASIBLE"
                    row["reason"] = (
                        "einsum output and cumsum result exceed total VRAM together"
                    )
                    return
                opt.zero_grad(set_to_none=True)
                torch.cuda.reset_peak_memory_stats()
                batch = batch.to(torch.device("cuda"))
                m.train(split == "train")
                with torch.set_grad_enabled(m.training):
                    loss = masked_bce_loss(
                        m(batch), batch.target_labels, batch.target_metric_mask
                    )
                    if m.training:
                        loss.backward()
                        opt.step()
                    if not loss.isfinite():
                        raise FloatingPointError()
                row["allocated"] = torch.cuda.max_memory_allocated()
                row["reserved"] = torch.cuda.max_memory_reserved()
                del loss, batch
    except torch.cuda.OutOfMemoryError as e:
        result.update(status="OOM", error=str(e))
    finally:
        result.update(seconds=time.monotonic() - started)
        a.dest.write_text(json.dumps(result, indent=2))
        print(result["dataset"], result["width"], result["status"])


if __name__ == "__main__":
    main()
