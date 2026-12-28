"""Exercise HiTSKT with Causal Linear Attention on actual ASSIST2012 batches."""

import argparse
import json
import time
from pathlib import Path
import torch
from ktbench.batching import (
    LengthBucketTokenBatchSampler,
    padded_token_cost,
    collate_hitskt,
)
from ktbench.metrics import masked_bce_loss
from scripts.tune_linear import (
    AlgebraSessionTargets,
    SessionStore,
    seed_everything,
    profile,
    HiTSKT,
    HiTSKTConfig,
    GRID,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("store", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    store = SessionStore(a.store)
    ds = AlgebraSessionTargets(store, "train", history_sessions=15)
    if not a.execute:
        shapes = [ds.shape(i) for i in range(len(ds))]
        plan = {}
        for cap in GRID["maximum_batch_size"]:
            sampler = LengthBucketTokenBatchSampler(
                shapes, token_budget=32768, max_batch_size=cap, bucket_size=512, seed=42
            )
            sampler.set_epoch(1)
            batches = list(sampler)

            def cost(batch):
                return padded_token_cost([shapes[j] for j in batch])

            worst = max(batches, key=cost)
            plan[cap] = dict(
                count=len(batches),
                average=len(ds) / len(batches),
                maximum=max(map(len, batches)),
                max_cost=cost(worst),
                samples=[max(batches, key=len), worst],
            )
        with a.plan.open("x") as f:
            json.dump(plan, f)
        return
    for cap, item in json.loads(a.plan.read_text()).items():
        for width in (GRID["width"] if cap == "64" else [256]):
            seed_everything(42)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            cfg = profile("assist2012", dict(width=width, seed=42))
            m = (
                HiTSKT(
                    HiTSKTConfig(
                        num_questions=store.metadata["num_questions"],
                        num_skills=store.metadata["num_skills"],
                        width=width,
                        heads=cfg["heads"],
                        feedforward_width=cfg["feedforward_width"],
                        dropout=cfg["dropout"],
                    )
                )
                .cuda()
                .train()
            )
            opt = torch.optim.Adam(m.parameters(), lr=cfg["learning_rate"])
            started = time.monotonic()
            for ids in item["samples"]:
                batch = collate_hitskt(
                    [ds[i] for i in ids],
                    num_questions=m.config.num_questions,
                    num_skills=m.config.num_skills,
                ).to(torch.device("cuda"))
                opt.zero_grad(set_to_none=True)
                loss = masked_bce_loss(
                    m(batch), batch.target_labels, batch.target_metric_mask
                )
                loss.backward()
                opt.step()
                if not loss.isfinite():
                    raise FloatingPointError()
                del loss, batch
            print(
                json.dumps(
                    dict(
                        width=width,
                        cap=int(cap),
                        allocated=torch.cuda.max_memory_allocated(),
                        reserved=torch.cuda.max_memory_reserved(),
                        seconds=time.monotonic() - started,
                    )
                ),
                flush=True,
            )
            del opt, m


if __name__ == "__main__":
    main()
