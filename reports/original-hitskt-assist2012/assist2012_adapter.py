"""Official HiTSKT on the project's verified ASSIST2012 session store."""

import csv, datetime, hashlib, io, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from ktbench.config import seed_everything
from ktbench.data.session_store import SessionStore
from ktbench.metrics import binary_metrics
from ktbench.training import (
    ValidationAUCEarlyStopping,
    capture_rng_state,
    restore_rng_state,
)
from model_layers import HiTSKT
import model_layers, attention_modules, mask_scr, sublayers

P = Path(os.environ["P"])
A = Path(os.environ["A"])
O = Path(__file__).resolve().parent
R = Path(os.environ["R"])
OUT = P / "reports/original-hitskt-assist2012"
SHA = "928441f33a2b67d6e8e49990f26faee1ebd7cf69"
splits = ("train", "validation", "test")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, val):
    temp = p.with_suffix(".tmp")
    temp.write_text(
        val
        if isinstance(val, str)
        else json.dumps(val, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(p)


def save(p, val):
    temp = p.with_suffix(".tmp")
    torch.save(val, temp)
    temp.replace(p)


def upstream():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(O), *args]).decode().strip()

    assert git("rev-parse", "HEAD") == SHA
    evidence = {}
    for mod in (model_layers, attention_modules, mask_scr, sublayers):
        p = Path(mod.__file__).resolve()
        assert p.parent == O and git("hash-object", p.name) == git(
            "rev-parse", "HEAD:" + p.name
        )
        evidence[p.name] = sha(p)
    return evidence


class Store:
    def __init__(self):
        s = self.s = SessionStore(R / "assist2012/session_store")
        expected = json.loads(
            (
                P
                / "report_graphs/ablation/evidence/assist2012/no_dropout/dataset_verification.json"
            ).read_text()
        )
        assert s.strict_timestamp_history and s.metadata["students"] == 19092
        for f, digest in expected["session_store_files_sha256"].items():
            assert sha(s.root / f) == digest
        self.expected = expected
        self.offset = s.session_offsets
        self.length = np.diff(self.offset)
        self.qno = np.empty(len(s.question), dtype=np.int32)
        # The feature is the ordinal occurrence of this problem for this learner.
        for lo, hi in zip(s.student_offsets[:-1], s.student_offsets[1:]):
            a, b = self.offset[lo], self.offset[hi]
            assert np.all(np.diff(s.timestamp_ms[a:b]) > 0)
            assert np.array_equal(s.session_number[lo:hi], np.arange(1, hi - lo + 1))
            assert np.all(s.session_student[lo:hi] == s.session_student[lo])
            assert np.all(np.diff(s.session_split[lo:hi].astype(int)) >= 0)
            q = s.question[a:b]
            order = np.argsort(q, kind="stable")
            sorted_q = q[order]
            first = np.r_[True, sorted_q[1:] != sorted_q[:-1]]
            i = np.arange(b - a)
            self.qno[a + order] = 1 + i - np.maximum.accumulate(np.where(first, i, 0))
        assert s.question.min() > 0 and s.skill.min() > 0
        self.maxima = np.array(
            [
                s.question.max(),
                s.skill.max(),
                2,
                self.qno.max(),
                s.session_student.max(),
            ],
            dtype=np.int32,
        )
        self.eos = self.maxima + 1
        self.empty = np.zeros((6, 64), dtype=np.int32)
        self.empty[[2, 5]] = 2
        self.end = (
            np.broadcast_to(np.r_[self.maxima + 2, 4][:, None], (6, 64))
            .copy()
            .astype(np.int32)
        )
        self.end[:5, -1] = self.eos
        self.end[5, -1] = 3

    def pack(self, sessions, starts, lengths):
        # Ordinary upstream layout: q, skill, correctness, attempt, student, shifted correctness.
        ids = starts[:, None] + np.arange(63)
        valid = np.arange(63)[None, :] < lengths[:, None]
        ids = np.where(valid, ids, starts[:, None])
        z = np.broadcast_to(self.empty, (len(starts), 6, 64)).copy()
        for k, data in enumerate(
            [self.s.question, self.s.skill, self.s.correct, self.qno]
        ):
            z[:, k, :63] = np.where(valid, data[ids], 2 if k == 2 else 0)
        z[:, 4, :63] = np.where(valid, self.s.session_student[sessions, None], 0)
        z[:, :5, -1] = self.eos
        z[:, 5, 0] = 5
        z[:, 5, 1:] = z[:, 2, :63]
        assert np.array_equal(z[:, 5, 1:], z[:, 2, :63])
        assert np.array_equal(z[:, 0, :63] != 0, valid)
        return z

    def histories(self, device, until):
        # Index 0 represents a fully padded session. Slot 16 is the session EOS.
        n = len(self.length)
        cache = torch.empty((n + 2, 6, 64), dtype=torch.int32, device=device)
        cache[0] = torch.from_numpy(self.empty)
        cache[-1] = torch.from_numpy(self.end)
        possible = np.flatnonzero(self.s.session_split <= until)
        for j in range(0, len(possible), 4096):
            ids = possible[j : j + 4096]
            lengths = np.minimum(63, self.length[ids])
            z = self.pack(ids, self.offset[ids + 1] - lengths, lengths)
            cache[torch.as_tensor(ids + 1, device=device)] = torch.as_tensor(
                z, device=device
            )
        return cache


class View:
    def __init__(self, store, split, device):
        self.split = split
        s = store.s
        sessions = np.flatnonzero(s.session_split == split)
        lengths = store.length[sessions]
        # Initial prefix scores all valid actions. Each overflow window scores only its last action.
        counts = 1 + np.maximum(0, lengths - 63)
        owner = np.repeat(sessions, counts)
        step = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
        start = store.offset[owner] + step
        size = np.minimum(63, store.length[owner])
        hsize = np.minimum(15, s.session_number[owner].astype(np.int64) - 1)
        slots = owner[:, None] - hsize[:, None] + np.arange(15)
        real = slots < owner[:, None]
        src = slots[real]
        dest = np.broadcast_to(owner[:, None], real.shape)[real]
        assert np.all(src >= 0) and np.all(src < dest)
        assert np.array_equal(s.session_student[src], s.session_student[dest])
        assert np.all(s.session_split[src] <= split)
        assert np.all(
            s.timestamp_ms[store.offset[src + 1] - 1]
            < s.timestamp_ms[store.offset[dest]]
        )
        idx = np.column_stack(
            [np.where(real, slots + 1, 0), np.full(len(owner), len(store.length) + 1)]
        )
        self.hist = torch.as_tensor(idx, device=device)
        target = torch.empty((len(owner), 6, 64), device=device, dtype=torch.int32)
        event_ids = np.full((len(owner), 64), -1, dtype=np.int32)
        for j in range(0, len(owner), 4096):
            b = slice(j, j + 4096)
            z = store.pack(owner[b], start[b], size[b])
            valid = (z[:, 2] != 2) & (z[:, 2] != 3)
            valid &= (step[b, None] == 0) | (np.arange(64)[None, :] == 62)
            ids = (start[b, None] + np.arange(64))[valid]
            event_ids[b][valid] = ids
            assert np.array_equal(z[:, 2][valid], s.correct[ids])
            assert np.array_equal(z[:, 0][valid], s.question[ids])
            assert np.array_equal(z[:, 1][valid], s.skill[ids])
            assert np.array_equal(z[:, 3][valid], store.qno[ids])
            target[b] = torch.as_tensor(z, device=device)
        self.target = target
        ordered = event_ids[event_ids >= 0]
        exp = store.expected["splits"][splits[split]]
        digest = hashlib.sha256(ordered.astype("<i8").tobytes()).hexdigest()
        assert np.array_equal(ordered, s.events_in_split(split))
        assert (
            digest == exp["ordered_event_id_sha256"] and len(ordered) == exp["targets"]
        )
        self.ids = torch.as_tensor(event_ids, device=device)
        self.n = len(ordered)
        self.audit = dict(
            sessions=len(sessions),
            windows=len(owner),
            targets=self.n,
            long_sessions=int((lengths > 63).sum()),
            overflow_targets=int((lengths - 63).clip(min=0).sum()),
            ordered_ids_sha256=digest,
            first_sessions=int((s.session_number[sessions] == 1).sum()),
        )

    def batch(self, cache, idx):
        return (
            torch.cat([cache[self.hist[idx]], self.target[idx, None]], dim=1).long(),
            self.ids[idx] >= 0,
        )


def build(p, store):
    return HiTSKT(
        embedding_size=p.embedding_size,
        d_model=p.embedding_size,
        d_inner=p.d_inner,
        n_layers=p.n_layers,
        n_head=p.n_head,
        d_k=p.d_k,
        d_v=p.d_v,
        dropout=p.dropout,
        action_position=p.action_size,
        session_position=p.session_size,
        n_type_correctness=6,
        n_type_problem=int(store.maxima[0]) + 3,
        n_type_skill=int(store.maxima[1]) + 3,
        n_type_qno=int(store.maxima[3]) + 3,
        session_head=p.n_head,
        session_layer=p.n_layers,
    )


def forward(model, x, store):
    return model(x, 16, 2, 0, int(store.eos[1]))


@torch.no_grad()
def verify(model, store, view, cache):
    model.eval()
    idx = int(
        torch.where(
            (view.target[:, 2, 40] < 2)
            & (view.hist[:, 0] > 0)
            & (view.hist[:, 14] == 0)
        )[0][0]
    )
    x, mask = view.batch(cache, torch.tensor([idx]))
    assert mask[0, :40].all()
    trace = {}

    def hook(name):
        def collect(module, args, out):
            trace[name] = out[1]

        return collect

    handles = [
        m.register_forward_hook(hook(k))
        for k, m in model.named_modules()
        if isinstance(m, attention_modules.MultiHeadAttention)
    ]
    base = forward(model, x, store)
    for h in handles:
        h.remove()
    assert len(trace) == 4 and torch.isfinite(base).all()
    for k, v in trace.items():
        if k.startswith("actionEncoder"):
            # Fully padded session queries are discarded by the session encoder.
            real = x[:, :16, 2, 0] != 2
            blocked = (x[:, :16, 2] == 2) & real[:, :, None]
            assert not v.masked_select(blocked[:, :, None, None, :]).any()
        else:
            assert not torch.triu(v, diagonal=1).any()
            if k.startswith("sessionEncoder"):
                blocked = x[:, :16, 2, 0] == 2
                assert not v.masked_select(blocked[:, None, None, :]).any()
            if k.startswith("my_decoder"):
                blocked = (x[:, 16, 1] == 0) | (x[:, 16, 1] == int(store.eos[1]))
                assert not v.masked_select(blocked[:, None, None, :]).any()
    y = x.clone()
    y[:, 16, 2, :] = 1
    assert torch.equal(base, forward(model, y, store))
    y = x.clone()
    y[:, 16, 2, 12:40] = 1 - y[:, 16, 2, 12:40]
    y[:, 16, 5, 13:41] = y[:, 16, 2, 12:40]
    y[:, 16, 0, 13:41] = 1
    y[:, 16, 1, 13:41] = 1
    changed = forward(model, y, store)
    assert torch.equal(base[:, :13], changed[:, :13]) and not torch.equal(
        base[:, 13:40], changed[:, 13:40]
    )
    y = x.clone()
    pad = x[:, :16, 2] == 2
    y[:, :16, 0][pad] = 1
    assert torch.equal(base, forward(model, y, store))
    return dict(
        attention_modules=list(trace),
        masked_keys=True,
        shifted_prefix_invariance=True,
        current_label_invariance=True,
        padding_invariance=True,
        strict_timestamps=True,
    )


def epoch_loop(view, model, store, cache, p, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    device = cache.device
    n = len(view.target)
    order = (
        torch.randperm(n, generator=torch.Generator().manual_seed(p.seed + epoch))
        if training
        else torch.arange(n)
    )
    assert torch.equal(order.sort().values, torch.arange(n))
    order = order.to(device)
    scores, labels = [], []
    total = torch.zeros((), device=device, dtype=torch.float64)
    for j in range(0, n, p.batch_size):
        x, mask = view.batch(cache, order[j : j + p.batch_size])
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = forward(model, x, store)[mask]
            truth = x[:, 16, 2][mask].float()
            bce = torch.nn.functional.binary_cross_entropy(pred, truth, reduction="sum")
            if training:
                bce.backward()
                optimizer.step()
        scores.append(pred.detach())
        labels.append(truth.byte())
        total += bce.detach()
        if j % (500 * p.batch_size) == 0:
            print(now(), epoch, splits[view.split], j, n, float(total), flush=True)
    scores = torch.cat(scores).cpu()
    labels = torch.cat(labels).cpu()
    assert len(scores) == len(labels) == view.n and torch.isfinite(scores).all()
    return binary_metrics(scores, labels, loss=total.item() / view.n)


def logs(rows):
    values = [
        dict(epoch=r["epoch"], split=split, **r[split], epoch_seconds=r["seconds"])
        for r in rows
        for split in ["train", "validation"]
    ]
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(values[0]))
    w.writeheader()
    w.writerows(values)
    write(OUT / "metrics.csv", stream.getvalue())
    write(OUT / "epochs.json", rows)


def run(p):
    assert (
        p.epoch_num,
        p.batch_size,
        p.session_size,
        p.action_size,
        p.embedding_size,
        p.learning_rate,
        p.d_inner,
        p.n_layers,
        p.n_head,
        p.d_k,
        p.d_v,
        p.dropout,
        p.seed,
    ) == (100, 64, 16, 64, 256, 5e-5, 2048, 1, 4, 64, 64, 0.1, 42)
    modules = upstream()
    seed_everything(p.seed)
    store = Store()
    device = torch.device("cpu" if p.verify_only else "cuda")
    m = build(p, store)
    count = sum(q.numel() for q in m.parameters() if q.requires_grad)
    cfg = dict(
        arguments={k: v for k, v in vars(p).items() if k != "verify_only"},
        commit=SHA,
        official_files=modules,
        parameters=count,
        maxima=store.maxima.tolist(),
        python=platform.python_version(),
        pytorch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        metadata=sha(store.s.root / "metadata.json"),
    )
    if p.verify_only:
        train = View(store, 0, device)
        cache = store.histories(device, 0)
        checks = verify(m, store, train, cache)
        val = View(store, 1, device)
        evidence = dict(
            config=cfg, checks=checks, train=train.audit, validation=val.audit
        )
        print(json.dumps(evidence, indent=2), flush=True)
        write(OUT / "preflight.json", evidence)
        return
    if (OUT / "final_results.json").exists():
        raise RuntimeError("Completed run exists")
    assert json.loads((OUT / "preflight.json").read_text())["config"] == cfg
    write(OUT / "config.json", cfg)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    m.to(device)
    opt = torch.optim.Adam(
        m.parameters(), lr=p.learning_rate, betas=(0.9, 0.999), eps=1e-8
    )
    cache = store.histories(device, 1)
    train, val = [View(store, i, device) for i in (0, 1)]
    stop = ValidationAUCEarlyStopping()
    rows = []
    last = A / "last.pt"
    best = A / "best.pt"
    prior = 0
    if last.exists():
        data = torch.load(last, map_location="cpu", weights_only=True)
        assert data["config"] == cfg
        m.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        rows = data["rows"]
        prior = data["seconds"]
        for r in rows:
            stop.step(r["epoch"], r["validation"]["roc_auc"])
        restore_rng_state(data["rng"])
        if stop.best_epoch == len(rows):
            save(
                best,
                dict(
                    config=cfg,
                    model=m.state_dict(),
                    epoch=stop.best_epoch,
                    validation_auc=stop.best_validation_auc,
                ),
            )
        del data
        logs(rows)
    for epoch in range(len(rows) + 1, p.epoch_num + 1):
        if stop.should_stop:
            break
        if shutil.disk_usage(A).free < 8 * 2**30:
            raise OSError("Insufficient checkpoint space")
        t = time.monotonic()
        metrics = epoch_loop(train, m, store, cache, p, epoch, opt)
        v = epoch_loop(val, m, store, cache, p, epoch)
        decision = stop.step(epoch, v["roc_auc"])
        row = dict(
            epoch=epoch,
            train=metrics,
            validation=v,
            seconds=time.monotonic() - t,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
        rows.append(row)
        save(
            last,
            dict(
                config=cfg,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                rng=capture_rng_state(),
                rows=rows,
                seconds=prior + time.monotonic() - started,
            ),
        )
        if decision.improved:
            save(
                best,
                dict(
                    config=cfg,
                    model=m.state_dict(),
                    epoch=epoch,
                    validation_auc=stop.best_validation_auc,
                ),
            )
        logs(rows)
        print(now(), json.dumps(row), flush=True)
    elapsed = prior + time.monotonic() - started
    peak = max(r["peak_allocated"] for r in rows)
    reserved = max(r["peak_reserved"] for r in rows)
    del train, val, cache, opt
    data = torch.load(best, map_location="cpu", weights_only=True)
    assert (
        data["config"] == cfg
        and data["epoch"] == stop.best_epoch
        and data["validation_auc"] == stop.best_validation_auc
    )
    m.load_state_dict(data["model"], strict=True)
    del data
    lock = dict(
        config=cfg,
        best_epoch=stop.best_epoch,
        best_validation_auc=stop.best_validation_auc,
        checkpoint=str(best),
        sha256=sha(best),
    )
    if (OUT / "locked.json").exists():
        assert json.loads((OUT / "locked.json").read_text()) == lock
    else:
        write(OUT / "locked.json", lock)
    print(now(), "Locked", stop.best_epoch, stop.best_validation_auc, flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cache = store.histories(device, 2)
    test = View(store, 2, device)
    t = time.monotonic()
    scores = epoch_loop(test, m, store, cache, p, stop.best_epoch)
    assert sha(best) == lock["sha256"]
    result = dict(
        model="Original HiTSKT",
        dataset="assist2012",
        seed=p.seed,
        epochs_completed=len(rows),
        best_epoch=stop.best_epoch,
        best_validation_auc=stop.best_validation_auc,
        trainable_parameters=count,
        training_seconds=elapsed,
        epoch_seconds=sum(r["seconds"] for r in rows),
        gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=peak,
        peak_reserved_bytes=reserved,
        test_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        test_seconds=time.monotonic() - t,
        test=scores,
        test_coverage=test.audit,
        finished=now(),
        checkpoint_sha256=lock["sha256"],
    )
    write(OUT / "final_results.json", result)
    print(json.dumps(result, indent=2), flush=True)
