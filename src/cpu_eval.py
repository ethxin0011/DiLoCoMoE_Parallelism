"""Evaluation of everything the trainer saved (idempotent + resumable; results go to the store).

Runs on the GPU node inside the chain (device=cuda, after every finished run) or manually on any CPU machine.
For every run:
  * snapshots/step_*.pt   -> val loss on 2,048 held-out sequences (~1M tokens); FINAL snapshot on 8,192 (~4.2M tokens)
                             + routing stats of the final model on 256 sequences
  * captures/step_*_{pre,post}.npz -> router agreement / JS / MaxVio / specialization per sync point
Writes <run>/eval_cpu.jsonl and <run>/routing_cpu.jsonl.

  python cpu_eval.py --store <STORE> [--device cpu|cuda] [--procs 4] [--threads_per_proc 11]
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import get_context

import numpy as np

EVAL_SEQS, FINAL_SEQS, FINAL_ROUTE_SEQS = 2048, 8192, 256


def _done_keys(path, key):
    s = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                s.add(json.loads(line)[key])
            except Exception:
                pass
    return s


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def eval_snapshot(args):
    """args = (snap_path, data_dir, threads[, device])"""
    snap_path, data_dir, threads = args[:3]
    device = args[3] if len(args) > 3 else "cpu"
    import torch
    if device == "cpu":
        torch.set_num_threads(threads)
    from config import RunCfg
    from data import fixed_sequences, load_buckets
    from model import LM, amp_ctx
    import metrics as M
    t0 = time.time()
    st = torch.load(snap_path, map_location="cpu", weights_only=False)
    cfg = RunCfg.from_dict(st["cfg"])
    model = LM(cfg.model)
    model.load_state_dict({k: v.float() for k, v in st["state_dict"].items()})
    model.to(device).eval()
    use_amp = device == "cuda"
    n = FINAL_SEQS if st["final"] else EVAL_SEQS
    xy = fixed_sequences(os.path.join(data_dir, "val.bin"), cfg.model.seq_len, n, 0.0, 0.8)
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, n, 16):
            b = xy[i:i + 16].to(device)
            with amp_ctx(device, use_amp):
                tot += model.loss(b[:, :-1], b[:, 1:]).item() * b.shape[0]
            cnt += b.shape[0]
    rec = {"snapshot": os.path.basename(snap_path), "step": st["step"], "final": st["final"],
           "val_loss": tot / cnt, "val_seqs": n, "device": device, "sec": round(time.time() - t0)}
    if st["final"] and cfg.model.arch == "moe":
        buckets, nb = load_buckets(data_dir, cfg.model.vocab_size)
        xr = fixed_sequences(os.path.join(data_dir, "val.bin"), cfg.model.seq_len, FINAL_ROUTE_SEQS, 0.0, 0.8)
        model.set_capture(True)
        tops = []
        with torch.no_grad():
            for i in range(0, FINAL_ROUTE_SEQS, 16):
                with amp_ctx(device, use_amp):
                    model(xr[i:i + 16, :-1].to(device))
                tops.append(np.stack([l.cap[0].numpy() for l in model.moe_layers()]))
        model.set_capture(False)
        t = np.concatenate(tops, 1)
        mv, mi = M.layer_stats(t, buckets.numpy()[xr[:, :-1].reshape(-1).numpy()], cfg.model.n_experts, nb)
        rec.update(final_maxvio=float(np.mean(mv)), final_mi=float(np.mean(mi)), final_maxvio_layers=mv,
                   final_mi_layers=mi)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return os.path.dirname(os.path.dirname(snap_path)), rec


def routing_for_run(run_dir, data_dir):
    from config import RunCfg
    from data import fixed_sequences, load_buckets
    import metrics as M
    cfg = RunCfg.from_dict(json.load(open(os.path.join(run_dir, "run_config.json"))))
    if cfg.model.arch != "moe":
        return 0
    out = os.path.join(run_dir, "routing_cpu.jsonl")
    done = _done_keys(out, "step")
    buckets, nb = load_buckets(data_dir, cfg.model.vocab_size)
    probe = fixed_sequences(os.path.join(data_dir, "val.bin"), cfg.model.seq_len, cfg.probe_seqs, 0.9, 1.0)
    btok = buckets.numpy()[probe[:, :-1].reshape(-1).numpy()]
    E, n = cfg.model.n_experts, 0
    for post in sorted(glob.glob(os.path.join(run_dir, "captures", "step_*_post.npz"))):
        step = int(os.path.basename(post)[5:11])
        if step in done:
            continue
        rec = {"step": step}
        pre_p = post.replace("_post.npz", "_pre.npz")
        wt = None
        if os.path.exists(pre_p):
            with np.load(pre_p) as c:
                r, wt = M.pre_merge(c, btok, E, nb)
                rec.update(r)
                rec["probe_loss_workers_pre"] = float(c["losses"].mean())
        with np.load(post) as c:
            rec.update(M.post_merge(c, btok, E, nb, wt))
            rec["probe_loss_post"] = float(c["loss"][0])
        if "probe_loss_workers_pre" in rec:
            rec["merge_gap"] = rec["probe_loss_post"] - rec["probe_loss_workers_pre"]
        _append(out, rec)
        n += 1
    return n


def pending_snapshots(run_dirs, only_done=False):
    todo = []
    for r in run_dirs:
        done = _done_keys(os.path.join(r, "eval_cpu.jsonl"), "snapshot")
        if only_done and not os.path.exists(os.path.join(r, "DONE.json")):
            continue
        for s in sorted(glob.glob(os.path.join(r, "snapshots", "step_*.pt"))):
            if os.path.basename(s) not in done:
                todo.append(s)
    return todo


def evaluate(store, data_dir=None, device="cpu", procs=4, threads_per_proc=11, run_dirs=None, only_done=False,
             log=print):
    data_dir = data_dir or os.path.join(store, "data")
    run_dirs = run_dirs or [r for r in sorted(glob.glob(os.path.join(store, "runs", "*")))
                            if os.path.exists(os.path.join(r, "run_config.json"))]
    nr = sum(routing_for_run(r, data_dir) for r in run_dirs)
    todo = pending_snapshots(run_dirs, only_done)
    log(f"[eval] routing points processed: {nr}; snapshots to score: {len(todo)} on {device}")
    if not todo:
        return 0
    if device == "cuda" or procs <= 1:
        for s in todo:
            run_dir, rec = eval_snapshot((s, data_dir, threads_per_proc, device))
            _append(os.path.join(run_dir, "eval_cpu.jsonl"), rec)
            log(f"[eval] {os.path.basename(run_dir)} {rec['snapshot']} val={rec['val_loss']:.4f} ({rec['sec']}s)")
    else:
        with get_context("spawn").Pool(procs) as pool:
            for run_dir, rec in pool.imap_unordered(eval_snapshot, [(s, data_dir, threads_per_proc, device)
                                                                    for s in todo]):
                _append(os.path.join(run_dir, "eval_cpu.jsonl"), rec)
                log(f"[eval] {os.path.basename(run_dir)} {rec['snapshot']} val={rec['val_loss']:.4f} ({rec['sec']}s)")
    return len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads_per_proc", type=int, default=max(1, ((os.cpu_count() or 8) - 4) // 4))
    ap.add_argument("--only_final", action="store_true")
    a = ap.parse_args()
    evaluate(a.store, device=a.device, procs=a.procs, threads_per_proc=a.threads_per_proc, only_done=a.only_final)


if __name__ == "__main__":
    main()
