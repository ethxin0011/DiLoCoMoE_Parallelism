"""CPU smoke test (~3-6 min). Run BEFORE any GPU spend; must end with 'SMOKE TEST PASSED'.

Covers: sync / diloco / router_fast / expert_slow / token merge / aux-free bias avg+local / dense; micro-batching;
checkpoint every inner step + pruning; stop mid-chunk and resume == uninterrupted run (bitwise on final weights);
fallback to the previous checkpoint when the newest is corrupt; evaluation + analysis on the outputs.

  python smoke_test.py --out <STORE>/smoke
"""
import argparse
import glob
import os
import shutil

import numpy as np
import torch

from config import RunCfg, ModelCfg


def tiny(name, arch="moe", balance="aux", mode="diloco", sched="all", merge="uniform", bias_merge="avg", K=2,
         ckpt_minutes=15.0):
    m = ModelCfg(vocab_size=512, seq_len=64, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, arch=arch,
                 balance=balance if arch == "moe" else "none", n_experts=4, top_k=2, d_ff_expert=128)
    return RunCfg(name=name, preset="tiny", model=m, mode=mode, K=K, H=8, sched=sched, expert_merge=merge,
                  bias_merge=bias_merge, total_steps=32, batch_seqs=4, micro_bsz=2, warmup=4, probe_seqs=4,
                  metrics_every_min=8, snapshot_every_min=16, amp=False, lr=3e-3,
                  ckpt_minutes=ckpt_minutes).validate()


def make_data(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    for f, n in (("train.bin", 400_000), ("val.bin", 60_000)):
        (rng.zipf(1.3, n) % 512).astype(np.uint16).tofile(os.path.join(d, f))
    np.save(os.path.join(d, "buckets.npy"), (np.arange(512) % 32).astype(np.int16))


def final_sd(run_dir):
    p = sorted(glob.glob(os.path.join(run_dir, "snapshots", "step_*.pt")))[-1]
    return torch.load(p, map_location="cpu", weights_only=False)["state_dict"]


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    from diloco_trainer import Trainer
    from storage import Uploader

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    data = os.path.join(args.out, "data")
    make_data(data)
    runs, local = os.path.join(args.out, "runs"), os.path.join(args.out, "_local")
    up = Uploader()

    def T(c, **kw):
        return Trainer(c, os.path.join(runs, c.name), data, device="cpu", local_dir=os.path.join(local, c.name),
                       uploader=up, **kw)

    ok = True
    cases = [tiny("moe-aux_sync", mode="sync"), tiny("dense_sync", arch="dense", mode="sync"),
             tiny("moe-aux_all"), tiny("moe-aux_router_fast", sched="router_fast"),
             tiny("moe-aux_expert_slow", sched="expert_slow"), tiny("moe-aux_token", merge="token"),
             tiny("moe-free-avg", balance="free"), tiny("moe-free-local_rf", balance="free", bias_merge="local",
                                                         sched="router_fast"),
             tiny("dense_all", arch="dense")]
    for c in cases:
        st = T(c).run()
        print(f"{c.name:28s} {st}")
        ok &= st == "done"

    # resume determinism: stop in the MIDDLE of a worker chunk, checkpoint every step, resume, compare bitwise
    ref = tiny("resume_ref", sched="router_fast", merge="token", balance="free", bias_merge="local")
    T(ref).run()
    c = tiny("resume_test", sched="router_fast", merge="token", balance="free", bias_merge="local", ckpt_minutes=0.0)
    flag = {"flag": False}
    tr = T(c, stop_flag=flag)
    orig, calls = tr._inner_step, {"n": 0}

    def wrapped(k, s):
        calls["n"] += 1
        if calls["n"] == 11:                 # 3rd round, worker 1, middle of its chunk
            flag["flag"] = True
        return orig(k, s)
    tr._inner_step = wrapped
    s1 = tr.run()
    up.flush()
    n_ckpt = len(glob.glob(os.path.join(runs, c.name, "ckpt", "ckpt_*.pt")))
    s2 = T(c).run()
    up.flush()
    r1 = same(final_sd(os.path.join(runs, "resume_ref")), final_sd(os.path.join(runs, "resume_test")))
    print(f"mid-chunk resume: {s1} -> {s2}; ckpts kept={n_ckpt} (expect 2) -> {'PASS' if r1 else 'FAIL'}")
    ok &= r1 and n_ckpt == 2

    # corrupt newest checkpoint -> must fall back to previous one and still match the reference
    c2 = tiny("fallback_test", ckpt_minutes=0.0)
    ref2 = tiny("fallback_ref")
    T(ref2).run()
    T(c2, stop_after_steps=16).run()
    up.flush()
    newest = sorted(glob.glob(os.path.join(runs, c2.name, "ckpt", "ckpt_*.pt")))[-1]
    with open(newest, "r+b") as f:
        f.truncate(100)
    s3 = T(c2).run()
    up.flush()
    r2 = same(final_sd(os.path.join(runs, "fallback_ref")), final_sd(os.path.join(runs, "fallback_test")))
    print(f"corrupt-checkpoint fallback: {s3} -> {'PASS' if r2 else 'FAIL'}")
    ok &= r2

    # evaluation + analysis
    import cpu_eval
    for rd in sorted(glob.glob(os.path.join(runs, "*"))):
        cpu_eval.routing_for_run(rd, data)
        for s in sorted(glob.glob(os.path.join(rd, "snapshots", "step_*.pt"))):
            run_dir, rec = cpu_eval.eval_snapshot((s, data, 8))
            cpu_eval._append(os.path.join(run_dir, "eval_cpu.jsonl"), rec)
    n_route = sum(1 for _ in open(os.path.join(runs, "moe-aux_all", "routing_cpu.jsonl")))
    print(f"cpu_eval OK ({n_route} routing points for moe-aux_all)")
    import analyze
    df = analyze.run_analysis(args.out, quiet=True)
    print("analysis OK:", len(df), "runs ->", os.path.join(args.out, "analysis"))
    ok &= n_route == 4 and df["final_val"].notna().all()
    print("\nSMOKE TEST", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
