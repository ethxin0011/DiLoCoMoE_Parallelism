"""Helper used by chain.py (stage_data) and a stand-alone GPU queue runner.
Each run auto-resumes from its newest checkpoint in the permanent store.

  python run_queue.py --store <mounted store> --phase pilot|main|olr [--shard 0 --num_shards 1] [--max_hours 0]

Exit codes: 0 = all runs of the phase are DONE; 3 = stopped early -> resubmit.
"""
import argparse
import json
import os
import shutil
import signal
import sys
import time

from grid import get_runs

STOP = {"flag": False}


def _on_signal(sig, frame):
    print(f"[signal {sig}] stop requested; checkpointing after the current inner step", flush=True)
    STOP["flag"] = True


def stage_data(src, dst):
    """Copy data from the store to fast local disk once per VM (data loading then never touches the network)."""
    os.makedirs(dst, exist_ok=True)
    for f in ("train.bin", "val.bin", "buckets.npy", "meta.json"):
        s, d = os.path.join(src, f), os.path.join(dst, f)
        if not os.path.exists(s):
            if f in ("train.bin", "val.bin"):
                raise FileNotFoundError(f"{s} missing - run data_prep.py on the CPU instance first")
            continue
        if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s):
            t = time.time()
            shutil.copyfile(s, d + ".tmp")
            os.replace(d + ".tmp", d)
            print(f"staged {f} ({os.path.getsize(d)/1e9:.2f} GB) in {time.time()-t:.0f}s", flush=True)
    return dst


def locked_by_other(run_dir, stale_min):
    p = os.path.join(run_dir, "heartbeat.json")
    if not os.path.exists(p):
        return False
    try:
        hb = json.load(open(p))
    except Exception:
        return False
    me = os.environ.get("AZUREML_RUN_ID", "local")
    return hb.get("owner") != me and (time.time() - hb.get("time", 0)) < stale_min * 60


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--phase", default="pilot")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_hours", type=float, default=0.0)
    ap.add_argument("--local", default=os.environ.get("TMPDIR", "/tmp") + "/moe_diloco_local")
    ap.add_argument("--stale_min", type=float, default=25.0)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)
    from diloco_trainer import Trainer
    from storage import Uploader

    data_dir = stage_data(os.path.join(args.store, "data"), os.path.join(args.local, "data"))
    deadline = time.time() + args.max_hours * 3600 if args.max_hours > 0 else None
    runs = [c for i, c in enumerate(get_runs(args.phase, args.store)) if i % args.num_shards == args.shard]
    up = Uploader()
    pending, waited = list(runs), 0
    while pending:
        deferred = []
        for cfg in pending:
            run_dir = os.path.join(args.store, "runs", cfg.name)
            if os.path.exists(os.path.join(run_dir, "DONE.json")):
                continue
            if locked_by_other(run_dir, args.stale_min):
                print(f"[skip-locked] {cfg.name}", flush=True)
                deferred.append(cfg)
                continue
            print(f"\n===== {cfg.name} =====", flush=True)
            tr = Trainer(cfg, run_dir, data_dir, local_dir=os.path.join(args.local, cfg.name),
                         stop_flag=STOP, deadline=deadline, uploader=up)
            status = tr.run()
            del tr
            torch.cuda.empty_cache()
            print(f"[{cfg.name}] -> {status}", flush=True)
            if status == "stopped":
                up.flush(timeout=600)
                sys.exit(3)
        pending = deferred
        if pending:
            if waited > 3600:
                print("runs still locked by another job; exiting", flush=True)
                up.flush(timeout=600)
                sys.exit(3)
            time.sleep(300)
            waited += 300
    up.flush()
    print("queue complete", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
