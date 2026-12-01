"""Permanent-store helpers for preemptible GPU jobs.

CheckpointManager
  * save(): torch.save to fast LOCAL disk (blocking, short), then a background thread copies it to the permanent
    store (<run>/ckpt/ckpt_<seq>.pt) and atomically updates <run>/ckpt/latest.json. Training continues during upload.
  * Keeps the newest 2 checkpoints in the store; a torn/partial file is never referenced by latest.json.
  * load_latest(): verifies size and loadability, falls back to the previous checkpoint if the newest is broken.
Uploader
  * generic background copier (snapshots, routing captures) with atomic rename on the store.
"""
import glob
import json
import os
import queue
import shutil
import threading
import time

import torch


def atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def copy_atomic(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class Uploader:
    def __init__(self):
        self.q = queue.Queue()
        self.err = None
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                fn, args = item
                fn(*args)
            except Exception as e:  # keep training; surface on flush
                self.err = e
                print(f"[uploader] error: {e}", flush=True)
            finally:
                self.q.task_done()

    def put_copy(self, src, dst, delete_src=True):
        def _job(s, d, rm):
            copy_atomic(s, d)
            if rm:
                os.remove(s)
        self.q.put((_job, (src, dst, delete_src)))

    def put_fn(self, fn, *args):
        self.q.put((fn, args))

    def flush(self, timeout=None):
        t0 = time.time()
        while self.q.unfinished_tasks:
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(0.5)
        return True


class CheckpointManager:
    def __init__(self, run_dir, local_dir, uploader: Uploader):
        self.ckpt_dir = os.path.join(run_dir, "ckpt")
        self.local_dir = local_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(local_dir, exist_ok=True)
        self.up = uploader
        self.pending = threading.Event()
        self.pending.set()               # set = no upload in flight
        self.latest_p = os.path.join(self.ckpt_dir, "latest.json")
        self.seq = self._max_seq() + 1

    def _max_seq(self):
        seqs = [int(os.path.basename(p)[5:-3]) for p in glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt"))]
        return max(seqs) if seqs else -1

    def save(self, state, info, wait_upload_s=600):
        # never hold more than one local checkpoint; wait for the previous upload first
        if not self.pending.wait(timeout=wait_upload_s):
            print("[ckpt] previous upload still running; skipping this checkpoint", flush=True)
            return False
        t0 = time.time()
        local = os.path.join(self.local_dir, f"ckpt_{self.seq:06d}.pt")
        torch.save(state, local)
        size = os.path.getsize(local)
        name = os.path.basename(local)
        seq = self.seq
        self.seq += 1
        self.pending.clear()
        print(f"[ckpt] local save {size/1e9:.2f} GB in {time.time()-t0:.0f}s; uploading", flush=True)

        def _upload():
            try:
                t1 = time.time()
                copy_atomic(local, os.path.join(self.ckpt_dir, name))
                atomic_json(self.latest_p, {"file": name, "seq": seq, "bytes": size, "time": time.time(), **info})
                os.remove(local)
                keep = sorted(glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")))[-2:]
                for p in glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")):
                    if p not in keep:
                        os.remove(p)
                print(f"[ckpt] uploaded {name} in {time.time()-t1:.0f}s", flush=True)
            finally:
                self.pending.set()
        self.up.put_fn(_upload)
        return True

    def wait(self, timeout=None):
        return self.pending.wait(timeout=timeout)

    def candidates(self):
        files = sorted(glob.glob(os.path.join(self.ckpt_dir, "ckpt_*.pt")), reverse=True)
        meta = None
        if os.path.exists(self.latest_p):
            try:
                meta = json.load(open(self.latest_p))
            except Exception:
                meta = None
        return files, meta   # newest first; every ckpt_*.pt is complete (written as .part then renamed)

    def load_latest(self):
        files, meta = self.candidates()
        for f in files:
            if not os.path.exists(f):
                continue
            if meta and os.path.basename(f) == meta.get("file") and os.path.getsize(f) != meta.get("bytes"):
                print(f"[ckpt] size mismatch for {f}; trying older", flush=True)
                continue
            try:
                st = torch.load(f, map_location="cpu", weights_only=False)
                print(f"[ckpt] resumed from {os.path.basename(f)}", flush=True)
                return st
            except Exception as e:
                print(f"[ckpt] could not load {f}: {e}; trying older", flush=True)
        return None
