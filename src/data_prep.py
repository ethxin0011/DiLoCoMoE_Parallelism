"""CPU job: stream FineWeb-Edu (sample-10BT), GPT-2 BPE via tiktoken, write uint16 train.bin / val.bin + buckets.npy.

RESUMABLE: output is written in shards straight to the permanent store; progress.json records finished shards and
how many documents were consumed, so a restart continues where it stopped.

  python data_prep.py --out <STORE>/data --train_tokens 1000000000 --val_tokens 10000000 --workers 44
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

EOT, VOCAB = 50256, 50257
_enc = None


def _init():
    global _enc
    import tiktoken
    _enc = tiktoken.get_encoding("gpt2")


def _encode(texts):
    toks = _enc.encode_ordinary_batch(texts, num_threads=1)
    return [np.asarray(t + [EOT], dtype=np.uint16) for t in toks]


def _save_json(p, obj):
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


def finalize(out, prog):
    """Concatenate shards -> train.bin / val.bin, build buckets.npy, write meta.json."""
    for name, shards in (("train", prog["train_shards"]), ("val", prog["val_shards"])):
        dst = os.path.join(out, f"{name}.bin")
        with open(dst + ".tmp", "wb") as fo:
            for s in shards:
                with open(os.path.join(out, "shards", s), "rb") as fi:
                    while True:
                        b = fi.read(1 << 26)
                        if not b:
                            break
                        fo.write(b)
        os.replace(dst + ".tmp", dst)
    val = np.memmap(os.path.join(out, "val.bin"), dtype=np.uint16, mode="r")
    freq = np.bincount(val, minlength=VOCAB)
    buckets = np.full(VOCAB, 255, dtype=np.int16)
    buckets[np.argsort(-freq)[:255]] = np.arange(255, dtype=np.int16)
    np.save(os.path.join(out, "buckets.npy"), buckets)
    tr = os.path.getsize(os.path.join(out, "train.bin")) // 2
    meta = {"train_tokens": int(tr), "val_tokens": int(len(val)), "docs": prog["docs_done"], "tokenizer": "gpt2",
            "dataset": "HuggingFaceFW/fineweb-edu", "subset": "sample-10BT"}
    _save_json(os.path.join(out, "meta.json"), meta)
    print("done", meta, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val_tokens", type=int, default=10_000_000)
    ap.add_argument("--shard_tokens", type=int, default=100_000_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--val_every", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "shards"), exist_ok=True)
    if os.path.exists(os.path.join(args.out, "meta.json")):
        print("data already prepared:", json.load(open(os.path.join(args.out, "meta.json"))))
        return
    prog_p = os.path.join(args.out, "progress.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {
        "docs_done": 0, "train_tokens": 0, "val_tokens": 0, "train_shards": [], "val_shards": []}
    if prog["train_tokens"] >= args.train_tokens and prog["val_tokens"] >= args.val_tokens:
        finalize(args.out, prog)
        return
    print("resuming from", {k: prog[k] for k in ("docs_done", "train_tokens", "val_tokens")}, flush=True)

    from datasets import load_dataset
    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True,
                      token=os.environ.get("HF_TOKEN") or None)
    if prog["docs_done"]:
        ds = ds.skip(prog["docs_done"])

    def batches():
        buf = []
        for ex in ds:
            buf.append(ex["text"])
            if len(buf) == args.batch_docs:
                yield buf
                buf = []
        if buf:
            yield buf

    tr_buf, va_buf, tr_n, va_n = [], [], 0, 0
    doc_i = prog["docs_done"]
    t0 = time.time()

    def flush_shard():
        nonlocal tr_buf, va_buf, tr_n, va_n
        sid = len(prog["train_shards"])
        if tr_buf:
            name = f"train_{sid:04d}.bin"
            np.concatenate(tr_buf).tofile(os.path.join(args.out, "shards", name))
            prog["train_shards"].append(name)
            prog["train_tokens"] += tr_n
        if va_buf:
            name = f"val_{len(prog['val_shards']):04d}.bin"
            np.concatenate(va_buf).tofile(os.path.join(args.out, "shards", name))
            prog["val_shards"].append(name)
            prog["val_tokens"] += va_n
        prog["docs_done"] = doc_i
        _save_json(prog_p, prog)
        print(f"shard saved: train {prog['train_tokens']/1e6:.0f}M val {prog['val_tokens']/1e6:.2f}M "
              f"docs {doc_i} ({time.time()-t0:.0f}s)", flush=True)
        tr_buf, va_buf, tr_n, va_n = [], [], 0, 0

    with Pool(args.workers, initializer=_init) as pool:
        for arrs in pool.imap(_encode, batches(), chunksize=1):
            for a in arrs:
                if doc_i % args.val_every == 0 and prog["val_tokens"] + va_n < args.val_tokens:
                    va_buf.append(a)
                    va_n += len(a)
                elif prog["train_tokens"] + tr_n < args.train_tokens:
                    tr_buf.append(a)
                    tr_n += len(a)
                doc_i += 1
            if tr_n >= args.shard_tokens:
                flush_shard()
            if prog["train_tokens"] + tr_n >= args.train_tokens and prog["val_tokens"] + va_n >= args.val_tokens:
                pool.terminate()
                break
    flush_shard()
    finalize(args.out, prog)


if __name__ == "__main__":
    main()
