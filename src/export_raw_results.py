"""Export ALL raw per-run results from the store (no checkpoints / snapshots / token data) into one zip:
run_config.json, DONE.json, metrics.jsonl (train/sync/probe logs), eval_cpu.jsonl, routing_cpu.jsonl for every run,
plus plan.json, bench.json, data/meta.json, chain/state.json, chain/chain_log.jsonl and analysis/*.

  python export_raw_results.py --store <STORE> [--out <STORE>/raw_results_export.zip] [--with_captures]
"""
import argparse
import glob
import os
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--out")
    ap.add_argument("--with_captures", action="store_true", help="also include routing capture .npz files (large)")
    a = ap.parse_args()
    S = a.store
    out = a.out or os.path.join(S, "raw_results_export.zip")
    files = [os.path.join(S, f) for f in ("plan.json", "bench.json", "data/meta.json", "chain/state.json",
                                          "chain/chain_log.jsonl")]
    files += glob.glob(os.path.join(S, "analysis", "*"))
    for pat in ("run_config.json", "DONE.json", "metrics.jsonl", "eval_cpu.jsonl", "routing_cpu.jsonl"):
        files += glob.glob(os.path.join(S, "runs", "*", pat))
    if a.with_captures:
        files += glob.glob(os.path.join(S, "runs", "*", "captures", "*.npz"))
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(files)):
            if os.path.isfile(f):
                z.write(f, os.path.relpath(f, S)); n += 1
    print(f"{n} files -> {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
