"""Read-only progress check of the chain and all runs (safe while the GPU job trains).

  python progress.py --store <STORE> [--phase main|olr]
"""
import argparse
import glob
import json
import os
import time

from grid import get_runs


def jl(path, typ=None):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                if typ is None or r.get("type") == typ:
                    out.append(r)
            except Exception:
                pass
    return out


def ago(t):
    return f"{(time.time() - t) / 60:.0f} min ago" if t else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--phase", default="main")
    a = ap.parse_args()
    S = a.store
    sp = f"{S}/chain/state.json"
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    print("=== CHAIN ===")
    for k in ["status", "holder", "successor", "auth", "links", "no_progress_links", "current_run", "stop_reason",
              "last_error"]:
        if st.get(k) is not None:
            print(f"{k:18s} {st[k]}")
    print(f"{'gpu_hours':18s} {st.get('gpu_hours', 0):.1f}")
    print(f"{'heartbeat':18s} {ago(st.get('holder_hb'))}")
    print("\nlast chain events:")
    for r in jl(f"{S}/chain/chain_log.jsonl")[-6:]:
        print(" ", time.strftime("%m-%d %H:%M", time.localtime(r["t"])), r["msg"])

    pilot = {c.name for c in get_runs("pilot", S)}
    runs = get_runs(a.phase, S)
    ref_tok = runs[0].tokens_total()
    rows, rem_tok, rates = [], 0.0, []
    for c in runs:
        rd = f"{S}/runs/{c.name}"
        done = os.path.exists(f"{rd}/DONE.json")
        tr = jl(f"{rd}/metrics.jsonl", "train")
        step = c.total_steps if done else (tr[-1]["step"] if tr else 0)
        ck = json.load(open(f"{rd}/ckpt/latest.json")) if os.path.exists(f"{rd}/ckpt/latest.json") else {}
        fin = [e for e in jl(f"{rd}/eval_cpu.jsonl") if e.get("final")]
        frac = step / c.total_steps
        if not done:
            rem_tok += (1 - frac) * c.tokens_total()
        if tr:
            rates += [r["tok_s"] for r in tr[-10:]]
        status = "DONE" if done else ("RUNNING" if c.name == st.get("current_run") else ("PARTIAL" if step else "pending"))
        rows.append((("P " if c.name in pilot else "  ") + c.name, status, frac, tr[-1]["loss"] if tr else None,
                     fin[-1]["val_loss"] if fin else None, ck.get("step"), ago(ck.get("time"))))
    print("\n=== RUNS (P = pilot) ===")
    print(f"{'run':58s} {'status':8s} {'progress':>8s} {'train_loss':>10s} {'final_val':>9s}  last ckpt")
    for name, s, f, tl, fv, cs, ca in rows:
        tl_s = f"{tl:.4f}" if tl is not None else "-"
        fv_s = f"{fv:.4f}" if fv is not None else "-"
        ck_s = f"step {cs} ({ca})" if cs is not None else "-"
        print(f"{name:58s} {s:8s} {f*100:7.1f}% {tl_s:>10s} {fv_s:>9s}  {ck_s}")
    live = sum(rates) / len(rates) if rates else None
    print("\n=== SUMMARY ===")
    print(f"runs done: {sum(r[1] == 'DONE' for r in rows)}/{len(rows)}")
    if live:
        print(f"live throughput ~{live:,.0f} tok/s  (~{ref_tok / live / 3600:.1f} h per K=4 run)")
        print(f"remaining ~{rem_tok / live / 3600 * 1.1:.0f} h")
    for f in sorted(glob.glob(f"{S}/analysis/report_*.txt")):
        print("report available:", f)


if __name__ == "__main__":
    main()
