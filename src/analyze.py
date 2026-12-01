"""Aggregate all runs -> summary CSVs + figures; pilot decision gate. Reads only files in the store.

  python analyze.py --store <STORE>           # -> <STORE>/analysis
  python analyze.py --store <STORE> --gate    # pilot decision (needs cpu_eval.py to have scored the final snapshots)
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _read_jsonl(p, key=("type", "step", "group")):
    recs = []
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass   # torn last line after preemption
    d = {}
    for r in recs:                     # resume may re-log a step: keep the last
        d[tuple(r.get(k) for k in key)] = r
    return list(d.values())


def _df(rows, typ=None):
    if typ:
        rows = [r for r in rows if r.get("type") == typ]
    return pd.DataFrame(rows).sort_values("step") if rows else pd.DataFrame()


def load_runs(store):
    runs = []
    for rd in sorted(glob.glob(os.path.join(store, "runs", "*"))):
        cp = os.path.join(rd, "run_config.json")
        if not os.path.exists(cp):
            continue
        done_p = os.path.join(rd, "DONE.json")
        runs.append({"dir": rd, "cfg": json.load(open(cp)),
                     "recs": _read_jsonl(os.path.join(rd, "metrics.jsonl")),
                     "evals": _read_jsonl(os.path.join(rd, "eval_cpu.jsonl"), ("snapshot",)),
                     "routing": _read_jsonl(os.path.join(rd, "routing_cpu.jsonl"), ("step",)),
                     "done": json.load(open(done_p)) if os.path.exists(done_p) else None})
    return runs


def summarize(runs):
    rows = []
    for r in runs:
        c, m = r["cfg"], r["cfg"]["model"]
        tr, ev, ro = _df(r["recs"], "train"), _df(r["evals"]), _df(r["routing"])
        fin = ev[ev["final"]] if len(ev) else ev
        row = {"name": c["name"], "preset": c.get("preset", ""), "olr": c.get("outer_lr", 0.7), "arch": m["arch"],
               "balance": m["balance"],
               "bias_merge": c["bias_merge"] if m["balance"] == "free" else "", "mode": c["mode"], "K": c["K"],
               "H": c["H"] if c["mode"] == "diloco" else 0, "sched": c["sched"] if c["mode"] == "diloco" else "sync",
               "merge": c["expert_merge"] if c["mode"] == "diloco" else "", "seed": c["seed"],
               "done": r["done"] is not None, "step": int(tr["step"].max()) if len(tr) else 0,
               "total_steps": c["total_steps"],
               "final_val": float(fin["val_loss"].iloc[-1]) if len(fin) else math.nan,
               "last_val": float(ev["val_loss"].iloc[-1]) if len(ev) else math.nan,
               "tok_s": float(tr["tok_s"].tail(20).median()) if len(tr) else math.nan,
               "peak_mem_gb": float(tr["peak_mem_gb"].max()) if len(tr) and "peak_mem_gb" in tr else math.nan,
               "wall_h": r["done"]["wall_hours"] if r["done"] else math.nan}
        if len(fin) and "final_maxvio" in fin:
            row["final_maxvio"] = float(fin["final_maxvio"].iloc[-1])
            row["final_mi"] = float(fin["final_mi"].iloc[-1])
        if len(ro):
            half = ro[ro["step"] >= ro["step"].max() / 2]
            for col in ("agree_pre", "js_pre", "maxvio_workers", "maxvio_post", "merge_gap", "agree_post_vs_workers",
                        "mi_post"):
                if col in half:
                    row[col] = float(half[col].mean())
        sy = _df(r["recs"], "sync")
        if len(sy):
            for g, gg in sy.groupby("group"):
                row[f"pg_cos_{g}"] = float(gg["pg_cos"].mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    base = df[df["mode"] == "sync"].set_index(["preset", "arch", "balance", "K", "seed"])["final_val"].to_dict()
    df["gap_vs_sync"] = [row.final_val - base.get((row.preset, row.arch, row.balance, row.K, row.seed), math.nan)
                         if row.mode == "diloco" else 0.0 for row in df.itertuples()]
    dense = df[(df.arch == "dense") & (df["mode"] == "diloco")].set_index(["preset", "K", "H", "seed", "olr"])["gap_vs_sync"]
    dense = dense.to_dict()
    df["moe_penalty"] = [row.gap_vs_sync - dense.get((row.preset, row.K, row.H, row.seed, row.olr), math.nan)
                         if (row.arch == "moe" and row.mode == "diloco") else math.nan for row in df.itertuples()]
    return df


def figures(runs, df, out):
    os.makedirs(out, exist_ok=True)
    d = df[(df["mode"] == "diloco") & (df.sched == "all") & (df["merge"] == "uniform") & (df.K == df.K.max()) & (df.olr == 0.7)]
    if len(d) and d.gap_vs_sync.notna().any():
        plt.figure(figsize=(5, 3.5))
        for (arch, bal, bm), g in d.groupby(["arch", "balance", "bias_merge"]):
            g = g.groupby("H")["gap_vs_sync"].agg(["mean", "std"]).reset_index()
            plt.errorbar(g["H"], g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3,
                         label=f"{arch}-{bal}{'-' + bm if bm else ''}")
        plt.xscale("log", base=2); plt.xlabel("H (inner steps)"); plt.ylabel("final val loss − sync")
        plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(out, "fig1_gap_vs_H.png"), dpi=150)
        plt.close()
    moe = [r for r in runs if r["cfg"]["model"]["arch"] == "moe" and r["cfg"]["seed"] == 0
           and r["cfg"]["expert_merge"] == "uniform" and r["cfg"]["sched"] == "all"]
    for col, fn, yl in [("agree_pre", "fig2_router_agreement.png", "pairwise top-k agreement (pre-merge)"),
                        ("maxvio_workers", "fig3_maxvio_workers.png", "MaxVio, workers before merge"),
                        ("maxvio_post", "fig3b_maxvio_merged.png", "MaxVio, merged model"),
                        ("mi_post", "fig4_specialization_mi.png", "normalized MI(expert; token)"),
                        ("merge_gap", "fig5_merge_gap.png", "probe loss: merged − workers")]:
        plt.figure(figsize=(5.5, 3.5))
        drawn = False
        for r in moe:
            ro = _df(r["routing"])
            if len(ro) and col in ro:
                plt.plot(ro["step"], ro[col], lw=1, label=r["cfg"]["name"].replace("_uniform", "").replace("_all", ""))
                drawn = True
        if drawn:
            plt.xlabel("inner step"); plt.ylabel(yl); plt.legend(fontsize=5); plt.tight_layout()
            plt.savefig(os.path.join(out, fn), dpi=150)
        plt.close()
    d = df[(df["mode"] == "diloco") & (df.arch == "moe") & (df.seed == 0)]
    if len(d) and d.gap_vs_sync.notna().any():
        lab = d.balance + d.bias_merge.map(lambda x: f"-{x}" if x else "") + "|" + d.sched + "|" + d["merge"]
        plt.figure(figsize=(7, 3.8))
        for H, idx in d.groupby("H").groups.items():
            plt.scatter(lab[idx], d.loc[idx, "gap_vs_sync"], label=f"H={H}")
        plt.xticks(rotation=70, fontsize=6); plt.ylabel("final val loss − sync"); plt.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(os.path.join(out, "fig6_variants.png"), dpi=150); plt.close()
    plt.figure(figsize=(6, 4))
    for r in runs:
        ev = _df(r["evals"])
        if len(ev) and r["cfg"]["seed"] == 0:
            plt.plot(ev["step"], ev["val_loss"], lw=0.8, marker=".", label=r["cfg"]["name"])
    plt.xlabel("inner step"); plt.ylabel("val loss"); plt.legend(fontsize=4); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig0_val_curves.png"), dpi=150); plt.close()


def run_analysis(store, out_dir=None, quiet=False):
    out = out_dir or os.path.join(store, "analysis")
    os.makedirs(out, exist_ok=True)
    runs = load_runs(store)
    df = summarize(runs)
    if df.empty:
        print("no runs found")
        return df
    df.to_csv(os.path.join(out, "summary.csv"), index=False)
    df[df.moe_penalty.notna()].to_csv(os.path.join(out, "moe_penalty.csv"), index=False)
    figures(runs, df, out)
    if not quiet:
        cols = [c for c in ["name", "done", "step", "final_val", "gap_vs_sync", "moe_penalty", "agree_pre",
                            "maxvio_workers", "maxvio_post", "merge_gap", "final_mi", "tok_s", "peak_mem_gb",
                            "wall_h"] if c in df]
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
            print(df[cols].round(4).to_string(index=False))
        print("\nwritten to", out)
    return df


def gate(store):
    from grid import get_runs
    names = [c.name for c in get_runs("pilot", store)]
    df = summarize(load_runs(store))
    sub = df[df.name.isin(names)].set_index("name") if len(df) else df
    missing = [n for n in names if len(sub) == 0 or n not in sub.index or math.isnan(sub.loc[n, "final_val"])]
    if missing:
        print("pilot not finished or final snapshot not yet evaluated:", missing)
        return
    s, a, rf, es = (sub.loc[n] for n in names)
    print(f"sync baseline final val : {s.final_val:.4f}")
    for lab, r in (("H64 all        ", a), ("H64 router_fast", rf), ("H64 expert_slow", es)):
        print(f"{lab} gap {r.gap_vs_sync:+.4f}  agree_pre {r.get('agree_pre', math.nan):.3f}  "
              f"maxvio workers/merged {r.get('maxvio_workers', math.nan):.3f}/{r.get('maxvio_post', math.nan):.3f}")
    print(f"throughput {a.tok_s:,.0f} tok/s, peak GPU mem {a.peak_mem_gb:.1f} GB, wall {a.wall_h:.2f} h per K=4 run")
    best = min([("all", a.gap_vs_sync), ("router_fast", rf.gap_vs_sync), ("expert_slow", es.gap_vs_sync)],
               key=lambda t: t[1])[0]
    spread = max(a.gap_vs_sync, rf.gap_vs_sync, es.gap_vs_sync) - min(a.gap_vs_sync, rf.gap_vs_sync, es.gap_vs_sync)
    print("\nDecision:")
    if spread < 0.01:
        print(" - Schedules within 0.01 at H=64: drift is benign here; the H=256 and balancing axes carry the paper.")
    else:
        print(f" - Schedule matters at H=64 (best: {best}, spread {spread:.3f}). Run the full main grid.")
    if a.get("agree_pre", 1.0) > 0.95:
        print(" - Router agreement > 0.95 at H=64: expect effects mainly at H=256.")
    print(f" - Remaining main grid: 27 runs, ~{a.wall_h * 24:.0f} GPU-hours (K=2 and dense runs are cheaper)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args()
    gate(a.store) if a.gate else run_analysis(a.store)
