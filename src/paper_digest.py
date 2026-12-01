"""Final analysis digest used for the paper (sections A-H). Re-scores anything missing, runs analyze.py, prints all
tables, writes analysis/paper_digest.csv and bundles the raw per-run results into paper_bundle_final.zip.

  python paper_digest.py --store <STORE>
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import zipfile

import pandas as pd

from grid import get_runs


def jl(p):
    out = []
    if os.path.exists(p):
        for l in open(p):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else math.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--skip_eval", action="store_true")
    a = ap.parse_args()
    STORE = a.store
    here = os.path.dirname(os.path.abspath(__file__))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)

    runs = get_runs("main", STORE)
    missing = [c.name for c in runs if not os.path.exists(STORE + "/runs/" + c.name + "/DONE.json")]
    sp = STORE + "/chain/state.json"
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    print("chain=%s  gpu_hours=%.1f  done=%d/%d  missing=%s" % (st.get("status"), st.get("gpu_hours", 0),
          len(runs) - len(missing), len(runs), missing))

    os.makedirs(STORE + "/analysis", exist_ok=True)
    if not a.skip_eval:
        subprocess.run([sys.executable, here + "/cpu_eval.py", "--store", STORE, "--procs", "4"], check=False)
    with open(STORE + "/analysis/analyze_stdout.txt", "w") as f:
        subprocess.run([sys.executable, here + "/analyze.py", "--store", STORE], stdout=f, check=False)
    with open(STORE + "/analysis/gate.txt", "w") as f:
        subprocess.run([sys.executable, here + "/analyze.py", "--store", STORE, "--gate"], stdout=f, check=False)

    rows, curves = [], {}
    for c in runs:
        rd = STORE + "/runs/" + c.name; m = c.model
        ev = [e for e in jl(rd + "/eval_cpu.jsonl") if e.get("final")]
        ro = sorted(jl(rd + "/routing_cpu.jsonl"), key=lambda r: r["step"])
        mt = jl(rd + "/metrics.jsonl")
        sy = [r for r in mt if r.get("type") == "sync"]
        meta = next((r for r in mt if r.get("type") == "meta"), {})
        half = ro[-1]["step"] / 2 if ro else 0
        late = [r for r in ro if r["step"] >= half]
        P = meta.get("params", {}); tot, exp = P.get("total", 0), P.get("expert_total", 0)
        rout = m.n_layers * m.d_model * m.n_experts if m.arch == "moe" else 0
        gp = {"dense": tot - exp - rout, "router": rout, "expert": exp}
        comm = (sum(gp[g] * 4 * (c.total_steps // p) for g, p in c.periods().items()) / 1e9) if c.mode == "diloco" else math.nan
        last_ev = ev[-1] if ev else {}
        spike = max(ro, key=lambda r: r.get("maxvio_post", 0)) if ro else {}
        row = dict(name=c.name[2:].replace("_uniform", "").replace("_all", ""), arch=m.arch,
                   bal=m.balance + (("-" + c.bias_merge) if (m.balance == "free" and c.mode == "diloco") else ""),
                   bal_key=m.balance, mode=c.mode, K=c.K, H=(c.H if c.mode == "diloco" else 0),
                   sched=(c.sched if c.mode == "diloco" else "-"), merge=(c.expert_merge if c.mode == "diloco" else "-"),
                   seed=c.seed, val=last_ev.get("val_loss", math.nan),
                   agree=mean([r.get("agree_pre") for r in late]), js=mean([r.get("js_pre") for r in late]),
                   mv_w=mean([r.get("maxvio_workers") for r in late]), mv_post=mean([r.get("maxvio_post") for r in late]),
                   mv_final=last_ev.get("final_maxvio", math.nan), mi=last_ev.get("final_mi", math.nan),
                   merge_gap=mean([r.get("merge_gap") for r in late]),
                   spike_max=spike.get("maxvio_post", math.nan), spike_step=spike.get("step"),
                   comm_GB_per_worker=comm)
        for g in ("dense", "router", "expert"):
            gs = [r for r in sy if r["group"] == g]
            row["cos_" + g] = mean([r["pg_cos"] for r in gs]); row["drift_" + g] = mean([r["rel_drift"] for r in gs])
        rows.append(row)
        if ro and c.mode == "diloco" and m.arch == "moe" and c.seed == 0:
            stride = max(1, len(ro) // 6)
            curves[row["name"]] = [(r["step"], round(r.get("agree_pre", math.nan), 3), round(r.get("maxvio_post", math.nan), 3))
                                   for r in ro[::stride]]

    df = pd.DataFrame(rows)
    base = df[df["mode"] == "sync"].set_index(["arch", "bal_key", "K", "seed"])["val"].to_dict()
    df["gap"] = [(r.val - base.get((r.arch, r.bal_key, r.K, r.seed), math.nan)) if r.mode == "diloco" else 0.0
                 for r in df.itertuples()]
    dg = df[(df.arch == "dense") & (df["mode"] == "diloco")].set_index(["K", "H", "seed"])["gap"].to_dict()
    is_main = lambda r: r.arch == "moe" and r.mode == "diloco" and r.sched == "all" and r.merge == "uniform"
    df["moe_pen"] = [(r.gap - dg.get((r.K, r.H, r.seed), math.nan)) if is_main(r) else math.nan for r in df.itertuples()]
    df.to_csv(STORE + "/analysis/paper_digest.csv", index=False)

    R = lambda d: d.round(4).to_string(index=False)
    print("\n=== A. ALL RUNS ===")
    print(R(df[["name", "val", "gap", "moe_pen", "agree", "js", "mv_w", "mv_post", "mv_final", "mi", "merge_gap",
                "cos_dense", "cos_router", "cos_expert", "drift_dense", "drift_router", "drift_expert", "comm_GB_per_worker"]]))
    print("\n=== B. MOE PENALTY (moe gap - dense gap, same K/H/seed) ===")
    print(R(df[df.moe_pen.notna()][["name", "bal", "K", "H", "seed", "gap", "moe_pen"]]))
    print("\n=== C. SCHEDULES / MERGE / BIAS (MoE, seed 0, K4) ===")
    mC = (df.arch == "moe") & (df["mode"] == "diloco") & (df.seed == 0) & (df.K == 4)
    print(R(df[mC][["name", "bal", "H", "sched", "merge", "gap", "merge_gap", "agree", "mv_final", "mi",
                    "comm_GB_per_worker"]].sort_values(["H", "name"])))
    print("\n=== D. SEED NOISE (s0 vs s1) ===")
    keys = sorted(set(n[:-3] for n in df.name if n.endswith("_s1")))
    for key in keys:
        x = df.loc[df.name == key + "_s0", ["val", "gap"]].values
        y = df.loc[df.name == key + "_s1", ["val", "gap"]].values
        if len(x) and len(y):
            v0, g0 = x[0]; v1, g1 = y[0]
            print(key.ljust(40), "val s0=%.4f s1=%.4f |d|=%.4f   gap s0=%+.4f s1=%+.4f" % (v0, v1, abs(v0 - v1), g0, g1))
    print("\n=== E. K=2 vs K=4 ===")
    mE = (df["mode"] == "diloco") & ((df.K == 2) | ((df.K == 4) & df.H.isin([64, 256]) & (df.sched == "all")
          & (df["merge"] == "uniform") & (df.seed == 0) & (df.bal_key != "free")))
    print(R(df[mE][["name", "K", "H", "gap", "moe_pen", "agree"]].sort_values(["H", "K", "name"])))
    print("\n=== F. TRANSIENT MERGE IMBALANCE (max merged MaxVio over training) ===")
    print(R(df[df.arch == "moe"][["name", "spike_max", "spike_step", "mv_post"]]))
    print("\n=== G. ROUTING CURVES (step, agree_pre, maxvio_merged) ===")
    for k, v in curves.items():
        print(k.ljust(45), v)
    print("\n=== H. GATE ===")
    print(open(STORE + "/analysis/gate.txt").read())

    zp = STORE + "/paper_bundle_final.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(STORE + "/analysis/*") + [STORE + "/plan.json", STORE + "/data/meta.json"]:
            if os.path.isfile(f): z.write(f, os.path.relpath(f, STORE))
        for pat in ("run_config.json", "DONE.json", "eval_cpu.jsonl", "routing_cpu.jsonl"):
            for f in glob.glob(STORE + "/runs/*/" + pat): z.write(f, os.path.relpath(f, STORE))
    print("\nbundle: %s  (%.1f MB)" % (zp, os.path.getsize(zp) / 1e6))


if __name__ == "__main__":
    main()
