"""Outer-learning-rate check report (phase 'olr' vs the default 0.7 runs of the main grid).

  python outer_lr_report.py --store <STORE>
"""
import argparse
import json
import math
import os


def jl(p):
    out = []
    if os.path.exists(p):
        for l in open(p):
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    STORE = ap.parse_args().store

    def final_val(name):
        ev = [e for e in jl(STORE + "/runs/" + name + "/eval_cpu.jsonl") if e.get("final")]
        return ev[-1]["val_loss"] if ev else math.nan

    def late_mean(name, key):
        ro = sorted(jl(STORE + "/runs/" + name + "/routing_cpu.jsonl"), key=lambda r: r["step"])
        if not ro: return math.nan
        xs = [r[key] for r in ro if r["step"] >= ro[-1]["step"] / 2 and key in r]
        return sum(xs) / len(xs) if xs else math.nan

    sync_moe, sync_dense = final_val("S_moe-aux_sync_K4_s0"), final_val("S_dense_sync_K4_s0")
    rows = []
    for lr in (0.4, 0.7, 1.0):
        tag = "" if lr == 0.7 else "_olr%g" % lr
        mn = "S_moe-aux_diloco_K4_H64_all_uniform%s_s0" % tag
        dn = "S_dense_diloco_K4_H64_all_uniform%s_s0" % tag
        vm, vd = final_val(mn), final_val(dn)
        gm, gd = vm - sync_moe, vd - sync_dense
        rows.append((lr, vm, gm, vd, gd, gm - gd, late_mean(mn, "agree_pre"), late_mean(mn, "merge_gap")))

    print("sync baselines: moe=%.4f dense=%.4f\n" % (sync_moe, sync_dense))
    print("outer_lr   moe_val   moe_gap   dense_val dense_gap  MOE_PENALTY  agree_pre  merge_gap")
    for r in rows:
        print("%6.1f   %8.4f  %+8.4f   %8.4f  %+8.4f   %+9.4f    %7.4f   %+8.4f" % r)
    pens = [r[5] for r in rows if not math.isnan(r[5])]
    if pens:
        best = min(rows, key=lambda r: r[2] if not math.isnan(r[2]) else 9)
        print("\npenalty range: %.4f .. %.4f (seed noise on gaps ~0.008)" % (min(pens), max(pens)))
        print("best outer lr for MoE: %.1f (gap %+.4f vs %+.4f at 0.7)" % (best[0], best[2], rows[1][2]))
        robust = all(p > 0 for p in pens) and (max(pens) - min(pens)) < 0.015
        print("VERDICT:", "MoE penalty robust to outer-lr tuning" if robust else "penalty depends on outer lr")


if __name__ == "__main__":
    main()
