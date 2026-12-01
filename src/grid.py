"""Experiment grid. Model size / micro-batch / parking come from <STORE>/plan.json written by bench.py.
Phases: 'pilot' (decision-gate runs), 'main' (pilot + everything else, 31 runs), 'olr' (outer-lr check, 4 runs)."""
import json
import os

from config import RunCfg, ModelCfg

DEFAULT_PLAN = {"preset": "M", "micro_bsz": 8, "park_workers": False}


def load_plan(store=None):
    if store:
        p = os.path.join(store, "plan.json")
        if os.path.exists(p):
            d = json.load(open(p))
            return {k: d.get(k, v) for k, v in DEFAULT_PLAN.items()}
    return dict(DEFAULT_PLAN)


def make(plan, arch="moe", balance="aux", mode="diloco", K=4, H=64, sched="all", merge="uniform",
         bias_merge="avg", seed=0, **overrides):
    bal = balance if arch == "moe" else "none"
    tag = arch if arch == "dense" else f"moe-{bal}" + (f"-{bias_merge}" if (bal == "free" and mode == "diloco") else "")
    name = f"{plan['preset']}_{tag}_{mode}_K{K}"
    if mode == "diloco":
        name += f"_H{H}_{sched}_{merge}"
    name += f"_s{seed}"
    cfg = RunCfg(name=name, preset=plan["preset"], model=ModelCfg.from_preset(plan["preset"], arch=arch, balance=bal),
                 mode=mode, K=K, H=H, sched=sched, expert_merge=merge, bias_merge=bias_merge, seed=seed,
                 micro_bsz=plan["micro_bsz"], park_workers=plan["park_workers"])
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg.validate()


def pilot_runs(plan):
    return [make(plan, mode="sync"),
            make(plan, H=64, sched="all"),
            make(plan, H=64, sched="router_fast"),
            make(plan, H=64, sched="expert_slow")]


def main_runs(plan):
    m = lambda **kw: make(plan, **kw)
    r = [m(balance="free", mode="sync"), m(arch="dense", mode="sync"), m(mode="sync", K=2), m(arch="dense", mode="sync", K=2)]
    r += [m(H=16), m(H=256)]
    r += [m(balance="free", bias_merge="avg", H=h) for h in (16, 64, 256)]
    r += [m(arch="dense", H=h) for h in (16, 64, 256)]
    r += [m(H=256, sched="router_fast"), m(H=256, sched="expert_slow")]
    r += [m(balance="free", bias_merge="local", H=h) for h in (64, 256)]
    r += [m(H=h, merge="token") for h in (64, 256)]
    r += [m(K=2, H=h) for h in (64, 256)] + [m(arch="dense", K=2, H=h) for h in (64, 256)]
    r += [m(mode="sync", seed=1), m(arch="dense", mode="sync", seed=1), m(H=64, seed=1), m(H=256, seed=1),
          m(arch="dense", H=256, seed=1)]
    return r


def olr_runs(plan):
    out = []
    for arch in ("moe", "dense"):
        for lr in (0.4, 1.0):
            c = make(plan, arch=arch, H=64, outer_lr=lr)
            head, seed = c.name.rsplit("_s", 1)
            c.name = "%s_olr%g_s%s" % (head, lr, seed)
            out.append(c)
    return out


def get_runs(phase, store=None):
    plan = load_plan(store)
    if phase == "olr":
        runs = olr_runs(plan)
    else:
        runs = pilot_runs(plan) if phase == "pilot" else pilot_runs(plan) + main_runs(plan)
    seen, out = set(), []
    for c in runs:
        if c.name not in seen:
            seen.add(c.name)
            out.append(c)
    return out


if __name__ == "__main__":
    import sys
    store = sys.argv[1] if len(sys.argv) > 1 else None
    for ph in ("pilot", "main", "olr"):
        rs = get_runs(ph, store)
        print(f"{ph}: {len(rs)} runs, {rs[0].tokens_total()/1e6:.0f}M tokens each (K=4)")
        for c in rs:
            print("  ", c.name, c.periods(), "outer_lr=%g" % c.outer_lr)
