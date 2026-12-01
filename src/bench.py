"""GPU job (~15-25 min): find the LARGEST preset that trains on the T4 without OOM and within a time budget.

For each preset (S, M, L) and micro-batch (16, 8, 4, 2): real fwd/bwd/AdamW steps with K=4 DiLoCo memory layout
(all workers resident, or parked in CPU RAM), measure peak memory and tokens/s. Writes <STORE>/bench.json and
<STORE>/plan.json (chosen preset / micro_bsz / park_workers). Skips if plan.json exists.

  python bench.py --store <STORE> [--max_hours_per_run 8] [--force]
"""
import argparse
import gc
import json
import os
import time

import torch

from config import ModelCfg, RunCfg, PRESETS
from model import LM, count_params
from storage import atomic_json


def try_config(preset, mb, park, K=4, steps=6, seq=512):
    cfg = ModelCfg.from_preset(preset)
    dev = "cuda"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        m = LM(cfg).to(dev).train()
        params = count_params(m)
        # resident extras: global model + outer momentum (2n) and, unless parked, the other K-1 workers'
        # params + AdamW moments (3n each), all fp32
        n = params["total"]
        extra_floats = 2 * n + (0 if park else (K - 1) * 3 * n)
        ballast = torch.empty(extra_floats, dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=False)
        scaler = torch.cuda.amp.GradScaler()
        x = torch.randint(0, cfg.vocab_size, (mb, seq + 1), device=dev)
        times = []
        for s in range(steps):
            torch.cuda.synchronize()
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = m.loss(x[:, :-1], x[:, 1:]) + m.aux_loss()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            if s >= 2:
                times.append(time.time() - t0)
            m.pop_step_counts()
        peak = torch.cuda.max_memory_allocated() / 2**30
        tok_s = mb * seq / (sum(times) / len(times))
        del ballast, opt, m, x, loss
        return {"preset": preset, "micro_bsz": mb, "park": park, "ok": True, "peak_gb": round(peak, 2),
                "tok_s": round(tok_s), "params": params}
    except torch.cuda.OutOfMemoryError:
        return {"preset": preset, "micro_bsz": mb, "park": park, "ok": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--max_hours_per_run", type=float, default=8.0)
    ap.add_argument("--mem_frac", type=float, default=0.80)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    plan_p = os.path.join(a.store, "plan.json")
    if os.path.exists(plan_p) and not a.force:
        print("plan exists:", json.load(open(plan_p)))
        return
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    print("GPU", torch.cuda.get_device_name(0), f"{total_gb:.1f} GB", flush=True)
    results = []
    bench_p = os.path.join(a.store, "bench_partial.json")
    if os.path.exists(bench_p):
        results = json.load(open(bench_p))          # resume after preemption
    done = {(r["preset"], r["micro_bsz"], r["park"]) for r in results}
    for preset in PRESETS:
        for park in (False, True):
            for mb in (16, 8, 4, 2):
                if (preset, mb, park) in done:
                    continue
                r = try_config(preset, mb, park)
                gc.collect()
                torch.cuda.empty_cache()
                r["fits"] = bool(r["ok"] and r["peak_gb"] < a.mem_frac * total_gb)
                results.append(r)
                atomic_json(bench_p, results)
                print(r, flush=True)
    tokens = RunCfg().tokens_total()
    best = None
    for preset in PRESETS:                      # ordered S < M < L
        cands = [r for r in results if r["preset"] == preset and r["fits"]]
        if not cands:
            continue
        r = sorted(cands, key=lambda r: (r["park"], -r["tok_s"]))[0]
        hours = tokens / r["tok_s"] / 3600 * (1.08 if r["park"] else 1.0)
        r["est_hours_per_run"] = round(hours, 2)
        if hours <= a.max_hours_per_run:
            best = r
    if best is None:
        raise SystemExit("no preset fits; lower --max_hours_per_run or check GPU")
    plan = {"preset": best["preset"], "micro_bsz": best["micro_bsz"], "park_workers": best["park"],
            "est_hours_per_run": best["est_hours_per_run"], "tok_s": best["tok_s"], "peak_gb": best["peak_gb"],
            "tokens_per_run": tokens, "gpu": torch.cuda.get_device_name(0)}
    atomic_json(os.path.join(a.store, "bench.json"), results)
    atomic_json(plan_p, plan)
    print("PLAN:", plan, flush=True)


if __name__ == "__main__":
    main()
