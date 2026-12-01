"""Simulated DiLoCo for MoE on ONE preemptible T4.

* K workers train one after another between merges (identical math to parallel DiLoCo: workers never interact
  between syncs). Dense / router / expert parameter groups can sync at different periods, each with its own
  Nesterov outer optimizer.
* GPU does only training + a tiny probe forward; validation, routing metrics and analysis run later from
  snapshots / captures saved to the permanent store.
* Preemption: checkpoint every `ckpt_minutes` (default 15) at ANY inner step (mid-chunk resume), written locally then
  uploaded in the background; on start the newest valid checkpoint in the store is loaded automatically.
* OOM: each step's data is drawn first; on CUDA OOM the micro-batch is halved and the SAME step is retried
  (micro-batch size never changes the math).
"""
import json
import math
import os
import re
import time

import numpy as np
import torch

from config import RunCfg
from data import TokenStream, fixed_sequences
from model import LM, param_group_of, count_params, amp_ctx
from storage import CheckpointManager, Uploader, atomic_json


def _make_adamw(model, cfg):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if (p.dim() >= 2 and "emb" not in n) else no_decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=1e-8)


def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    def __init__(self, cfg: RunCfg, run_dir, data_dir, device=None, local_dir=None, stop_flag=None,
                 deadline=None, stop_after_steps=None, uploader=None):
        cfg.validate()
        self.cfg, self.run_dir = cfg, run_dir
        os.makedirs(run_dir, exist_ok=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dev_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
        self.amp = bool(cfg.amp and self.dev_type == "cuda")
        self.stop_flag = stop_flag if stop_flag is not None else {"flag": False}
        self.deadline, self.stop_after_steps = deadline, stop_after_steps
        self.is_moe = cfg.model.arch == "moe"
        self.diloco = cfg.mode == "diloco"
        self.nw = cfg.n_workers()
        self.park = bool(cfg.park_workers and self.diloco and self.dev_type == "cuda")
        self.mb = cfg.micro_bsz
        self.up = uploader or Uploader()
        self.own_uploader = uploader is None
        local_dir = local_dir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "moe_diloco_local", cfg.name)
        self.local_dir = local_dir
        os.makedirs(local_dir, exist_ok=True)
        self.ckpt = CheckpointManager(run_dir, local_dir, self.up)

        torch.manual_seed(cfg.seed)
        init = LM(cfg.model)
        self.workers = []
        for k in range(self.nw):
            m = LM(cfg.model)
            m.load_state_dict(init.state_dict())
            dev = "cpu" if (self.park and k > 0) else self.device
            self.workers.append(m.to(dev).train())
        if self.diloco:
            self.global_model = init.to(self.device).eval()
        else:
            self.global_model = self.workers[0]
            del init
        self.opts = [_make_adamw(m, cfg) for m in self.workers]
        self.scalers = [_make_scaler(self.amp) for _ in self.workers]
        self.active = 0

        self.gparams = dict(self.global_model.named_parameters())
        self.wparams = [dict(m.named_parameters()) for m in self.workers]
        self.periods = cfg.periods()
        self.groups = {}
        for n in self.gparams:
            self.groups.setdefault(param_group_of(n), []).append(n)
        self.outer = {}
        if self.diloco:
            for g in self.periods:
                self.outer[g] = torch.optim.SGD([self.gparams[n] for n in self.groups[g]], lr=cfg.outer_lr,
                                                momentum=cfg.outer_momentum, nesterov=True)

        self.streams = [TokenStream(os.path.join(data_dir, "train.bin"), cfg.model.seq_len, cfg.seed, k)
                        for k in range(cfg.K)]
        self.probe = fixed_sequences(os.path.join(data_dir, "val.bin"), cfg.model.seq_len, cfg.probe_seqs, 0.9, 1.0)
        L = cfg.model.n_layers if self.is_moe else 0
        self.tok_counts = [[torch.zeros(cfg.model.n_experts) for _ in range(L)] for _ in range(self.nw)]

        self.step = self.k_next = self.i_next = 0
        self.loss_sum, self.loss_n, self.wall_used = 0.0, 0, 0.0
        self.metrics_path = os.path.join(run_dir, "metrics.jsonl")
        cfg.to_json(os.path.join(run_dir, "run_config.json"))
        self._t0 = time.time()
        if not self._resume():
            self._log({"type": "meta", "params": count_params(self.global_model), "device": str(self.device),
                       "periods": self.periods, "tick": cfg.tick(), "tokens_total": cfg.tokens_total(),
                       "park": self.park, "gpu": torch.cuda.get_device_name(0) if self.dev_type == "cuda" else "cpu"})

    # ------------------------------------------------------------ utils
    def _log(self, rec):
        rec["t"] = round(time.time(), 1)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _heartbeat(self):
        atomic_json(os.path.join(self.run_dir, "heartbeat.json"),
                    {"time": time.time(), "step": self.step, "k_next": self.k_next, "i_next": self.i_next,
                     "owner": os.environ.get("AZUREML_RUN_ID", "local")})

    def _lr(self, s):
        c = self.cfg
        if s < c.warmup:
            return c.lr * (s + 1) / c.warmup
        p = (s - c.warmup) / max(1, c.total_steps - c.warmup)
        return c.lr * (c.min_lr_ratio + (1 - c.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    def _should_stop(self):
        return self.stop_flag.get("flag") or (self.deadline is not None and time.time() > self.deadline)

    def _move_worker(self, k, dev):
        self.workers[k].to(dev)
        for st in self.opts[k].state.values():
            for key, v in list(st.items()):
                if torch.is_tensor(v) and key != "step":
                    st[key] = v.to(dev, non_blocking=True)

    def _activate(self, k):
        if self.park and self.active != k:
            self._move_worker(self.active, "cpu")
            self._move_worker(k, self.device)
            self.active = k

    # ------------------------------------------------------------ inner step
    def _draw(self, k):
        cfg = self.cfg
        if self.diloco:
            return self.streams[k].next_batch(cfg.batch_seqs, pin=self.dev_type == "cuda")
        return torch.cat([self.streams[s].next_batch(cfg.batch_seqs) for s in range(cfg.K)])

    def _inner_step(self, k, s):
        cfg, m, opt, sc = self.cfg, self.workers[k], self.opts[k], self.scalers[k]
        lr = self._lr(s)
        for g in opt.param_groups:
            g["lr"] = lr
        xy = self._draw(k)
        while True:
            oom = False
            try:
                opt.zero_grad(set_to_none=True)
                n = xy.shape[0] // self.mb
                step_loss = 0.0
                for i in range(n):
                    b = xy[i * self.mb:(i + 1) * self.mb].to(self.device, non_blocking=True)
                    with amp_ctx(self.dev_type, self.amp):
                        loss = m.loss(b[:, :-1], b[:, 1:])
                        total = (loss + m.aux_loss()) / n
                    sc.scale(total).backward()
                    step_loss += loss.detach()
                    del b, loss, total
                break
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                opt.zero_grad(set_to_none=True)
                m.reset_step_counts()
                torch.cuda.empty_cache()
                if self.mb == 1:
                    raise RuntimeError("OOM even with micro_bsz=1; use a smaller preset or park_workers=True")
                self.mb //= 2
                self._log({"type": "oom", "step": s, "new_micro_bsz": self.mb})
                print(f"[oom] retrying step {s} with micro_bsz={self.mb}", flush=True)
        sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.grad_clip)
        sc.step(opt)
        sc.update()
        opt.zero_grad(set_to_none=True)
        if self.is_moe:
            counts = m.pop_step_counts()
            for l, c in enumerate(counts):
                self.tok_counts[k][l] += c.cpu()
            if cfg.model.balance == "free":
                m.update_bias(counts, cfg.model.bias_lr)
        return float(step_loss / n)

    # ------------------------------------------------------------ outer sync
    @torch.no_grad()
    def _sync_group(self, g):
        cfg, K, dev = self.cfg, self.nw, self.device
        dots = torch.zeros(K, K, dtype=torch.float64)
        gnorm2 = 0.0
        token_w = None
        if g == "expert" and cfg.expert_merge == "token":
            token_w = []
            for l in range(cfg.model.n_layers):
                c = torch.stack([self.tok_counts[k][l] for k in range(K)])
                tot = c.sum(0, keepdim=True)
                token_w.append(torch.where(tot > 0, c / tot.clamp_min(1e-9), torch.full_like(c, 1.0 / K)).to(dev))
        for n in self.groups[g]:
            gp = self.gparams[n]
            wps = [self.wparams[k][n].to(dev, non_blocking=True) for k in range(K)]
            if token_w is not None:
                w = token_w[int(re.search(r"blocks\.(\d+)\.", n).group(1))]
                avg = sum(w[k].view(-1, 1, 1) * wps[k] for k in range(K))
            else:
                avg = sum(wps) / K
            deltas = [(gp - wp).flatten().double() for wp in wps]
            for i in range(K):
                for j in range(i, K):
                    v = torch.dot(deltas[i], deltas[j]).item()
                    dots[i, j] += v
                    if i != j:
                        dots[j, i] += v
            gnorm2 += gp.double().pow(2).sum().item()
            gp.grad = (gp - avg).clone()
            del wps, deltas, avg
        self.outer[g].step()
        self.outer[g].zero_grad(set_to_none=True)
        for n in self.groups[g]:
            for k in range(K):
                self.wparams[k][n].copy_(self.gparams[n])
        if g == "router" and self.is_moe and cfg.model.balance == "free":
            gl = self.global_model.moe_layers()
            for l in range(len(gl)):
                wl = [self.workers[k].moe_layers()[l].lb_bias for k in range(K)]
                mean_b = torch.stack([b.to(dev) for b in wl]).mean(0)
                gl[l].lb_bias.copy_(mean_b)
                if cfg.bias_merge == "avg":
                    for b in wl:
                        b.copy_(mean_b)
        if g == "expert":
            for k in range(K):
                for c in self.tok_counts[k]:
                    c.zero_()
        norms = dots.diag().clamp_min(1e-30).sqrt()
        cos = dots / (norms[:, None] * norms[None, :])
        off = [cos[i, j].item() for i in range(K) for j in range(K) if i < j]
        self._log({"type": "sync", "group": g, "step": self.step,
                   "pg_cos": sum(off) / max(1, len(off)),
                   "rel_drift": math.sqrt(dots.diag().mean().item()) / max(1e-30, math.sqrt(gnorm2))})

    # ------------------------------------------------------------ probe captures (analysed later)
    @torch.no_grad()
    def _capture(self, model):
        was = model.training
        model.eval()
        model.set_capture(True)
        tops, probs, losses = [], [], []
        for i in range(0, self.probe.shape[0], 8):
            b = self.probe[i:i + 8].to(self.device)
            with amp_ctx(self.dev_type, self.amp):
                losses.append(model.loss(b[:, :-1], b[:, 1:]).item())
            caps = [l.cap for l in model.moe_layers()]
            tops.append(torch.stack([c[0] for c in caps]))
            probs.append(torch.stack([c[1] for c in caps]))
        model.set_capture(False)
        model.train(was)
        return torch.cat(tops, 1).numpy(), torch.cat(probs, 1).numpy(), float(np.mean(losses))

    def _save_captures(self, arrays, tag):
        local = os.path.join(self.local_dir, f"cap_{tag}_{self.step:06d}.npz")
        np.savez(local, **arrays)
        self.up.put_copy(local, os.path.join(self.run_dir, "captures", f"step_{self.step:06d}_{tag}.npz"))

    def _pre_merge_capture(self):
        arrays, losses = {}, []
        for k in range(self.nw):
            self._activate(k)
            t, p, l = self._capture(self.workers[k])
            arrays[f"w{k}_topi"], arrays[f"w{k}_probs"] = t, p
            losses.append(l)
        arrays["losses"] = np.array(losses)
        self._save_captures(arrays, "pre")
        return float(np.mean(losses))

    def _post_merge_capture(self, pre_loss):
        t, p, l = self._capture(self.global_model)
        self._save_captures({"g_topi": t, "g_probs": p, "loss": np.array([l])}, "post")
        rec = {"type": "probe", "step": self.step, "probe_loss_post": l}
        if pre_loss is not None:
            rec.update(probe_loss_workers_pre=pre_loss, merge_gap=l - pre_loss)
        self._log(rec)

    # ------------------------------------------------------------ snapshots for evaluation
    def _snapshot(self, final=False):
        sd = {k: (v.detach().to("cpu", torch.float32) if final else v.detach().to("cpu", torch.float16))
              for k, v in self.global_model.state_dict().items()}
        local = os.path.join(self.local_dir, f"snap_{self.step:06d}.pt")
        torch.save({"step": self.step, "cfg": self.cfg.to_dict(), "state_dict": sd, "final": final}, local)
        self.up.put_copy(local, os.path.join(self.run_dir, "snapshots", f"step_{self.step:06d}.pt"))

    # ------------------------------------------------------------ checkpoint
    def _state(self):
        return {
            "cfg": self.cfg.to_dict(), "step": self.step, "k_next": self.k_next, "i_next": self.i_next,
            "mb": self.mb, "loss_sum": self.loss_sum, "loss_n": self.loss_n,
            "wall_used": self.wall_used + (time.time() - self._t0),
            "global": self.global_model.state_dict() if self.diloco else None,
            "outer": {g: o.state_dict() for g, o in self.outer.items()},
            "workers": [{"model": m.state_dict(), "opt": o.state_dict(), "scaler": s.state_dict()}
                        for m, o, s in zip(self.workers, self.opts, self.scalers)],
            "streams": [s.state() for s in self.streams],
            "tok_counts": self.tok_counts,
            "torch_rng": torch.get_rng_state(),
        }

    def save(self, sync=False):
        self.ckpt.save(self._state(), {"step": self.step, "k_next": self.k_next, "i_next": self.i_next})
        if sync:
            self.ckpt.wait()
        self._heartbeat()

    def _resume(self):
        st = self.ckpt.load_latest()
        if st is None:
            return False
        self.step, self.k_next, self.i_next = st["step"], st["k_next"], st["i_next"]
        self.mb = min(self.mb, st.get("mb", self.mb))
        self.loss_sum, self.loss_n, self.wall_used = st["loss_sum"], st["loss_n"], st["wall_used"]
        if self.diloco:
            self.global_model.load_state_dict(st["global"])
            for g, o in self.outer.items():
                o.load_state_dict(st["outer"][g])
        for m, o, s, w in zip(self.workers, self.opts, self.scalers, st["workers"]):
            m.load_state_dict(w["model"])
            o.load_state_dict(w["opt"])
            s.load_state_dict(w["scaler"])
        for s, rs in zip(self.streams, st["streams"]):
            s.set_state(rs)
        self.tok_counts = st["tok_counts"]
        torch.set_rng_state(st["torch_rng"])
        del st
        self._log({"type": "resume", "step": self.step, "k_next": self.k_next, "i_next": self.i_next})
        print(f"[resume] {self.cfg.name} step={self.step} worker={self.k_next} inner={self.i_next}", flush=True)
        return True

    # ------------------------------------------------------------ main loop
    def run(self):
        cfg, G = self.cfg, self.cfg.tick()
        last_ckpt, t_tick = time.time(), time.time()
        tok_per_round = cfg.batch_seqs * cfg.K * cfg.model.seq_len * G
        if self.dev_type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        while self.step < cfg.total_steps:
            while self.k_next < self.nw:
                k = self.k_next
                self._activate(k)
                while self.i_next < G:
                    self.loss_sum += self._inner_step(k, self.step + self.i_next)
                    self.loss_n += 1
                    self.i_next += 1
                    chunk_done = self.i_next == G
                    if chunk_done:                      # normalise so a checkpoint always means "next thing to do"
                        self.i_next, self.k_next = 0, self.k_next + 1
                    stop = self._should_stop()
                    if stop or time.time() - last_ckpt > cfg.ckpt_minutes * 60:
                        self.save(sync=stop)
                        last_ckpt = time.time()
                        if stop:
                            print(f"[stop] checkpoint at step={self.step} worker={self.k_next} "
                                  f"inner={self.i_next}", flush=True)
                            return "stopped"
                    if chunk_done:
                        break
                self._heartbeat()
            self.step += G
            self.k_next = 0
            dt, t_tick = time.time() - t_tick, time.time()
            mem = torch.cuda.max_memory_allocated() / 2**30 if self.dev_type == "cuda" else 0.0
            self._log({"type": "train", "step": self.step, "loss": self.loss_sum / max(1, self.loss_n),
                       "lr": self._lr(self.step - 1), "tok_s": tok_per_round / max(dt, 1e-6), "micro_bsz": self.mb,
                       "peak_mem_gb": round(mem, 2), "elapsed_h": (self.wall_used + time.time() - self._t0) / 3600})
            self.loss_sum, self.loss_n = 0.0, 0
            do_cap = self.is_moe and (self.step % cfg.metrics_every() == 0 or self.step == cfg.total_steps)
            if self.diloco:
                pre = self._pre_merge_capture() if do_cap else None
                for g, p in self.periods.items():
                    if self.step % p == 0:
                        self._sync_group(g)
                if do_cap:
                    self._post_merge_capture(pre)
            elif do_cap:
                self._post_merge_capture(None)
            if self.step % cfg.snapshot_every() == 0 and self.step < cfg.total_steps:
                self._snapshot()
                print(f"[{cfg.name}] step {self.step}/{cfg.total_steps} snapshot queued", flush=True)
            if self.stop_after_steps and self.step >= self.stop_after_steps and self.step < cfg.total_steps:
                self.save(sync=True)
                return "stopped"
        self._snapshot(final=True)
        self.up.flush()
        self.ckpt.wait()
        done = {"steps": self.step, "wall_hours": (self.wall_used + time.time() - self._t0) / 3600,
                "tokens": cfg.tokens_total(), "final_micro_bsz": self.mb}
        atomic_json(os.path.join(self.run_dir, "DONE.json"), done)
        for f in os.listdir(self.ckpt.ckpt_dir):          # run finished: free store space (snapshots are kept)
            if f.endswith(".pt"):
                os.remove(os.path.join(self.ckpt.ckpt_dir, f))
        if self.own_uploader:
            self.up.q.put(None)
        return "done"
