"""Self-healing GPU job chain: the GPU job is its own watcher. No compute instance or laptop needs to stay on.

How it works (one job = one "link"):
  1. On start a link reads <STORE>/chain/state.json. If another link is alive (heartbeat < 8 min) it either waits
     (if it is the designated successor) or exits (duplicate). Otherwise it becomes the HOLDER.
  2. The holder keeps exactly ONE successor job queued on the same cluster (max_instances=1, so the successor waits
     in the queue at no cost). A background thread re-checks every 5 min and resubmits it if it disappeared.
  3. The holder trains every unfinished run (each run auto-resumes from its newest checkpoint, saved every 15 min),
     scores each finished run on the GPU (cpu_eval.evaluate, device=cuda) and writes analysis + pilot gate files.
  4. If the holder is evicted (Spot), crashes or is killed, the queued successor continues from the checkpoints.
     When everything is DONE the holder cancels the successor and the chain ends.
Safety: stops after 4 consecutive links without progress (crash loop), after --max_gpu_hours, when data is missing,
or when <STORE>/chain/STOP exists (written by `submit_jobs.py chain-stop`).
"""
import argparse
import contextlib
import io
import json
import os
import signal
import sys
import threading
import time
import traceback

STALE_S, HB_S, SUCC_CHECK_S = 8 * 60, 60, 5 * 60
MAX_NO_PROGRESS = 4
ACTIVE = {"NotStarted", "Queued", "Preparing", "Starting", "Provisioning", "Running", "Finalizing"}
ARM = "https://management.azure.com/.default"


def job_credential(identity):
    errors = []
    if identity == "user":
        try:
            from azure.ai.ml.identity import AzureMLOnBehalfOfCredential
            c = AzureMLOnBehalfOfCredential()
            c.get_token(ARM)
            return c, "user-obo"
        except Exception as e:
            errors.append(f"obo: {e}")
    try:
        from azure.identity import ManagedIdentityCredential
        cid = os.environ.get("DEFAULT_IDENTITY_CLIENT_ID")
        c = ManagedIdentityCredential(client_id=cid) if cid else ManagedIdentityCredential()
        c.get_token(ARM)
        return c, "managed-identity"
    except Exception as e:
        errors.append(f"mi: {e}")
    return None, "FAILED: " + " | ".join(errors)[:400]


class Chain:
    def __init__(self, a):
        self.a = a
        self.store = a.store
        self.dir = os.path.join(a.store, "chain")
        os.makedirs(self.dir, exist_ok=True)
        self.state_p = os.path.join(self.dir, "state.json")
        self.log_p = os.path.join(self.dir, "chain_log.jsonl")
        self.stop_p = os.path.join(self.dir, "STOP")
        self.me = os.environ.get("AZUREML_RUN_ID") or f"local-{os.getpid()}"
        self.lock = threading.Lock()
        self.stop = {"flag": False}
        self.stop_reason = None
        self.ml = None
        self.alive = True

    # ---------------- state ----------------
    def read(self):
        try:
            return json.load(open(self.state_p))
        except Exception:
            return {}

    def update(self, **kw):
        from storage import atomic_json
        with self.lock:
            st = self.read()
            st.update(kw)
            atomic_json(self.state_p, st)
            return st

    def log(self, msg, **kw):
        print(f"[chain] {msg}", flush=True)
        with open(self.log_p, "a") as f:
            f.write(json.dumps({"t": time.time(), "link": self.me, "msg": msg, **kw}) + "\n")

    # ---------------- progress (crash-loop guard) ----------------
    def progress(self):
        from grid import get_runs
        total = 0
        for ph in self.a.phases.split(","):
            for c in get_runs(ph, self.store):
                rd = os.path.join(self.store, "runs", c.name)
                if os.path.exists(os.path.join(rd, "DONE.json")):
                    total += c.total_steps * c.n_workers()
                    continue
                lp = os.path.join(rd, "ckpt", "latest.json")
                if os.path.exists(lp):
                    try:
                        m = json.load(open(lp))
                        total += m["step"] * c.n_workers() + m["k_next"] * c.tick() + m["i_next"]
                    except Exception:
                        pass
        return total

    # ---------------- successor management ----------------
    def submit_successor(self):
        import submit_jobs as SJ
        j = SJ.submit_chain_link(self.ml, self.a.phases, self.a.max_gpu_hours, self.a.identity,
                                 code_dir=os.path.dirname(os.path.abspath(__file__)))
        self.update(successor=j.name)
        self.log(f"successor queued: {j.name}")

    def ensure_successor(self):
        if self.ml is None or self.a.no_submit:
            return
        succ = self.read().get("successor")
        if succ and succ != self.me:
            try:
                status = self.ml.jobs.get(succ).status
            except Exception as e:
                status = f"unknown({e.__class__.__name__})"
            if status in ACTIVE:
                return
            self.log(f"successor {succ} is {status}; replacing it")
        self.submit_successor()

    def cancel_successor(self):
        succ = self.read().get("successor")
        if self.ml is not None and succ and succ != self.me:
            try:
                self.ml.jobs.begin_cancel(succ)
                self.log(f"successor {succ} cancelled")
            except Exception as e:
                self.log(f"could not cancel successor {succ}: {e}")
        self.update(successor=None)

    # ---------------- background heartbeat ----------------
    def _bg(self):
        last_hb, last_succ = time.time(), 0.0
        while self.alive:
            time.sleep(5)
            now = time.time()
            if now - last_hb >= HB_S:
                st = self.read()
                if st.get("holder") not in (None, self.me):
                    self.log(f"lost holder role to {st.get('holder')}; stopping this link")
                    self.stop_reason = "superseded"
                    self.stop["flag"] = True
                gpu_h = st.get("gpu_hours", 0.0) + (now - last_hb) / 3600
                self.update(holder_hb=now, gpu_hours=gpu_h)
                last_hb = now
                if os.path.exists(self.stop_p) and not self.stop["flag"]:
                    self.log("STOP file found: checkpointing and ending the chain")
                    self.stop_reason = "user-stop"
                    self.stop["flag"] = True
                if self.a.max_gpu_hours > 0 and gpu_h > self.a.max_gpu_hours and not self.stop["flag"]:
                    self.log(f"GPU-hour budget {self.a.max_gpu_hours} reached")
                    self.stop_reason = "budget"
                    self.stop["flag"] = True
            if now - last_succ >= SUCC_CHECK_S and not self.stop["flag"]:
                try:
                    self.ensure_successor()
                except Exception as e:
                    self.log(f"ensure_successor error: {e}")
                last_succ = now

    # ---------------- takeover ----------------
    def acquire(self):
        t0 = time.time()
        while True:
            st = self.read()
            if st.get("status") in ("done", "stopped") and not self.a.restart:
                self.log(f"chain status is {st.get('status')}; nothing to do (use chain-start to restart)")
                return False
            holder, hb = st.get("holder"), st.get("holder_hb", 0)
            if holder in (None, self.me) or time.time() - hb > STALE_S:
                return True
            if st.get("successor") != self.me:
                self.log(f"duplicate link (live holder {holder}); exiting")
                return False
            if time.time() - t0 > 45 * 60:
                self.log("waited 45 min for the holder to end; exiting so the holder can requeue a successor")
                return False
            time.sleep(60)

    # ---------------- main ----------------
    def run(self):
        if self.a.restart:                       # first link of a (re)started chain
            if os.path.exists(self.stop_p):
                os.remove(self.stop_p)
            if self.read().get("status") in ("done", "stopped"):
                self.update(status="restarting", no_progress_links=0, holder=None)
                st0 = self.read()
                st0.pop("progress_at_start", None)
                from storage import atomic_json
                atomic_json(self.state_p, st0)
        if not self.acquire():
            return 0
        prog = self.progress()
        st = self.read()
        nprog = st.get("no_progress_links", 0)
        if "progress_at_start" in st and prog <= st["progress_at_start"]:
            nprog += 1
        else:
            nprog = 0
        st = self.update(holder=self.me, holder_hb=time.time(), status="running", phases=self.a.phases,
                         links=st.get("links", 0) + 1, progress_at_start=prog, no_progress_links=nprog,
                         successor=None if st.get("successor") == self.me else st.get("successor"),
                         stop_reason=None)
        self.log(f"link #{st['links']} took over; progress={prog} inner steps; no-progress links={nprog}")
        if nprog >= MAX_NO_PROGRESS:
            self.update(status="stopped", stop_reason=f"{nprog} consecutive links without progress (crash loop)")
            self.log("crash-loop guard: chain stopped; see last_error in state.json")
            return 1

        cred, how = job_credential(self.a.identity)
        self.update(auth=how)
        if cred is not None:
            import submit_jobs as SJ
            self.ml = SJ.client(cred)
            try:
                self.ensure_successor()
            except Exception as e:
                self.log(f"could not queue successor: {e}")
        else:
            self.log(f"auth {how}: training continues without self-resubmission")

        bg = threading.Thread(target=self._bg, daemon=True)
        bg.start()
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        try:
            code = self.work()
        except Exception as e:
            tb = traceback.format_exc()
            print(tb, flush=True)
            self.update(last_error=f"{e.__class__.__name__}: {e}"[:500], last_error_tb=tb[-3000:])
            self.log(f"error: {e.__class__.__name__}: {e}; successor will retry")
            code = 1
        self.alive = False
        return code

    def _on_signal(self, sig, frame):
        self.log(f"signal {sig}: checkpointing; successor will continue")
        self.stop_reason = self.stop_reason or "signal"
        self.stop["flag"] = True

    def work(self):
        import torch
        from grid import get_runs
        from run_queue import stage_data
        from diloco_trainer import Trainer
        from storage import Uploader
        import cpu_eval
        import analyze

        if not os.path.exists(os.path.join(self.store, "plan.json")):
            self.update(status="stopped", stop_reason="plan.json missing - run the bench job first")
            self.log("plan.json missing; chain stopped")
            self.cancel_successor()
            return 1
        local = os.path.join(os.environ.get("TMPDIR", "/tmp"), "moe_diloco_local")
        if not os.path.exists(os.path.join(self.store, "data", "meta.json")):
            self.update(status="stopped", stop_reason="data/meta.json missing - finish data_prep.py first")
            self.log("data not ready; chain stopped (no retries)")
            self.cancel_successor()
            return 0
        data_dir = stage_data(os.path.join(self.store, "data"), os.path.join(local, "data"))
        up = Uploader()
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        for phase in self.a.phases.split(","):
            runs = get_runs(phase, self.store)
            for cfg in runs:
                rd = os.path.join(self.store, "runs", cfg.name)
                if not os.path.exists(os.path.join(rd, "DONE.json")):
                    self.update(current_run=cfg.name)
                    self.log(f"training {cfg.name}")
                    tr = Trainer(cfg, rd, data_dir, local_dir=os.path.join(local, cfg.name), stop_flag=self.stop,
                                 uploader=up)
                    status = tr.run()
                    del tr
                    torch.cuda.empty_cache()
                    if status == "stopped":
                        up.flush(timeout=900)
                        return self._finish_stopped()
                    self.log(f"finished {cfg.name}")
                up.flush(timeout=1800)
                cpu_eval.evaluate(self.store, data_dir=data_dir, device=dev, run_dirs=[rd],
                                  log=lambda m: print(m, flush=True))
                if self.stop["flag"]:
                    return self._finish_stopped()
            self._write_analysis(phase, analyze)
            self.log(f"phase {phase} complete")

        up.flush()
        self.update(status="done", current_run=None)
        self.cancel_successor()
        self.log("ALL PHASES DONE - chain finished")
        return 0

    def _write_analysis(self, phase, analyze):
        out = os.path.join(self.store, "analysis")
        os.makedirs(out, exist_ok=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                analyze.run_analysis(self.store)
                if phase == "pilot":
                    analyze.gate(self.store)
            except Exception as e:
                print("analysis error:", e)
        with open(os.path.join(out, f"report_{phase}.txt"), "w") as f:
            f.write(buf.getvalue())
        print(buf.getvalue(), flush=True)

    def _finish_stopped(self):
        if self.stop_reason in ("user-stop", "budget"):
            self.update(status="stopped", stop_reason=self.stop_reason)
            self.cancel_successor()
            self.log(f"chain stopped ({self.stop_reason}); restart with submit_jobs.py chain-start")
            return 0
        if self.stop_reason == "superseded":
            return 0
        return 1   # preemption signal etc.: queued successor continues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--phases", default="pilot,main")
    ap.add_argument("--max_gpu_hours", type=float, default=0.0)
    ap.add_argument("--identity", default="user", choices=["user", "managed"])
    ap.add_argument("--restart", action="store_true", help="start even if state says done/stopped")
    ap.add_argument("--no_submit", action="store_true", help="testing: never submit/cancel jobs")
    a = ap.parse_args()
    sys.exit(Chain(a).run())


if __name__ == "__main__":
    main()
