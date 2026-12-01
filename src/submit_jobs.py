"""Azure ML (SDK v2) control script. You only need a machine ONCE (to start the chain); after that the GPU job chain
runs, heals and finishes on its own (see chain.py).

  python submit_jobs.py env                         # build/register the GPU environment (adds azure-ai-ml for chain)
  python submit_jobs.py chain-setup                 # cluster max_instances=1 (required for a clean chain)
  python submit_jobs.py chain-start [--phases pilot,main | olr] [--max_gpu_hours 0] [--identity user|managed]
  python submit_jobs.py chain-status                # state, current/queued link, progress
  python submit_jobs.py chain-stop                  # graceful stop (checkpoint, then end; cancels the queued link)
  python submit_jobs.py submit --phase bench        # one-off bench job
"""
import argparse
import json
import os
import time

SUBSCRIPTION = "7a8513b6-ada2-4ad1-aee2-687fa5663c82"
RESOURCE_GROUP = "AIModels"
WORKSPACE = "Reinforcementinfra"
GPU_CLUSTER = "t4v3"
ENV_NAME = "moe-diloco-env"
BASE_IMAGE = "mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.8-cudnn8-ubuntu22.04:latest"
DATASTORE = "workspaceworkingdirectory"      # file share behind /home/azureuser/cloudfiles/code
STORE_REL = "Users/estherxin0011/moe_diloco_store"
LOCAL_STORE = "/home/azureuser/cloudfiles/code/" + STORE_REL
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENT = "moe-diloco"
CHAIN_PREFIX = "moe-diloco-chain"
ACTIVE = {"NotStarted", "Queued", "Preparing", "Starting", "Provisioning", "Running", "Finalizing", "CancelRequested"}


def client(credential=None):
    from azure.ai.ml import MLClient
    if credential is None:
        from azure.identity import DefaultAzureCredential
        credential = DefaultAzureCredential()
    return MLClient(credential, SUBSCRIPTION, RESOURCE_GROUP, WORKSPACE)


def ensure_env(ml):
    from azure.ai.ml.entities import Environment
    env = ml.environments.create_or_update(Environment(
        name=ENV_NAME, image=BASE_IMAGE, conda_file=os.path.join(CODE_DIR, "conda.yaml"),
        description="torch 2.3.1 cu118 + tiktoken + pandas/matplotlib + azure-ai-ml (self-resubmitting chain)"))
    print(f"environment {env.name}:{env.version}")


def _store_output():
    from azure.ai.ml import Output
    return Output(type="uri_folder", mode="rw_mount", path=f"azureml://datastores/{DATASTORE}/paths/{STORE_REL}")


def submit_chain_link(ml, phases, max_gpu_hours=0.0, identity="user", code_dir=CODE_DIR, fresh=False):
    """Submit one link of the chain. Used by chain-start here and by chain.py (from inside the GPU job)."""
    from azure.ai.ml import command
    from azure.ai.ml.entities import UserIdentityConfiguration, ManagedIdentityConfiguration
    ident = UserIdentityConfiguration() if identity == "user" else ManagedIdentityConfiguration()
    cmd = (f"python chain.py --store ${{{{outputs.store}}}} --phases {phases} --max_gpu_hours {max_gpu_hours} "
           f"--identity {identity}" + (" --restart" if fresh else ""))
    job = command(code=code_dir, command=cmd, outputs={"store": _store_output()},
                  environment=f"{ENV_NAME}@latest", compute=GPU_CLUSTER, experiment_name=EXPERIMENT,
                  display_name=f"{CHAIN_PREFIX}-{phases.replace(',', '-')}", identity=ident,
                  environment_variables={"PYTHONUNBUFFERED": "1", "TMPDIR": "/tmp"})
    return ml.jobs.create_or_update(job)


def submit_bench(ml):
    from azure.ai.ml import command
    job = command(code=CODE_DIR, command="python bench.py --store ${{outputs.store}}",
                  outputs={"store": _store_output()}, environment=f"{ENV_NAME}@latest", compute=GPU_CLUSTER,
                  experiment_name=EXPERIMENT, display_name="moe-diloco-bench",
                  environment_variables={"PYTHONUNBUFFERED": "1", "TMPDIR": "/tmp"})
    j = ml.jobs.create_or_update(job)
    print(f"submitted {j.name}  {j.studio_url}")


def chain_setup(ml):
    c = ml.compute.get(GPU_CLUSTER)
    print(f"cluster {c.name}: size={c.size} tier={getattr(c, 'tier', '?')} min={c.min_instances} "
          f"max={c.max_instances} identity={getattr(c, 'identity', None)}")
    if c.max_instances != 1:
        c.max_instances = 1
        ml.compute.begin_update(c).result()
        print("max_instances set to 1 (the queued successor link then waits instead of running in parallel)")
    print("Auth used INSIDE the job: --identity user (default) submits successors on your behalf; "
          "if chain-status later shows auth=FAILED, use --identity managed and give the cluster's managed identity "
          "the 'AzureML Data Scientist' role on the workspace.")


def chain_start(ml, phases, max_gpu_hours, identity):
    st = _read_state()
    if st and st.get("status") == "running" and time.time() - st.get("holder_hb", 0) < 600:
        print(f"chain already running (holder {st.get('holder')}); nothing submitted")
        return
    j = submit_chain_link(ml, phases, max_gpu_hours, identity, fresh=True)
    print(f"chain started: {j.name}  {j.studio_url}\nYou can now STOP the CPU compute instance.")


def _read_state():
    p = os.path.join(LOCAL_STORE, "chain", "state.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    return {}


def chain_status(ml):
    st = _read_state()
    if st:
        age = (time.time() - st.get("holder_hb", 0)) / 60
        keys = ["status", "phases", "holder", "successor", "auth", "links", "no_progress_links", "gpu_hours",
                "current_run", "last_error", "stop_reason"]
        for k in keys:
            if k in st:
                v = st[k]
                print(f"{k:18s} {round(v, 2) if isinstance(v, float) else v}")
        print(f"{'heartbeat':18s} {age:.1f} min ago")
        log_p = os.path.join(LOCAL_STORE, "chain", "chain_log.jsonl")
        if os.path.exists(log_p):
            print("\nlast events:")
            for line in open(log_p).readlines()[-8:]:
                r = json.loads(line)
                print(" ", time.strftime("%m-%d %H:%M", time.localtime(r["t"])), r["msg"])
    else:
        print("(store not mounted here or chain never started) - job list only:")
    print("\nrecent chain jobs:")
    n = 0
    for j in ml.jobs.list():
        if (j.display_name or "").startswith(CHAIN_PREFIX):
            print(f"  {j.name:40s} {j.status}")
            n += 1
            if n >= 8:
                break


def chain_stop(ml):
    if os.path.isdir(LOCAL_STORE):
        p = os.path.join(LOCAL_STORE, "chain", "STOP")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(str(time.time()))
        print("STOP file written: the running link checkpoints, cancels its queued successor and ends (<=2 min).")
    else:
        print("store not mounted here: cancelling chain jobs directly (last <=15 min of training since the "
              "latest checkpoint is lost)")
        for j in ml.jobs.list():
            if (j.display_name or "").startswith(CHAIN_PREFIX) and j.status in ACTIVE:
                ml.jobs.begin_cancel(j.name)
                print("  cancelled", j.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["env", "chain-setup", "chain-start", "chain-status", "chain-stop", "submit"])
    ap.add_argument("--phases", default="pilot,main")
    ap.add_argument("--phase", default="bench")
    ap.add_argument("--max_gpu_hours", type=float, default=0.0)
    ap.add_argument("--identity", default="user", choices=["user", "managed"])
    a = ap.parse_args()
    ml = client()
    if a.cmd == "env":
        ensure_env(ml)
    elif a.cmd == "chain-setup":
        chain_setup(ml)
    elif a.cmd == "chain-start":
        chain_start(ml, a.phases, a.max_gpu_hours, a.identity)
    elif a.cmd == "chain-status":
        chain_status(ml)
    elif a.cmd == "chain-stop":
        chain_stop(ml)
    elif a.cmd == "submit":
        if a.phase != "bench":
            raise SystemExit("training phases run through the chain: use chain-start")
        submit_bench(ml)
