# Sync MoE Layers in Lockstep with Shared Layers

**The Cost of DiLoCo-Style Data Parallelism in Distributed MoE Training**

Code and data for a controlled study of what DiLoCo-style low-communication training does to Mixture-of-Experts
(MoE) language models. Workers train independently for `H` steps and are merged only at each sync. We measure what
this costs an MoE beyond what it costs a matched dense model, and whether routers, load balance and expert roles
survive repeated merging.

**Main takeaway:** MoE models handle DiLoCo-style training almost as well as dense models. The one rule that matters is
to sync the MoE layers on the same schedule as the shared layers, and to save bandwidth by syncing *everything* less
often.

---

## Key findings

| Finding | Result |
|---|---|
| Small, stable MoE-specific cost | MoE pays only **+0.019 to +0.033** more validation loss than a matched dense model, in all 11 comparisons. It does not grow from `H=16` to `H=256`. |
| Robust | Holds across 2 seeds, 2 load-balancing methods, 2 and 4 workers, and outer learning rates 0.4–1.0 (+0.022 to +0.030). |
| Routers stay aligned | Workers pick the same top-2 experts for **94–97%** of tokens late in training. |
| Merging is safe | Merged-model load balance matches the workers'; expert specialization is unchanged (0.42–0.44 vs 0.41–0.42 synchronous). |
| One clear failure | Syncing MoE layers **4× less often** than the shared layers raises the gap from 0.252 to 0.465 (`H=64`) and from 0.387 to **1.335** (`H=256`). It is worse than syncing everything less often, even while sending more data. |
| Router fixes not needed | Syncing the router 4× more often, token-weighted expert merging, and local vs averaged balancing bias all change loss by ≤ 0.007. |

Setup: Qwen3-MoE-style model, about 78M total / 17M active parameters (8 experts, top-2), trained from scratch on
FineWeb-Edu. 35 runs, K = 2 or 4 simulated workers on one NVIDIA T4, about 140 GPU-hours in total.

---

## Repository layout

```
DiLoCoMoE_Parallelism/
├── code/                      # full training + evaluation pipeline
├── results/
│   ├── raw_outputs/           # final result printouts from the study
│   ├── csv/                   # the same results as tidy CSVs
│   └── build_csv.py           # raw_outputs -> csv (pure parsing)
└── paper_build/
    ├── paper_numbers.py       # every number used in the paper
    ├── make_figures.py        # -> figures/fig1..fig5 (PDF)
    ├── make_tables.py         # -> figures/tab1..tab7 (PDF)
    └── figures/               # generated paper figures and tables
```

### `code/`

| File | Purpose |
|---|---|
| `config.py` | Model presets (S/M/L), run settings, per-group sync periods |
| `model.py` | Qwen3-MoE-style decoder (RoPE, GQA, QK-norm, SwiGLU experts); auxiliary-loss and auxiliary-loss-free balancing; dense control |
| `data_prep.py` | Resumable FineWeb-Edu tokenization (GPT-2 BPE) → `train.bin`, `val.bin`, `buckets.npy` |
| `data.py` | Seeded per-worker token streams with exact resume; fixed evaluation and probe sets |
| `diloco_trainer.py` | Simulated K-worker DiLoCo on one GPU; separate sync schedules for shared layers / router / MoE layers; token-weighted merging; 15-minute checkpoints with mid-step resume; OOM retry |
| `storage.py` | Background checkpoint upload, atomic writes, fallback to the previous checkpoint |
| `grid.py` | All 35 runs: phases `pilot` (4), `main` (31, includes pilot), `olr` (4) |
| `bench.py` | Picks the largest model that fits the GPU → `plan.json` |
| `chain.py` | Self-healing Azure ML job chain: each GPU job keeps its own successor queued, so no other machine has to stay on |
| `submit_jobs.py` | Environment build, bench job, `chain-setup` / `chain-start` / `chain-status` / `chain-stop` |
| `run_queue.py` | Data staging helper (also a stand-alone queue runner) |
| `metrics.py`, `cpu_eval.py` | Router agreement, JS divergence, expert imbalance (MaxVio), specialization (normalized MI); validation scoring |
| `analyze.py` | Summary CSVs, diagnostic plots, pilot decision gate |
| `paper_digest.py` | Final result tables (sections A–H) and a results bundle |
| `outer_lr_report.py` | Outer-learning-rate check report |
| `progress.py` | Read-only progress check while training runs |
| `export_raw_results.py` | Packages all per-run logs from the store |
| `smoke_test.py` | CPU test of every code path, including bit-exact resume |
| `moe_diloco_orchestrator.ipynb` | Notebook with one cell per pipeline step |
| `conda.yaml`, `.amlignore` | GPU job environment; job upload filter |

---

## Requirements

- Python 3.10
- PyTorch 2.3 (CUDA 11.8 for GPU jobs; the CPU build is enough for the smoke test)
- `numpy<2`, `tiktoken`, `datasets`, `pandas`, `matplotlib`
- For Azure ML runs: `azure-ai-ml`, `azure-identity`, and an Azure ML workspace with a GPU cluster
- For rebuilding paper tables: `pdflatex`, Ghostscript (`gs`), `pypdf`

```bash
pip install torch==2.3.1 "numpy<2" tiktoken datasets pandas matplotlib azure-ai-ml azure-identity
```

---

## Configuration

No account IDs or keys are stored in the code. Set these environment variables before using `submit_jobs.py`:

```bash
export AZ_SUBSCRIPTION_ID=<subscription id>
export AZ_RESOURCE_GROUP=<resource group>
export AZ_WORKSPACE=<Azure ML workspace>
export AZ_GPU_CLUSTER=<GPU cluster name>
export AZ_STORE_REL=Users/<you>/moe_diloco_store   # path inside the workspace file share
export HF_TOKEN=<optional Hugging Face token>       # only if you hit rate limits
```

Sign-in uses `az login` (`DefaultAzureCredential`). Inside jobs, the chain uses your on-behalf-of identity or the
cluster's managed identity. In the notebook, replace `<USER>` with your workspace user folder.

---

## Running the pipeline

Run the steps in order, from the `code/` folder. `STORE` is the permanent store folder
(`/home/azureuser/cloudfiles/code/$AZ_STORE_REL` on an Azure ML compute instance).

| # | Where | Command | Produces |
|---|---|---|---|
| 1 | CPU | `python smoke_test.py --out $STORE/smoke` | must print `SMOKE TEST PASSED` |
| 2 | CPU | `python data_prep.py --out $STORE/data --train_tokens 1000000000 --val_tokens 10000000` | `data/` (resumable) |
| 3 | GPU job | `python submit_jobs.py env` then `python submit_jobs.py submit --phase bench` | `plan.json` |
| 4 | GPU chain | `python submit_jobs.py chain-setup` then `python submit_jobs.py chain-start --phases pilot,main` | `runs/` (31 runs), `analysis/report_*.txt` |
| 5 | GPU chain | `python submit_jobs.py chain-start --phases olr --max_gpu_hours 150` | `runs/` (4 outer-lr runs) |
| 6 | CPU | `python paper_digest.py --store $STORE` | result tables A–H, `analysis/paper_digest.csv` |
| 7 | CPU | `python outer_lr_report.py --store $STORE` | outer-lr table |
| 8 | CPU | `python export_raw_results.py --store $STORE` | `raw_results_export.zip` with all per-run logs |

After step 4 starts, you can shut down the CPU instance. The GPU chain checkpoints every 15 minutes, survives Spot
evictions, queues its own successor, scores each finished run, and stops when all runs are done.

Check progress at any time:

```bash
python submit_jobs.py chain-status
python progress.py --store $STORE --phase main
```

Stop or restart:

```bash
python submit_jobs.py chain-stop
python submit_jobs.py chain-start --phases pilot,main   # finished runs are skipped, others resume
```

### How workers are simulated

DiLoCo workers do not communicate between syncs, so the K workers train one after another on a single GPU and are then
merged. This gives the same result as running them in parallel; only the wall-clock time differs. No wall-clock or
network measurements are reported.

---

## Experiment grid

| Group | What is varied | Runs |
|---|---|---|
| Synchronous baselines | MoE (aux loss, 2 seeds), MoE (aux-free), dense (2 seeds), MoE and dense with 2 workers | 7 |
| Sync interval | MoE with aux loss, `H = 16, 64, 256`; seed-1 repeats at 64 and 256 | 5 |
| Balancing method | Aux-free bias averaged (`H = 16, 64, 256`) or kept local (`H = 64, 256`) | 5 |
| Dense DiLoCo | `H = 16, 64, 256`; seed-1 repeat at 256 | 4 |
| Sync schedule | Router 4× more often, or MoE layers 4× less often (`H = 64, 256`) | 4 |
| Expert merge | Token-count-weighted expert averaging (`H = 64, 256`) | 2 |
| Two workers | MoE and dense, `K = 2`, `H = 64, 256` | 4 |
| Outer learning rate | MoE and dense at `H = 64`, outer lr 0.4 and 1.0 | 4 |
| **Total** | | **35** |

Run names follow `S_<model>_<mode>_K<workers>[_H<interval>_<schedule>_<merge>][_olr<lr>]_s<seed>`.

---

## Results and paper figures

Rebuild the CSVs and the paper's figure and table PDFs without the training store:

```bash
cd results && python build_csv.py
cd ../paper_build && python make_figures.py && python make_tables.py
```

| Paper element | Source |
|---|---|
| Tables 1–2 (setup, runs) | `code/config.py`, `code/grid.py`, `results/raw_outputs/run_status_and_data.txt` |
| Table 3, Figure 1 (cost vs interval, MoE extra cost) | `results/csv/A_all_runs.csv`, `B_moe_penalty.csv`, `E_two_vs_four_workers.csv` |
| Figure 2 (router agreement) | `results/csv/G_routing_curves.csv`, `A_all_runs.csv` |
| Table 4, Figure 3 (sync schedules, data sent) | `results/csv/C_schedules_merge_bias.csv` |
| Table 5, Figure 4 (balance, specialization) | `results/csv/A_all_runs.csv`, `F_merge_imbalance_spikes.csv`, `G_routing_curves.csv` |
| Table 6, Figure 5 (outer learning rate) | `results/csv/I_outer_lr_check.csv` |
| Table 7 (seed noise) | `results/csv/D_seed_noise.csv` |

### Column glossary (`A_all_runs.csv`)

| Column | Meaning |
|---|---|
| `val` | Final validation loss on 8,192 held-out sequences |
| `gap` | `val` minus the matching fully synchronous run |
| `moe_pen` | MoE gap minus dense gap at the same workers, interval and seed |
| `agree` | Share of top-2 expert choices workers make in common before merges (second half of training) |
| `js` | Jensen–Shannon divergence between workers' router probabilities |
| `mv_w`, `mv_post` | Expert imbalance (MaxVio) of workers / merged model on the probe set |
| `mv_final` | Imbalance of the final model on 256 held-out sequences |
| `mi` | Expert specialization (normalized mutual information) |
| `merge_gap` | Merged-model probe loss minus the workers' average (negative = merging helps) |
| `cos_*`, `drift_*` | Alignment of worker updates and distance from the shared copy, per weight group |
| `comm_GB_per_worker` | Data each worker sends over a run (32-bit) |

Full per-run logs (`metrics.jsonl`, `eval_cpu.jsonl`, `routing_cpu.jsonl`) are produced in the store and can be
packaged with `export_raw_results.py`. Checkpoints, snapshots and tokenized data are not included because of their
size; `data_prep.py` recreates the data from FineWeb-Edu.

---

## Limitations

- One model size (78M total / 17M active parameters, 8 experts), about 400M tokens per run.
- Workers are simulated on one GPU; no wall-clock or network measurements.
- Second seeds only for the key comparisons.
- Three outer learning rates tested at one interval.
- All workers draw from the same data distribution.

---


## Contact

Esther Xin — yixin@microsoft.com
