"""Configuration for the MoE x DiLoCo study (torch-free so CPU / Azure tooling can import it)."""
from dataclasses import dataclass, field, asdict
from math import gcd
import json

# Qwen3-MoE-style architectures (RoPE, GQA, QK-norm, SwiGLU fine-grained experts, normalized top-k, no shared expert).
# GPT-2 BPE (50k vocab) is used instead of Qwen3's 151k vocab: at this scale a 151k head would cost ~3x the compute.
PRESETS = {
    #       d_model layers heads kv  experts topk d_ff_expert
    "S": dict(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, n_experts=8, top_k=2, d_ff_expert=1024),   # ~80M total
    "M": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=4, n_experts=16, top_k=2, d_ff_expert=768),   # ~180M total
    "L": dict(d_model=640, n_layers=10, n_heads=10, n_kv_heads=5, n_experts=16, top_k=2, d_ff_expert=1024),  # ~360M total
}


@dataclass
class ModelCfg:
    vocab_size: int = 50257
    seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    arch: str = "moe"          # moe | dense
    n_experts: int = 16
    top_k: int = 2
    d_ff_expert: int = 768
    rope_theta: float = 10000.0
    balance: str = "aux"       # aux | free | none   (free = aux-loss-free bias balancing, DeepSeek-V3 style)
    aux_coef: float = 0.01
    z_coef: float = 1e-3
    bias_lr: float = 1e-3

    @property
    def d_ff_dense(self) -> int:  # dense FFN matched to the MoE's *active* FFN size
        return self.top_k * self.d_ff_expert

    @staticmethod
    def from_preset(name, **kw):
        d = dict(PRESETS[name])
        d.update(kw)
        return ModelCfg(**d)


def _round_up(x, m):
    return ((x + m - 1) // m) * m


@dataclass
class RunCfg:
    name: str = "debug"
    preset: str = "M"
    model: ModelCfg = field(default_factory=ModelCfg)
    mode: str = "diloco"        # diloco | sync (fully synchronous baseline, same tokens)
    K: int = 4
    H: int = 64
    sched: str = "all"          # all | router_fast (router every H/4) | expert_slow (MoE layers every 4H)
    expert_merge: str = "uniform"  # uniform | token (per-expert token-count-weighted)
    bias_merge: str = "avg"     # avg | local (only for balance == free)
    seed: int = 0
    total_steps: int = 6144     # inner steps per worker
    batch_seqs: int = 32        # sequences per worker per inner step (math); micro_bsz only changes memory use
    micro_bsz: int = 8          # runtime micro-batch (auto-halved on OOM; does not change the math)
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup: int = 300
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    outer_lr: float = 0.7
    outer_momentum: float = 0.9
    probe_seqs: int = 32        # fixed probe set; routing captures are dumped and analysed on CPU
    metrics_every_min: int = 256
    snapshot_every_min: int = 1024   # global-model snapshots for evaluation
    ckpt_minutes: float = 15.0
    park_workers: bool = False  # keep idle workers + their AdamW states in CPU RAM (needed for preset L)
    amp: bool = True

    # ---------------- schedule ----------------
    def periods(self):
        if self.mode == "sync":
            return {}
        p = {"dense": self.H}
        if self.model.arch == "moe":
            p["router"] = max(1, self.H // 4) if self.sched == "router_fast" else self.H
            p["expert"] = 4 * self.H if self.sched == "expert_slow" else self.H
        return p

    def max_period(self):
        p = self.periods()
        return max(p.values()) if p else 1

    def metrics_every(self):
        mp = self.max_period()
        return _round_up(max(self.metrics_every_min, mp), mp)

    def snapshot_every(self):
        mp = self.max_period()
        return _round_up(max(self.snapshot_every_min, mp), mp)

    def tick(self):
        if self.mode == "sync":
            return gcd(gcd(32, self.metrics_every()), self.snapshot_every())
        g = 0
        for v in self.periods().values():
            g = gcd(g, v)
        return g

    def n_workers(self):
        return self.K if self.mode == "diloco" else 1

    def tokens_total(self):
        return self.total_steps * self.batch_seqs * self.K * self.model.seq_len

    def validate(self):
        assert self.mode in ("diloco", "sync")
        assert self.model.arch in ("moe", "dense")
        assert self.model.balance in ("aux", "free", "none")
        assert self.batch_seqs % self.micro_bsz == 0
        mp = self.max_period()
        assert self.total_steps % mp == 0, f"total_steps must be a multiple of max period {mp}"
        assert self.total_steps % self.tick() == 0
        for v in self.periods().values():
            assert mp % v == 0
        return self

    # ---------------- io ----------------
    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        m = ModelCfg(**d.pop("model"))
        return RunCfg(model=m, **d)

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
