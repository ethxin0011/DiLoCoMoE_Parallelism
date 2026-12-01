"""Qwen3-MoE-style decoder LM (RoPE, GQA, QK-norm, SwiGLU, fine-grained top-k experts, normalized top-k weights).

Experts run as ONE padded batched matmul per projection (dropless, capacity = max expert load in the batch),
which is far faster on a T4 than a Python loop over experts.
"""
import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelCfg


def amp_ctx(dev_type, enabled):
    """fp16 autocast on CUDA only; a no-op context on CPU (CPU autocast does not support fp16)."""
    if enabled and dev_type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def no_amp(dev_type):
    """Force fp32 inside an fp16 CUDA autocast region; no-op otherwise."""
    if dev_type == "cuda" and torch.is_autocast_enabled():
        return torch.autocast("cuda", enabled=False)
    return nullcontext()


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def rope_cache(T, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x: [B,h,T,hd]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d, self.nh, self.nkv = cfg.d_model, cfg.n_heads, cfg.n_kv_heads
        self.hd = d // self.nh
        self.q = nn.Linear(d, self.nh * self.hd, bias=False)
        self.kv = nn.Linear(d, 2 * self.nkv * self.hd, bias=False)
        self.proj = nn.Linear(self.nh * self.hd, d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.nh, self.hd)
        k, v = self.kv(x).view(B, T, 2, self.nkv, self.hd).unbind(2)
        q = apply_rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = apply_rope(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if self.nkv != self.nh:
            r = self.nh // self.nkv
            k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, self.nh * self.hd))


class DenseFFN(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoEFFN(nn.Module):
    """Parameter names: router.weight (group 'router'), experts_w1/w3/w2 (group 'expert')."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d, ff, E = cfg.d_model, cfg.d_ff_expert, cfg.n_experts
        self.E, self.k = E, cfg.top_k
        self.balance, self.aux_coef, self.z_coef = cfg.balance, cfg.aux_coef, cfg.z_coef
        self.router = nn.Linear(d, E, bias=False)
        self.experts_w1 = nn.Parameter(torch.empty(E, d, ff))
        self.experts_w3 = nn.Parameter(torch.empty(E, d, ff))
        self.experts_w2 = nn.Parameter(torch.empty(E, ff, d))
        self.register_buffer("lb_bias", torch.zeros(E))
        self.step_counts = None
        self.aux = None
        self.capture = False
        self.cap = None

    def forward(self, x):
        B, T, D = x.shape
        h = x.reshape(-1, D)
        N = h.shape[0]
        with no_amp(h.device.type):                       # router in fp32
            logits = F.linear(h.float(), self.router.weight.float())
            probs = logits.softmax(-1)
            sel = probs + self.lb_bias if self.balance == "free" else probs
            topi = sel.topk(self.k, dim=-1).indices
            topw = probs.gather(-1, topi)
            topw = topw / topw.sum(-1, keepdim=True).clamp_min(1e-9)
            counts = torch.bincount(topi.flatten(), minlength=self.E)
            aux = logits.new_zeros(())
            if self.balance == "aux":
                f = counts.float() / counts.sum()
                aux = aux + self.aux_coef * self.E * (f * probs.mean(0)).sum()
            aux = aux + self.z_coef * torch.logsumexp(logits, -1).pow(2).mean()
        self.aux = aux
        if self.training:
            c = counts.detach().float()
            self.step_counts = c if self.step_counts is None else self.step_counts + c
        if self.capture:
            self.cap = (topi.detach().to(torch.uint8).cpu(), probs.detach().half().cpu())

        # ---- dropless padded batched experts ----
        flat_e = topi.reshape(-1)                                   # [N*k]
        order = torch.argsort(flat_e, stable=True)
        se = flat_e[order]
        starts = torch.cumsum(counts, 0) - counts
        pos = torch.arange(se.numel(), device=h.device) - starts[se]
        C = int(counts.max().item())
        slot = se * C + pos                                         # row in the [E*C] padded buffer
        tok = order // self.k
        xin = h.new_zeros(self.E * C, D).index_copy(0, slot, h[tok]).view(self.E, C, D)
        a = torch.bmm(xin, self.experts_w1)
        b = torch.bmm(xin, self.experts_w3)
        y = torch.bmm(F.silu(a) * b, self.experts_w2).reshape(self.E * C, D)
        yo = y[slot].float() * topw.reshape(-1)[order].unsqueeze(-1)
        out = torch.zeros(N, D, device=h.device, dtype=torch.float32).index_add_(0, tok, yo)
        return out.view(B, T, D)


class Block(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = MoEFFN(cfg) if cfg.arch == "moe" else DenseFFN(cfg.d_model, cfg.d_ff_dense)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.ffn(self.norm2(x))


class LM(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self._rope = None
        self._init()

    def _init(self):
        std, out_std = 0.02, 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for n, p in self.named_parameters():
            if p.dim() < 2:
                continue
            is_out = n.endswith("proj.weight") or n.endswith("w2.weight") or n.endswith("experts_w2")
            nn.init.normal_(p, mean=0.0, std=out_std if is_out else std)

    def _rope_for(self, T, device):
        if self._rope is None or self._rope[0].shape[0] < T or self._rope[0].device != device:
            self._rope = rope_cache(max(T, self.cfg.seq_len), self.cfg.d_model // self.cfg.n_heads,
                                    self.cfg.rope_theta, device)
        return self._rope[0][:T], self._rope[1][:T]

    def hidden(self, idx):
        cos, sin = self._rope_for(idx.shape[1], idx.device)
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.norm_f(x)

    def forward(self, idx):
        return F.linear(self.hidden(idx), self.tok_emb.weight)   # tied head

    def loss(self, idx, targets, chunk=2048):
        """Cross-entropy computed in token chunks so the full [tokens x vocab] fp32 matrix never exists."""
        h = self.hidden(idx).reshape(-1, self.cfg.d_model)
        t = targets.reshape(-1)
        tot = h.new_zeros((), dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            lg = F.linear(h[i:i + chunk], self.tok_emb.weight)
            tot = tot + F.cross_entropy(lg.float(), t[i:i + chunk], reduction="sum")
        return tot / t.numel()

    # ---------------- MoE helpers ----------------
    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, MoEFFN)]

    def aux_loss(self):
        layers = self.moe_layers()
        if not layers:
            return torch.zeros((), device=self.tok_emb.weight.device)
        return sum(l.aux for l in layers)

    def pop_step_counts(self):
        out = []
        for l in self.moe_layers():
            out.append(l.step_counts if l.step_counts is not None else torch.zeros(l.E, device=l.lb_bias.device))
            l.step_counts = None
        return out

    def reset_step_counts(self):
        for l in self.moe_layers():
            l.step_counts = None

    @torch.no_grad()
    def update_bias(self, counts, lr):
        for l, c in zip(self.moe_layers(), counts):
            l.lb_bias.add_(lr * torch.sign(c.mean() - c))

    def set_capture(self, flag):
        for l in self.moe_layers():
            l.capture = flag
            if not flag:
                l.cap = None


def param_group_of(name):
    if ".router." in name:
        return "router"
    if ".experts_" in name:
        return "expert"
    return "dense"


def count_params(model: LM):
    cfg = model.cfg
    total = sum(p.numel() for p in model.parameters())
    emb = model.tok_emb.weight.numel()
    expert = sum(p.numel() for n, p in model.named_parameters() if ".experts_" in n)
    active_expert = expert * cfg.top_k // cfg.n_experts if cfg.arch == "moe" else 0
    non_emb_active = total - emb - expert + active_expert
    return {"total": total, "embedding": emb, "expert_total": expert,
            "active_non_embedding": non_emb_active, "active_incl_head": non_emb_active + emb}
