"""Routing metrics computed on CPU from capture files (numpy only).

pre-merge  : pairwise top-k agreement and JS divergence between workers, worker MaxVio, worker specialization (MI)
post-merge : merged-model MaxVio, MI, agreement of merged routing with each worker
"""
import itertools
import numpy as np


def _onehot(topi, E):                     # topi [N,k] -> bool [N,E]
    oh = np.zeros((topi.shape[0], E), dtype=bool)
    np.put_along_axis(oh, topi.astype(np.int64), True, axis=1)
    return oh


def agreement(a, b, E):
    k = a.shape[1]
    return float((_onehot(a, E) & _onehot(b, E)).sum(1).mean() / k)


def js_div(p, q, eps=1e-8):
    p = np.clip(p.astype(np.float32), eps, None)
    q = np.clip(q.astype(np.float32), eps, None)
    m = 0.5 * (p + q)
    return float((0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)).mean())


def max_vio(topi, E):
    c = np.bincount(topi.reshape(-1).astype(np.int64), minlength=E).astype(np.float64)
    return float(c.max() / max(c.mean(), 1e-9) - 1.0)


def norm_mi(top1, bucket_ids, E, nb):
    joint = np.zeros((E, nb))
    np.add.at(joint, (top1.astype(np.int64), bucket_ids), 1.0)
    joint /= joint.sum()
    pe, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    mi = (joint[nz] * np.log(joint[nz] / (pe @ pb)[nz])).sum()
    pe = pe[pe > 0]
    he = -(pe * np.log(pe)).sum()
    return float(mi / max(he, 1e-9))


def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def layer_stats(topi_L, buckets_tok, E, nb):
    """topi_L: [L,N,k]."""
    return ([max_vio(topi_L[l], E) for l in range(topi_L.shape[0])],
            [norm_mi(topi_L[l][:, 0], buckets_tok, E, nb) for l in range(topi_L.shape[0])])


def pre_merge(cap, buckets_tok, E, nb):
    K = len([k for k in cap.files if k.endswith("_topi")])
    tops = [cap[f"w{k}_topi"] for k in range(K)]
    probs = [cap[f"w{k}_probs"] for k in range(K)]
    L = tops[0].shape[0]
    agree, js = [], []
    for l in range(L):
        pairs = list(itertools.combinations(range(K), 2))
        agree.append(_mean([agreement(tops[i][l], tops[j][l], E) for i, j in pairs]))
        js.append(_mean([js_div(probs[i][l], probs[j][l]) for i, j in pairs]))
    mv = np.mean([layer_stats(t, buckets_tok, E, nb)[0] for t in tops], 0)
    mi = np.mean([layer_stats(t, buckets_tok, E, nb)[1] for t in tops], 0)
    return {"agree_pre": _mean(agree), "js_pre": _mean(js), "maxvio_workers": _mean(mv), "mi_workers": _mean(mi),
            "agree_pre_layers": agree, "maxvio_workers_layers": list(map(float, mv))}, tops


def post_merge(cap, buckets_tok, E, nb, worker_tops=None):
    g = cap["g_topi"]
    mv, mi = layer_stats(g, buckets_tok, E, nb)
    out = {"maxvio_post": _mean(mv), "mi_post": _mean(mi), "maxvio_post_layers": mv, "mi_post_layers": mi}
    if worker_tops:
        out["agree_post_vs_workers"] = _mean([_mean([agreement(g[l], t[l], E) for t in worker_tops])
                                              for l in range(g.shape[0])])
    return out
