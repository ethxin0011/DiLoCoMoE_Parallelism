"""Token streams over uint16 memmaps. One seeded stream per worker; RNG state is checkpointed (exact resume)."""
import os
import numpy as np
import torch


class TokenStream:
    def __init__(self, path, seq_len, seed, stream_id):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.rng = np.random.default_rng([int(seed), int(stream_id), 1234])

    def next_batch(self, bsz, pin=False):
        hi = len(self.data) - self.seq_len - 1
        ix = np.sort(self.rng.integers(0, hi, size=bsz))   # sorted reads are friendlier to the page cache
        arr = np.stack([np.asarray(self.data[i:i + self.seq_len + 1]) for i in ix]).astype(np.int64)
        t = torch.from_numpy(arr)
        return t.pin_memory() if pin else t

    def state(self):
        return self.rng.bit_generator.state

    def set_state(self, s):
        self.rng.bit_generator.state = s


def fixed_sequences(path, seq_len, n_seqs, start_frac=0.0, end_frac=1.0):
    """Deterministic evenly spaced sequences from val.bin. Regions: eval [0, 0.8), GPU probe [0.9, 1.0)."""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    hi = len(data) - seq_len - 1
    start, end = int(hi * start_frac), int(hi * end_frac)
    span = max(1, (end - start) // max(1, n_seqs))
    ix = [start + i * span for i in range(n_seqs)]
    arr = np.stack([np.asarray(data[i:i + seq_len + 1]) for i in ix]).astype(np.int64)
    return torch.from_numpy(arr)


def load_buckets(data_dir, vocab_size):
    p = os.path.join(data_dir, "buckets.npy")
    if os.path.exists(p):
        b = np.load(p).astype(np.int64)
        return torch.from_numpy(b), int(b.max()) + 1
    return torch.from_numpy(np.arange(vocab_size) % 256), 256
