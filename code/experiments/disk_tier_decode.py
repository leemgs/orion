#!/usr/bin/env python3
"""Two-tier decode of a real language model: RAM (fast tier) and disk (slow tier).

Exploratory measurement of the two-ratio framework on real LLM decoding with a
real slow tier. It is NOT the preregistered confirmatory campaign (which needs
accelerators and production serving stacks); see
``paper/submission/disk_tier_protocol.md`` for the protocol, which fixed the
predictions before any measurement.

What is measured
----------------
GPT-2 medium (24 transformer blocks, real released weights) decodes one token per
step for a batch of sequences. The embedding tables stay in RAM. Each transformer
block is either *pinned* (resident in RAM) or *streamed*: read from its own file
on disk, with ``O_DIRECT`` so that the guest page cache is bypassed, into an
aligned buffer that the compute then uses in place.

* ``R_C``  = C_fast / W with W = all weights + KV cache and C_fast = embeddings +
  pinned blocks + KV cache (the reporting contract's definitions).
* ``T_comp``     = step time with every block resident (isolated compute).
* ``T_transfer`` = time to read exactly the streamed blocks with no compute
  (isolated transfer); ``B_slow = D / T_transfer``.
* ``R_B``  = T_comp / T_transfer. Batch size moves T_comp (compute scales with
  the batch, the streamed bytes do not); the pinned fraction moves R_C and D.

Policies run at the same operating point (same pinned set, same batch):
* ``sync``    -- read each streamed block, then compute it (no overlap);
* ``overlap`` -- double-buffered: a background thread reads the next streamed
  block while the current block (or a pinned block) is computed.
* ``resident``-- every block resident; a reference, not an offloading policy.

Nothing here is simulated or fitted: every number is a ``perf_counter`` timing
of a real forward pass or a real read.
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import platform
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALIGN = 4096
DTYPE_BYTES = 4  # float32

# Parameter order inside one block file (GPT-2 Conv1D weights are (in, out)).
BLOCK_PARAMS = [
    ("ln_1.weight", lambda d: (d,)), ("ln_1.bias", lambda d: (d,)),
    ("attn.c_attn.weight", lambda d: (d, 3 * d)), ("attn.c_attn.bias", lambda d: (3 * d,)),
    ("attn.c_proj.weight", lambda d: (d, d)), ("attn.c_proj.bias", lambda d: (d,)),
    ("ln_2.weight", lambda d: (d,)), ("ln_2.bias", lambda d: (d,)),
    ("mlp.c_fc.weight", lambda d: (d, 4 * d)), ("mlp.c_fc.bias", lambda d: (4 * d,)),
    ("mlp.c_proj.weight", lambda d: (4 * d, d)), ("mlp.c_proj.bias", lambda d: (d,)),
]


def _torch():
    import torch
    return torch


def block_layout(d: int) -> tuple[dict, int, int]:
    """(name -> (offset_elems, shape), payload_bytes, padded_bytes) for one block."""
    layout, off = {}, 0
    for name, shape_fn in BLOCK_PARAMS:
        shape = shape_fn(d)
        layout[name] = (off, shape)
        off += int(np.prod(shape))
    payload = off * DTYPE_BYTES
    padded = (payload + ALIGN - 1) // ALIGN * ALIGN
    return layout, payload, padded


def block_views(flat, layout: dict) -> dict:
    """Named tensor views onto a flat float32 tensor (no copy)."""
    out = {}
    for name, (off, shape) in layout.items():
        n = int(np.prod(shape))
        out[name] = flat[off:off + n].view(*shape)
    return out


def aligned_buffer(nbytes: int):
    """Page-aligned anonymous buffer (required for O_DIRECT) and a flat tensor on it."""
    torch = _torch()
    mm = mmap.mmap(-1, nbytes)
    flat = torch.frombuffer(mm, dtype=torch.float32)
    return mm, flat


def open_direct(path: Path) -> tuple[int, bool]:
    """Open for reading with O_DIRECT; fall back to cached reads (reported)."""
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT), True
    except OSError:
        return os.open(path, os.O_RDONLY), False


def read_into(fd: int, mm: mmap.mmap, nbytes: int, direct: bool) -> int:
    n = os.preadv(fd, [memoryview(mm)[:nbytes]], 0)
    if not direct:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    if n != nbytes:
        raise IOError(f"short read: {n} of {nbytes} bytes")
    return n


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class GPT2Config:
    n_layer: int
    n_embd: int
    n_head: int
    vocab: int
    n_positions: int


def prepare_store(safetensors_path: Path, config_path: Path, out_dir: Path) -> GPT2Config:
    """Split the checkpoint into per-block files (the slow tier) plus an
    embedding file kept in RAM. The block files are padded to the I/O alignment."""
    torch = _torch()
    from safetensors import safe_open
    cfg_json = json.loads(config_path.read_text())
    cfg = GPT2Config(cfg_json["n_layer"], cfg_json["n_embd"], cfg_json["n_head"],
                     cfg_json["vocab_size"], cfg_json["n_positions"])
    layout, payload, padded = block_layout(cfg.n_embd)
    out_dir.mkdir(parents=True, exist_ok=True)
    with safe_open(str(safetensors_path), framework="pt") as f:
        keys = set(f.keys())
        prefix = "transformer." if any(k.startswith("transformer.") for k in keys) else ""
        for i in range(cfg.n_layer):
            flat = torch.zeros(padded // DTYPE_BYTES, dtype=torch.float32)
            for name, (off, shape) in layout.items():
                t = f.get_tensor(f"{prefix}h.{i}.{name}").to(torch.float32)
                assert tuple(t.shape) == tuple(shape), (name, t.shape, shape)
                flat[off:off + t.numel()] = t.reshape(-1)
            with open(out_dir / f"block_{i:02d}.bin", "wb") as fh:
                fh.write(flat.numpy().tobytes())
                fh.flush(); os.fsync(fh.fileno())
        emb = {k: f.get_tensor(prefix + k).to(torch.float32)
               for k in ("wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias")}
    torch.save(emb, out_dir / "embeddings.pt")
    (out_dir / "meta.json").write_text(json.dumps(
        {"config": cfg.__dict__, "block_payload_bytes": payload, "block_padded_bytes": padded}))
    return cfg


class TierDecoder:
    """Decode steps for a batch with a per-block fast/slow placement."""

    def __init__(self, store: Path, batch: int, prompt_len: int, max_new: int):
        torch = _torch()
        meta = json.loads((store / "meta.json").read_text())
        self.cfg = GPT2Config(**meta["config"])
        self.store, self.batch = store, batch
        self.layout, self.payload, self.padded = block_layout(self.cfg.n_embd)
        emb = torch.load(store / "embeddings.pt")
        self.wte, self.wpe = emb["wte.weight"], emb["wpe.weight"]
        self.lnf_w, self.lnf_b = emb["ln_f.weight"], emb["ln_f.bias"]
        self.head_dim = self.cfg.n_embd // self.cfg.n_head
        self.L = prompt_len + max_new
        self.pos = 0
        # KV cache (resident, counted in W and C_fast).
        shape = (self.cfg.n_layer, 2, batch, self.cfg.n_head, self.L, self.head_dim)
        self.kv = torch.zeros(shape, dtype=torch.float32)
        # Every block resident in RAM: the isolated-compute configuration and the
        # pinned set. Anonymous (not file-backed) memory, so no page cache is involved.
        self.resident = []
        for i in range(self.cfg.n_layer):
            data = torch.from_file(str(store / f"block_{i:02d}.bin"), shared=False,
                                   size=self.padded // DTYPE_BYTES, dtype=torch.float32)
            self.resident.append(data.clone())
        self.resident_views = [block_views(r, self.layout) for r in self.resident]
        self.fds, self.direct = [], True
        for i in range(self.cfg.n_layer):
            fd, d = open_direct(store / f"block_{i:02d}.bin")
            self.fds.append(fd); self.direct &= d
        self.bufs = [aligned_buffer(self.padded) for _ in range(2)]
        self.buf_views = [block_views(flat, self.layout) for _, flat in self.bufs]
        self.pool = ThreadPoolExecutor(max_workers=1)

    # -- sizes (reporting-contract fields) ---------------------------------- #
    def bytes_embeddings(self) -> int:
        return sum(t.numel() for t in (self.wte, self.wpe, self.lnf_w, self.lnf_b)) * DTYPE_BYTES

    def bytes_kv(self) -> int:
        return self.kv.numel() * DTYPE_BYTES

    def bytes_blocks(self) -> int:
        return self.cfg.n_layer * self.payload

    # -- one block ----------------------------------------------------------- #
    def _block(self, i: int, x, p: dict):
        torch = _torch()
        F = torch.nn.functional
        d, H, hd = self.cfg.n_embd, self.cfg.n_head, self.head_dim
        h = F.layer_norm(x, (d,), p["ln_1.weight"], p["ln_1.bias"], 1e-5)
        qkv = torch.addmm(p["attn.c_attn.bias"], h, p["attn.c_attn.weight"])
        q, k, v = qkv.split(d, dim=1)
        B = x.shape[0]
        q = q.view(B, H, 1, hd)
        self.kv[i, 0, :, :, self.pos, :] = k.view(B, H, hd)
        self.kv[i, 1, :, :, self.pos, :] = v.view(B, H, hd)
        K = self.kv[i, 0, :, :, :self.pos + 1, :]
        V = self.kv[i, 1, :, :, :self.pos + 1, :]
        att = torch.softmax((q @ K.transpose(-1, -2)) / (hd ** 0.5), dim=-1)
        o = (att @ V).reshape(B, d)
        x = x + torch.addmm(p["attn.c_proj.bias"], o, p["attn.c_proj.weight"])
        h = F.layer_norm(x, (d,), p["ln_2.weight"], p["ln_2.bias"], 1e-5)
        m = F.gelu(torch.addmm(p["mlp.c_fc.bias"], h, p["mlp.c_fc.weight"]), approximate="tanh")
        return x + torch.addmm(p["mlp.c_proj.bias"], m, p["mlp.c_proj.weight"])

    def _embed(self, tokens):
        return self.wte[tokens] + self.wpe[self.pos]

    def _logits(self, x):
        torch = _torch()
        x = torch.nn.functional.layer_norm(x, (self.cfg.n_embd,), self.lnf_w, self.lnf_b, 1e-5)
        return x @ self.wte.T

    # -- policies ------------------------------------------------------------ #
    def step_resident(self, tokens):
        x = self._embed(tokens)
        for i in range(self.cfg.n_layer):
            x = self._block(i, x, self.resident_views[i])
        return self._logits(x)

    def step_sync(self, tokens, pinned: int):
        x = self._embed(tokens)
        for i in range(self.cfg.n_layer):
            if i < pinned:
                x = self._block(i, x, self.resident_views[i])
            else:
                read_into(self.fds[i], self.bufs[0][0], self.padded, self.direct)
                x = self._block(i, x, self.buf_views[0])
        return self._logits(x)

    def step_overlap(self, tokens, pinned: int):
        streamed = list(range(pinned, self.cfg.n_layer))
        x = self._embed(tokens)
        fut = (self.pool.submit(read_into, self.fds[streamed[0]], self.bufs[0][0],
                                self.padded, self.direct) if streamed else None)
        j = 0
        for i in range(self.cfg.n_layer):
            if i < pinned:
                x = self._block(i, x, self.resident_views[i])
                continue
            fut.result()                                  # block i is in bufs[j % 2]
            if j + 1 < len(streamed):                     # prefetch the next one
                nxt = streamed[j + 1]
                fut = self.pool.submit(read_into, self.fds[nxt], self.bufs[(j + 1) % 2][0],
                                       self.padded, self.direct)
            x = self._block(i, x, self.buf_views[j % 2])
            j += 1
        return self._logits(x)

    def transfer_only(self, pinned: int) -> float:
        """Isolated transfer: read exactly the streamed blocks, no compute."""
        t0 = time.perf_counter()
        for i in range(pinned, self.cfg.n_layer):
            read_into(self.fds[i], self.bufs[0][0], self.padded, self.direct)
        return time.perf_counter() - t0

    # -- KV state ------------------------------------------------------------ #
    def prefill(self, prompt_ids):
        """Fill the KV cache by decoding a prompt through the resident path (batch of
        identical prompts; the decode cost does not depend on the cache values)."""
        torch = _torch()
        self.pos = 0
        with torch.no_grad():
            for tok in prompt_ids:
                logits = self.step_resident(torch.full((self.batch,), int(tok), dtype=torch.long))
                self.pos += 1
        return logits

    def close(self):
        self.pool.shutdown(wait=True)
        for fd in self.fds:
            os.close(fd)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def timed_steps(fn, n_steps: int, dec: TierDecoder, start_pos: int, seed: int) -> float:
    """Mean per-step wall time over n_steps decode steps (one warm-up discarded)."""
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    times = []
    with torch.no_grad():
        for s in range(n_steps + 1):
            dec.pos = start_pos                      # same cache length every step
            tok = torch.randint(0, dec.cfg.vocab, (dec.batch,), generator=g)
            t0 = time.perf_counter()
            fn(tok)
            dt = time.perf_counter() - t0
            if s > 0:
                times.append(dt)
    return float(np.mean(times))


def machine_provenance(store: Path) -> dict:
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    torch = _torch()
    return {
        "cpu_model": cpu, "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "kernel": platform.release(), "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "store_filesystem": os.popen(f"df -T {store} | tail -1").read().split()[1],
        "mem_total_gib": round(int(next(l.split()[1] for l in open("/proc/meminfo")
                                        if l.startswith("MemTotal"))) / 2**20, 1),
        "hypervisor": next((l.split(":", 1)[1].strip() for l in os.popen("lscpu").read().splitlines()
                            if l.startswith("Hypervisor vendor")), "unknown"),
    }


def run_grid(store: Path, out: Path, batches: list[int], pinned_blocks: list[int], runs: int,
             prompt_len: int, steps: int, seed: int, model_name: str, machine_id: str) -> int:
    torch = _torch()
    meta = json.loads((store / "meta.json").read_text())
    prov = machine_provenance(store)
    records = []
    rng = random.Random(seed)
    prompt = [rng.randrange(100, 20000) for _ in range(prompt_len)]
    for batch in batches:
        dec = TierDecoder(store, batch, prompt_len, steps + 2)
        dec.prefill(prompt)
        start_pos = dec.pos
        n_layer = dec.cfg.n_layer
        w_bytes = dec.bytes_embeddings() + dec.bytes_blocks() + dec.bytes_kv()
        cells = [(k, pol) for k in pinned_blocks for pol in ("sync", "overlap")]
        for run_idx in range(runs):
            order = cells[:]
            random.Random(seed * 1000 + batch * 10 + run_idx).shuffle(order)
            t_comp = timed_steps(dec.step_resident, steps, dec, start_pos, seed + run_idx)
            xfer = {k: float(np.mean([dec.transfer_only(k) for _ in range(3)])) for k in pinned_blocks}
            records.append(_record("resident", batch, n_layer, n_layer, run_idx, dec, w_bytes, t_comp,
                                   max(1e-9, 0.0), t_comp, model_name, machine_id, steps, prov, meta,
                                   resident=True))
            for k, pol in order:
                fn = (lambda t, k=k: dec.step_sync(t, k)) if pol == "sync" else (lambda t, k=k: dec.step_overlap(t, k))
                t_total = timed_steps(fn, steps, dec, start_pos, seed + run_idx)
                records.append(_record(pol, batch, k, n_layer, run_idx, dec, w_bytes, t_comp,
                                       xfer[k], t_total, model_name, machine_id, steps, prov, meta))
            print(f"batch {batch} run {run_idx + 1}/{runs} done", file=sys.stderr, flush=True)
        dec.close()
    with out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return len(records)


def _record(policy, batch, pinned, n_layer, run_idx, dec, w_bytes, t_comp, t_xfer, t_total,
            model_name, machine_id, steps, prov, meta, resident=False) -> dict:
    streamed = max(0, n_layer - pinned)
    d_bytes = streamed * dec.payload
    c_fast = dec.bytes_embeddings() + pinned * dec.payload + dec.bytes_kv()
    r_c = c_fast / w_bytes
    r_b = (t_comp / t_xfer) if (t_xfer > 0 and not resident) else None
    label = ("capacity-limited" if r_c < 0.5 else
             ("I/O-limited" if (r_b is not None and r_b < 1.0) else "coordination-dominated"))
    return {
        "machine_id": machine_id, "arch": "cpu-ram-disk-tier", "model": model_name,
        "framework": "torch-cpu-disk-tier", "policy": policy, "split": "all",
        "R_C": r_c, "R_B": r_b, "label": label, "batch": batch, "pinned_blocks": pinned,
        "C_fast_bytes": c_fast, "W_bytes": w_bytes, "D_bytes": d_bytes, "D_nr_bytes": d_bytes,
        "B_slow_bytes_per_s": (d_bytes / t_xfer) if t_xfer > 0 and d_bytes > 0 else 0.0,
        "T_comp_s": t_comp, "T_transfer_s": t_xfer, "T_total_s": t_total,
        "run_idx": run_idx, "windows": steps, "source": "measured",
        "provenance": json.dumps({**prov, "io": "O_DIRECT" if dec.direct else "buffered+fadvise",
                                  "block_bytes": dec.payload, "kv_len": dec.pos,
                                  "note": "T_comp = resident step; T_transfer = isolated read of the "
                                          "streamed blocks; both timed in the same run as T_total"}),
    }


def verify_against_reference(store: Path, model_dir: Path, tokens: int = 12) -> float:
    """Max |logit difference| between this implementation and the Hugging Face model."""
    torch = _torch()
    from transformers import GPT2LMHeadModel
    ref = GPT2LMHeadModel.from_pretrained(str(model_dir), torch_dtype=torch.float32).eval()
    ids = torch.tensor([[464, 3290, 4584, 625, 262, 8631, 1363, 2933, 286, 262, 4252, 13][:tokens]])
    with torch.no_grad():
        ref_logits = ref(ids).logits[0, -1]
    dec = TierDecoder(store, 1, tokens, 1)
    got = dec.prefill(ids[0].tolist())[0]
    dec.close()
    return float((got - ref_logits).abs().max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare"); a.add_argument("--model-dir", type=Path, required=True)
    a.add_argument("--store", type=Path, required=True)
    v = sub.add_parser("verify"); v.add_argument("--model-dir", type=Path, required=True)
    v.add_argument("--store", type=Path, required=True)
    r = sub.add_parser("run"); r.add_argument("--store", type=Path, required=True)
    r.add_argument("-o", "--output", type=Path, required=True)
    r.add_argument("--batches", type=int, nargs="+", required=True)
    r.add_argument("--pinned", type=int, nargs="+", required=True)
    r.add_argument("--runs", type=int, default=5); r.add_argument("--steps", type=int, default=3)
    r.add_argument("--prompt-len", type=int, default=32); r.add_argument("--seed", type=int, default=20261201)
    r.add_argument("--model-name", default="gpt2-medium (openai-community, fp32)")
    r.add_argument("--machine-id", default="cloud-sandbox-4vcpu")
    args = p.parse_args()
    if args.cmd == "prepare":
        cfg = prepare_store(args.model_dir / "model.safetensors", args.model_dir / "config.json", args.store)
        print("prepared", cfg)
    elif args.cmd == "verify":
        diff = verify_against_reference(args.store, args.model_dir)
        print(f"max |logit difference| vs Hugging Face GPT-2: {diff:.3e}")
    else:
        n = run_grid(args.store, args.output, args.batches, args.pinned, args.runs, args.prompt_len,
                     args.steps, args.seed, args.model_name, args.machine_id)
        print(f"wrote {n} measured records to {args.output}")


if __name__ == "__main__":
    main()
