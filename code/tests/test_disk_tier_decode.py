"""Tests for the two-tier decode harness (RAM fast tier, disk slow tier).

Heavy dependencies (torch, transformers, safetensors) are optional: the tests
that need them are skipped when they are absent, so the default CI stays light.
Everything built here uses a tiny random model; no result is presented as evidence.
"""
import json
import os
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors = pytest.importorskip("safetensors")

from experiments import disk_tier_decode as dt  # noqa: E402

TINY = dict(n_layer=3, n_embd=64, n_head=4, vocab_size=300, n_positions=64)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    cfg = transformers.GPT2Config(**TINY, n_ctx=64, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    model.save_pretrained(d / "hf", safe_serialization=True)
    dt.prepare_store(d / "hf" / "model.safetensors", d / "hf" / "config.json", d / "store")
    return model, d


def test_block_layout_is_aligned_and_complete():
    layout, payload, padded = dt.block_layout(1024)
    assert padded % dt.ALIGN == 0 and padded >= payload
    # gpt2-medium block: 12 d^2 weights + 13 d biases/norms = 12,596,224 floats
    assert payload == 12_596_224 * 4
    offs = sorted(o for o, _ in layout.values())
    assert offs[0] == 0 and len(offs) == len(dt.BLOCK_PARAMS)


def test_direct_read_returns_exactly_the_file(tmp_path):
    path = tmp_path / "blk.bin"
    data = os.urandom(dt.ALIGN * 16)
    path.write_bytes(data)
    fd, direct = dt.open_direct(path)
    mm, flat = dt.aligned_buffer(len(data))
    n = dt.read_into(fd, mm, len(data), direct)
    os.close(fd)
    assert n == len(data) and bytes(mm[:len(data)]) == data


def test_decoder_matches_hugging_face_logits(tiny_model):
    model, d = tiny_model
    ids = torch.tensor([[5, 17, 42, 7, 99, 3, 250, 11]])
    with torch.no_grad():
        ref = model(ids).logits[0, -1]
    dec = dt.TierDecoder(d / "store", 1, ids.shape[1], 1)
    got = dec.prefill(ids[0].tolist())[0]
    dec.close()
    assert float((got - ref).abs().max()) < 1e-4


def test_policies_compute_identical_logits(tiny_model):
    """Placement must not change the maths: resident, sync and overlap agree."""
    _, d = tiny_model
    dec = dt.TierDecoder(d / "store", 2, 6, 4)
    dec.prefill([5, 17, 42, 7, 99, 3])
    start = dec.pos
    tok = torch.tensor([10, 20])
    outs = []
    with torch.no_grad():
        for fn in (dec.step_resident, lambda t: dec.step_sync(t, 1), lambda t: dec.step_overlap(t, 1),
                   lambda t: dec.step_sync(t, 0), lambda t: dec.step_overlap(t, 0)):
            dec.pos = start
            outs.append(fn(tok).clone())
    dec.close()
    for o in outs[1:]:
        assert float((o - outs[0]).abs().max()) < 1e-5


def test_sizes_follow_the_reporting_contract(tiny_model):
    _, d = tiny_model
    dec = dt.TierDecoder(d / "store", 2, 4, 2)
    w = dec.bytes_embeddings() + dec.bytes_blocks() + dec.bytes_kv()
    c = dec.bytes_embeddings() + 1 * dec.payload + dec.bytes_kv()
    dec.close()
    assert 0 < c / w < 1


def test_record_schema_and_ratios(tiny_model):
    _, d = tiny_model
    from experiments.prereg_harvest import validate_record
    dec = dt.TierDecoder(d / "store", 2, 4, 2)
    dec.prefill([1, 2, 3, 4])
    w = dec.bytes_embeddings() + dec.bytes_blocks() + dec.bytes_kv()
    rec = dt._record("sync", 2, 1, dec.cfg.n_layer, 0, dec, w, 0.5, 1.0, 1.4, "tiny", "m", 3,
                     {"cpu_model": "x"}, {})
    dec.close()
    validate_record(rec)
    assert rec["R_B"] == pytest.approx(0.5) and rec["source"] == "measured"
    assert rec["D_bytes"] == 2 * dec.payload and rec["label"] in ("capacity-limited", "I/O-limited")
