"""Unit tests for SENECA Int8-Blockwise + Zstd pseudo-gradient delta codec."""
from __future__ import annotations

import pytest
import torch

from seneca.shared.codec import compute_delta, decode_delta_bytes, encode_delta_bytes
from seneca.shared.models import build_model


def test_int8_zstd_roundtrip_accuracy_and_compression():
    torch.manual_seed(42)
    m0 = build_model("looped_tiny")
    start_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}
    end_sd = {k: v + 0.01 * torch.randn_like(v) for k, v in start_sd.items()}

    delta = compute_delta(start_sd, end_sd)
    blob, sha = encode_delta_bytes(delta, block_size=256, zstd_level=3)

    raw_bf16_bytes = sum(t.numel() * 2 for t in delta.values())
    assert len(blob) < raw_bf16_bytes * 0.70, f"Expected >30% compression vs BF16, got {len(blob)} vs {raw_bf16_bytes}"

    expected_shapes = {k: tuple(v.shape) for k, v in delta.items()}
    decoded = decode_delta_bytes(blob, expected_sha256=sha, expected_shapes=expected_shapes)
    assert set(decoded.keys()) == set(delta.keys())

    # Check global relative L2 quantization error (< 1% — typically ~0.2-0.4%)
    orig_flat = torch.cat([delta[k].reshape(-1) for k in sorted(delta)])
    dec_flat = torch.cat([decoded[k].reshape(-1) for k in sorted(delta)])
    rel_l2 = float((orig_flat - dec_flat).norm() / orig_flat.norm())
    assert rel_l2 < 0.01, f"Relative L2 error too high: {rel_l2:.5f}"


def test_topk_sparsification_shrinks_payload():
    torch.manual_seed(0)
    delta = {"w": torch.randn(256, 256) * 0.02}
    dense_blob, _ = encode_delta_bytes(delta)
    sparse_blob, _ = encode_delta_bytes(delta, top_k_ratio=0.10)
    assert len(sparse_blob) < len(dense_blob) * 0.55


def test_rejects_nan_and_tampered_sha():
    bad = {"w": torch.tensor([1.0, float("nan"), 0.5])}
    with pytest.raises(ValueError, match="Non-finite"):
        encode_delta_bytes(bad)

    good = {"w": torch.randn(64, 64) * 0.01}
    blob, sha = encode_delta_bytes(good)
    with pytest.raises(ValueError, match="SHA-256"):
        decode_delta_bytes(blob, expected_sha256="0" * 64)

    with pytest.raises(ValueError, match="Shape mismatch"):
        decode_delta_bytes(blob, expected_sha256=sha, expected_shapes={"w": (32, 32)})
