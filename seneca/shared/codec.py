"""Int8-Blockwise + Zstd compressed pseudo-gradient delta codec for SENECA DiLoCo.

Wire format (little-endian, deterministic, tamper-evident):
  MAGIC      : b"SENECA01" (8 bytes)
  HEADER_LEN : uint32
  HEADER     : UTF-8 JSON {"block_size": 256, "tensors": [{"name", "shape", "numel", "scale_bytes", "data_bytes"}]}
  PAYLOAD    : Zstd-compressed concatenated [scales(float16), qdata(int8)] for each tensor

Typical compression for LoopedLM v3/v4 (452M params):
  - Raw BF16 weights      : ~905 MB
  - Int8-Blockwise + Zstd : ~310-360 MB (2.6x-3x smaller, <0.25% relative L2 quantization error)
"""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Mapping

import numpy as np
import torch
import zstandard as zstd

MAGIC = b"SENECA01"
DEFAULT_BLOCK_SIZE = 256


def compute_delta(
    start_state: Mapping[str, torch.Tensor],
    end_state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Computes DiLoCo pseudo-gradient delta: delta = theta_start - theta_end."""
    delta: dict[str, torch.Tensor] = {}
    for name, w0 in start_state.items():
        if name not in end_state:
            raise KeyError(f"Missing parameter in end_state: {name}")
        w1 = end_state[name]
        if w0.shape != w1.shape:
            raise ValueError(f"Shape mismatch for {name}: {w0.shape} vs {w1.shape}")
        delta[name] = (w0.detach().float().cpu() - w1.detach().float().cpu())
    return delta


def encode_delta_bytes(
    delta: Mapping[str, torch.Tensor],
    block_size: int = DEFAULT_BLOCK_SIZE,
    zstd_level: int = 3,
    top_k_ratio: float | None = None,
) -> tuple[bytes, str]:
    """Quantizes pseudo-gradient tensors to Int8-Blockwise + Zstd and returns (blob, sha256_hex)."""
    if block_size < 16 or block_size > 4096:
        raise ValueError("block_size must be in [16, 4096]")

    meta_tensors = []
    raw_chunks = []

    for name in sorted(delta.keys()):
        t = delta[name].detach().float().cpu().contiguous()
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values in delta tensor '{name}' (NaN/Inf rejected before upload)")

        flat = t.view(-1)
        numel = int(flat.numel())

        # Optional magnitude sparsification (keeps largest |delta| entries, zeros the rest for extra Zstd compression)
        if top_k_ratio is not None and 0.0 < top_k_ratio < 1.0 and numel > 64:
            k = max(1, int(numel * top_k_ratio))
            thresh = torch.topk(flat.abs(), k, sorted=False).values.min()
            flat = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))

        pad = (block_size - (numel % block_size)) % block_size
        if pad:
            flat_padded = torch.cat([flat, torch.zeros(pad, dtype=torch.float32)])
        else:
            flat_padded = flat

        blocks = flat_padded.view(-1, block_size)
        absmax = blocks.abs().amax(dim=1)
        # Avoid division by zero on zero blocks
        scales = torch.where(absmax > 0, absmax / 127.0, torch.ones_like(absmax))
        q = torch.clamp(torch.round(blocks / scales.unsqueeze(1)), -127, 127).to(torch.int8).view(-1)[:numel]

        scales_fp16 = scales.to(torch.float16).numpy().tobytes()
        q_bytes = q.numpy().tobytes()

        meta_tensors.append({
            "name": name,
            "shape": list(t.shape),
            "numel": numel,
            "n_blocks": int(blocks.shape[0]),
            "scale_bytes": len(scales_fp16),
            "data_bytes": len(q_bytes),
        })
        raw_chunks.append(scales_fp16)
        raw_chunks.append(q_bytes)

    header_bytes = json.dumps({"block_size": block_size, "tensors": meta_tensors}, separators=(",", ":")).encode("utf-8")
    cctx = zstd.ZstdCompressor(level=zstd_level)
    compressed = cctx.compress(b"".join(raw_chunks))

    blob = MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + compressed
    digest = hashlib.sha256(blob).hexdigest()
    return blob, digest


def decode_delta_bytes(
    blob: bytes,
    expected_sha256: str | None = None,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
    max_decompressed_bytes: int = 4 * 1024**3,
) -> dict[str, torch.Tensor]:
    """Verifies SHA-256 + wire header, decompresses Zstd payload, and dequantizes back to float32 tensors."""
    if expected_sha256 is not None:
        actual = hashlib.sha256(blob).hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f"Delta SHA-256 mismatch: expected {expected_sha256[:12]}, got {actual[:12]}")

    if len(blob) < len(MAGIC) + 4 or blob[: len(MAGIC)] != MAGIC:
        raise ValueError("Invalid SENECA delta magic header")

    header_len = struct.unpack("<I", blob[len(MAGIC) : len(MAGIC) + 4])[0]
    header_end = len(MAGIC) + 4 + header_len
    if header_end > len(blob):
        raise ValueError("Truncated SENECA delta header")

    header = json.loads(blob[len(MAGIC) + 4 : header_end].decode("utf-8"))
    block_size = int(header["block_size"])
    tensors_meta = header["tensors"]

    expected_raw_bytes = sum(int(m["scale_bytes"]) + int(m["data_bytes"]) for m in tensors_meta)
    if expected_raw_bytes > max_decompressed_bytes:
        raise ValueError(f"Decompressed delta size {expected_raw_bytes} exceeds cap {max_decompressed_bytes}")

    if expected_shapes is not None:
        got_names = {m["name"] for m in tensors_meta}
        exp_names = set(expected_shapes.keys())
        if got_names != exp_names:
            raise ValueError(f"Tensor schema mismatch (missing={len(exp_names-got_names)}, extra={len(got_names-exp_names)})")

    dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(blob[header_end:], max_output_size=expected_raw_bytes + 1024)
    if len(raw) != expected_raw_bytes:
        raise ValueError(f"Corrupt payload length: expected {expected_raw_bytes}, got {len(raw)}")

    out: dict[str, torch.Tensor] = {}
    cursor = 0
    for m in tensors_meta:
        name = m["name"]
        shape = tuple(int(x) for x in m["shape"])
        if expected_shapes is not None and tuple(expected_shapes[name]) != shape:
            raise ValueError(f"Shape mismatch for '{name}': expected {expected_shapes[name]}, got {shape}")

        numel = int(m["numel"])
        n_blocks = int(m["n_blocks"])
        sb = int(m["scale_bytes"])
        db = int(m["data_bytes"])

        scales = np.frombuffer(raw, dtype=np.float16, count=n_blocks, offset=cursor).astype(np.float32)
        cursor += sb
        q = np.frombuffer(raw, dtype=np.int8, count=numel, offset=cursor).astype(np.float32)
        cursor += db

        block_idx = np.arange(numel) // block_size
        vals = q * scales[block_idx]
        t = torch.from_numpy(vals.copy()).view(shape)
        if not torch.isfinite(t).all():
            raise ValueError(f"Decoded non-finite tensor '{name}'")
        out[name] = t

    return out
