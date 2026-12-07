"""Unit tests for SENECA / LoopedLM v4 corpus curation & 64 MiB shard packing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from seneca.tools.prepare_v4_corpus import (
    V4_SOURCES,
    BenchmarkDecontaminator,
    ExactDocDeduper,
    clean_and_filter_doc,
    pack_balanced_shards,
)


def test_v4_corpus_weights_sum_to_one_and_include_15pct_german():
    train_sum = sum(s.weight for s in V4_SOURCES)
    anneal_sum = sum(s.anneal_weight for s in V4_SOURCES)
    assert abs(train_sum - 1.0) < 1e-6, f"Train weights sum to {train_sum}"
    assert abs(anneal_sum - 1.0) < 1e-6, f"Anneal weights sum to {anneal_sum}"

    de_train = sum(s.weight for s in V4_SOURCES if s.kind.startswith("de_"))
    de_anneal = sum(s.anneal_weight for s in V4_SOURCES if s.kind.startswith("de_"))
    assert abs(de_train - 0.15) < 1e-6, f"Expected 15% German train share, got {de_train}"
    assert abs(de_anneal - 0.15) < 1e-6, f"Expected 15% German anneal share, got {de_anneal}"


def test_ui_and_code_hygiene_filters():
    clean_html = (
        '<!-- ui: html -->\n'
        '<main class="min-h-screen bg-black text-zinc-100 p-8">\n'
        '  <h1 class="text-2xl font-semibold">SENECA Mission Control</h1>\n'
        '  <p class="text-zinc-400">Clean dark UI layout without inline base64 blobs.</p>\n'
        '</main>'
    )
    assert clean_and_filter_doc(clean_html, "ui") is not None

    # Rejects minified line > 500 chars
    minified = "function a(){return 1;}" + ("x=1;" * 150)
    assert clean_and_filter_doc(minified, "code") is None

    # Rejects data:image base64 blob inside HTML/UI
    b64_html = clean_html + '<img src="data:image/png;base64,' + ("A" * 120) + '"/>'
    assert clean_and_filter_doc(b64_html, "ui") is None

    # Rejects package-lock.json
    lock = '{"name":"app","lockfileVersion":3,"packages":{"foo":{"integrity": "sha512-abc"}}}' + (" " * 80)
    assert clean_and_filter_doc(lock, "code") is None

    # Rejects huge SVG path dump
    huge_svg = '<svg><path d="' + ("M10 10 L20 20 " * 200) + '"/></svg>'
    assert clean_and_filter_doc(huge_svg, "ui") is None


def test_deduper_and_13gram_decontamination():
    dedup = ExactDocDeduper()
    assert dedup.is_unique("Hello   World\n  from SENECA!") is True
    assert dedup.is_unique("hello world from seneca!") is False
    assert dedup.duplicates_dropped == 1

    dec = BenchmarkDecontaminator(ngram_size=13)
    eval_q = "What is the exact chemical formula for sulfuric acid when dissolved in pure distilled water at room temperature?"
    dec.add_reference_text(eval_q)
    assert dec.is_contaminated("Prefix text before. " + eval_q + " Suffix text after.") is True
    assert dec.is_contaminated("A completely unrelated clean educational paragraph about orbital mechanics and Kepler laws.") is False


def test_strict_early_stop_balancing_prevents_monoculture_tail(tmp_path: Path):
    # Source A runs out after 4 docs; Source B has 1000 docs -> packer MUST stop cleanly instead of B-only tail!
    iters = {
        "src_a": iter([f"Document A number {i} with enough tokens to pass minimum length checks easily." for i in range(4)]),
        "src_b": iter([f"Document B number {i} with enough tokens to pass minimum length checks easily." for i in range(1000)]),
    }
    encode_fn = lambda s: [ord(c) % 250 + 4 for c in s]
    shards = pack_balanced_shards(
        source_iters=iters,
        weights={"src_a": 0.5, "src_b": 0.5},
        encode_fn=encode_fn,
        bos_id=0,
        eos_id=1,
        out_dir=tmp_path / "shards",
        target_tokens=50_000,
        shard_tokens=2048,
        prefix="shard",
        seed=42,
    )
    # Stopped well before 50k tokens because src_a ran out (no monoculture B tail!)
    total = sum(s["num_tokens"] for s in shards)
    assert total < 5_000
    for s in shards:
        raw = (tmp_path / "shards" / s["filename"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == s["sha256"]
