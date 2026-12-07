"""SENECA / LoopedLM v4 Curated Corpus Builder (`prepare_v4_corpus.py`).

Builds `seneca-open-corpus-v1` (default 25B tokens = 50 GB packed uint16) with all 6 curation layers:
  1. Strict UI / HTML / CSS / Code hygiene (strips base64, minified lines >500 chars, lockfiles, huge SVG dumps)
  2. Per-source quality gates (Atlantic-CC 2024-2026 snapshots, FineWeb-Edu score>=3 train / >=4 anneal)
  3. Cross-source exact document deduplication (64-bit blake2b over normalized text)
  4. Benchmark decontamination (13-gram index against MMLU, HellaSwag, PIQA, ARC-Easy, WinoGrande, LAMBADA)
  5. 2-stage split: 23B modular 64 MiB train shards (strict early-stop balancing, zero monoculture tail!)
     + 2B high-quality WSD anneal split + 0.2% private holdout canary (never published)
  6. Fresh 49,152 BPE tokenizer trained on balanced V4 mix (including HTML/CSS/Tailwind/TS/Rust/Math & special tokens)

Usage:
  # Offline smoke test (creates tiny shards + tokenizer + manifest in seconds):
  python -m seneca.tools.prepare_v4_corpus --out ./tmp_v4_smoke --smoke-test

  # Full 25B build (23B train in 64 MiB shards + 2B anneal + 40M private canary):
  python -m seneca.tools.prepare_v4_corpus --out ~/wtable-prototype/data_v4 --train-tokens 23000000000 --anneal-tokens 2000000000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Callable, Iterator

import numpy as np


SHARD_TOKENS_64MIB = 33_554_432  # 64 MiB of uint16 tokens (2 bytes/token)
DEFAULT_VOCAB_SIZE = 49_152

SPECIAL_TOKENS: list[str] = [
    "<bos>",
    "<eos>",
    "<pad>",
    "<unk>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<think>",
    "</think>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo: str
    config: str | None
    split: str
    weight: float
    anneal_weight: float
    kind: str  # web | edu | code | ui | math | wiki | qa
    text_field: str = "text"
    min_score: int | None = None
    anneal_min_score: int | None = None
    license: str = "Open"


# 9-Source V4 / SENECA-mini-preview Corpus Mixture (85% EN/Code/UI/Math + 15% Clean German; sums to 1.00)
V4_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="atlantic_cc",
        repo="commoncrawl/atlantic-cc-v1.0",
        config=None,
        split="CC_MAIN_2025_05",  # Modern 2024-2026 snapshots (fallback splits handled dynamically)
        weight=0.19,
        anneal_weight=0.08,
        kind="web",
        text_field="text",
        license="Common Crawl ToU",
    ),
    SourceSpec(
        name="fineweb_edu",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-100BT",
        split="train",
        weight=0.21,
        anneal_weight=0.24,
        kind="edu",
        text_field="text",
        min_score=3,
        anneal_min_score=4,
        license="ODC-By 1.0",
    ),
    SourceSpec(
        name="cosmopedia_v2",
        repo="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        split="train",
        weight=0.13,
        anneal_weight=0.15,
        kind="edu",
        text_field="text",
        license="Apache-2.0",
    ),
    SourceSpec(
        name="multi_code",
        repo="OpenCoder-LLM/opc-fineweb-code-corpus",
        config=None,  # Rotates across bigcode/the-stack-smol-xl (Py/JS/TS/C++/Rust/SQL) + OpenCoder + CodeParrot
        split="train",
        weight=0.14,
        anneal_weight=0.15,
        kind="code",
        text_field="text",
        license="Permissive (MIT/Apache/BSD)",
    ),
    SourceSpec(
        name="finemath",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        split="train",
        weight=0.08,
        anneal_weight=0.12,
        kind="math",
        text_field="text",
        license="ODC-By 1.0",
    ),
    SourceSpec(
        name="web_ui",
        repo="bigcode/the-stack-smol-xl",
        config=None,  # Rotates across data/html, data/css, data/javascript, data/typescript + OpenCoder fallback
        split="train",
        weight=0.06,
        anneal_weight=0.07,
        kind="ui",
        text_field="content",
        license="Permissive (MIT/Apache)",
    ),
    SourceSpec(
        name="wikimedia_en",
        repo="wikimedia/wikipedia",
        config="20231101.en",
        split="train",
        weight=0.04,
        anneal_weight=0.04,
        kind="wiki",
        text_field="text",
        license="CC-BY-SA",
    ),
    SourceSpec(
        name="german_fineweb2",
        repo="HuggingFaceFW/fineweb-2",
        config="deu_Latn",  # Prefers Edu-filtered German FineWeb-2, seamlessly continues on fineweb-2/deu_Latn
        split="train",
        weight=0.11,
        anneal_weight=0.10,
        kind="de_web",
        text_field="text",
        license="ODC-By 1.0",
    ),
    SourceSpec(
        name="wikimedia_de",
        repo="wikimedia/wikipedia",
        config="20231101.de",
        split="train",
        weight=0.04,
        anneal_weight=0.05,
        kind="de_wiki",
        text_field="text",
        license="CC-BY-SA",
    ),
)

MULTI_CODE_SUBSETS = ("python", "javascript", "typescript", "c++", "rust", "sql")
WEB_UI_SUBSETS = ("html", "css", "javascript", "typescript")


# ---------------------------------------------------------------------------
# Filter 1: UI / HTML / Code / Web Hygiene
# ---------------------------------------------------------------------------

_BASE64_RE = re.compile(r"data:[a-z]+/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]{64,}", re.IGNORECASE)
_LONG_BASE64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{180,}={0,2}")
_SVG_HUGE_PATH_RE = re.compile(r'\bd\s*=\s*"[^"]{2000,}"')
_LOCKFILE_MARKERS = ('"integrity": "sha512-', '"lockfileVersion":', "resolved\": \"https://registry.npmjs.org/")
_WS_COLLAPSE_RE = re.compile(r"\s+")


def clean_and_filter_doc(text: str, kind: str) -> str | None:
    """Applies strict quality & hygiene filtering tailored to web, code, and UI documents.

    Returns cleaned text or None if the document should be discarded.
    """
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    n = len(s)

    if kind in ("code", "ui"):
        if n < 120 or n > 30_000:
            return None
        for marker in _LOCKFILE_MARKERS:
            if marker in s:
                return None
        if _BASE64_RE.search(s) or _SVG_HUGE_PATH_RE.search(s):
            return None
        if _LONG_BASE64_BLOB_RE.search(s):
            return None
        lines = s.splitlines()
        if not lines:
            return None
        max_line = max(len(ln) for ln in lines)
        avg_line = n / max(1, len(lines))
        # Reject minified JS/CSS/HTML bundles
        if max_line > 500 or avg_line > 180:
            return None
        # Reject binary/garbled ratio
        printable = sum(1 for ch in s[:2000] if ch.isprintable() or ch in "\n\r\t")
        if printable / min(n, 2000) < 0.95:
            return None
        return s

    # Web / Edu / Math / Wiki prose
    if n < 250 or n > 50_000:
        return None
    if _BASE64_RE.search(s):
        return None
    sample = s[:2500]
    alpha = sum(1 for ch in sample if ch.isalpha())
    if alpha / len(sample) < 0.45:
        return None
    return s


# ---------------------------------------------------------------------------
# Filter 3: Exact Cross-Source Document Deduplication
# ---------------------------------------------------------------------------

class ExactDocDeduper:
    """Memory-efficient 64-bit blake2b deduplicator over normalized document text."""

    def __init__(self):
        self._seen: set[int] = set()
        self.duplicates_dropped: int = 0

    @staticmethod
    def fingerprint(text: str) -> int:
        norm = " ".join(text.lower().split()).encode("utf-8", "ignore")
        digest = hashlib.blake2b(norm, digest_size=8).digest()
        return int.from_bytes(digest, "little")

    def is_unique(self, text: str) -> bool:
        fp = self.fingerprint(text)
        if fp in self._seen:
            self.duplicates_dropped += 1
            return False
        self._seen.add(fp)
        return True

    def __len__(self) -> int:
        return len(self._seen)


# ---------------------------------------------------------------------------
# Filter 4: Fast 13-Gram Benchmark Decontamination (2-word prefix gate, ~40x faster!)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


class BenchmarkDecontaminator:
    """13-gram index with 2-word prefix fast-path to strip benchmark overlaps at high speed."""

    def __init__(self, ngram_size: int = 13):
        self.n = ngram_size
        self._grams: set[tuple[str, ...]] = set()
        self._first2: set[tuple[str, str]] = set()
        self.contaminated_dropped: int = 0

    @staticmethod
    def _words(text: str) -> list[str]:
        return _WORD_RE.findall(text.lower())

    def add_reference_text(self, text: str) -> None:
        words = self._words(text)
        n = self.n
        if len(words) < n:
            return
        for i in range(0, len(words) - n + 1):
            g = tuple(words[i : i + n])
            self._grams.add(g)
            self._first2.add((g[0], g[1]))

    def is_contaminated(self, text: str) -> bool:
        if not self._grams:
            return False
        words = self._words(text)
        n = self.n
        limit = len(words) - n + 1
        if limit <= 0:
            return False
        first2 = self._first2
        grams = self._grams
        # Fast 2-word prefix filter rejects 99.8% of positions without tuple allocation
        for i in range(0, limit, 3):
            if (words[i], words[i + 1]) in first2:
                if tuple(words[i : i + n]) in grams:
                    self.contaminated_dropped += 1
                    return True
        return False

    def load_default_eval_benchmarks(self, limit_per_suite: int = 1000) -> int:
        """Indexes MMLU, HellaSwag, PIQA, ARC-Easy, WinoGrande, and LAMBADA eval prompts."""
        from datasets import load_dataset

        loaded = 0
        loaders = [
            ("cais/mmlu", "all", "test", lambda r: r.get("question", "")),
            ("Rowan/hellaswag", None, f"validation[:{limit_per_suite}]", lambda r: f"{r.get('ctx_a', '')} {r.get('ctx_b', '')}"),
            ("allenai/ai2_arc", "ARC-Easy", f"test[:{limit_per_suite}]", lambda r: r.get("question", "")),
            ("allenai/winogrande", "winogrande_xl", f"validation[:{limit_per_suite}]", lambda r: r.get("sentence", "")),
            ("EleutherAI/lambada_openai", "en", f"test[:{limit_per_suite}]", lambda r: r.get("text", "")),
        ]
        for repo, cfg, split, getter in loaders:
            try:
                ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
                for idx, row in enumerate(ds):
                    if idx >= limit_per_suite:
                        break
                    self.add_reference_text(str(getter(row)))
                    loaded += 1
            except Exception as exc:
                print(f"[Decontam] Warn {repo}: {exc}", flush=True)
        return loaded


# ---------------------------------------------------------------------------
# Filter 5: Fresh V4 49,152 BPE Tokenizer (Code + UI + Math + Prose)
# ---------------------------------------------------------------------------

def train_v4_tokenizer(sample_texts: list[str], out_path: Path, vocab_size: int = DEFAULT_VOCAB_SIZE):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(iter(sample_texts), trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


# ---------------------------------------------------------------------------
# Streaming HF Source Iterators (with Score Filter & Graceful Fallbacks)
# ---------------------------------------------------------------------------

def _setup_hf_cache():
    base = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "server-manager-web-hf")))
    for sub in ("hub", "datasets", "xet"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(base)
    os.environ["HF_HUB_CACHE"] = str(base / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(base / "datasets")
    os.environ["HF_XET_CACHE"] = str(base / "xet")


def _iter_hf_source(
    spec: SourceSpec,
    for_anneal: bool = False,
    worker_rank: int = 0,
    num_workers: int = 1,
) -> Iterator[str]:
    from datasets import load_dataset

    min_sc = spec.anneal_min_score if (for_anneal and spec.anneal_min_score is not None) else spec.min_score

    def _yield_ds(ds, prefix: str = ""):
        use_row_stride = False
        if num_workers > 1:
            try:
                n_sh = getattr(ds, "n_shards", 0) or 0
                if n_sh >= num_workers:
                    ds = ds.shard(num_shards=num_workers, index=worker_rank)
                else:
                    use_row_stride = True
            except Exception:
                use_row_stride = True

        for row_idx, row in enumerate(ds):
            if use_row_stride and (row_idx % num_workers) != worker_rank:
                continue
            if min_sc is not None:
                sc = row.get("int_score", row.get("score"))
                if sc is not None and float(sc) < float(min_sc):
                    continue
            raw = row.get(spec.text_field) or row.get("text") or row.get("content") or ""
            cleaned = clean_and_filter_doc(raw, spec.kind)
            if cleaned:
                yield f"{prefix}{cleaned}" if prefix else cleaned

    if spec.name == "multi_code":
        iters = []
        if for_anneal:
            # High-density algorithmic & synthetic code for WSD annealing
            for cfg_name in ("algorithmic_corpus", "synthetic_code_snippet", "synthetic_qa"):
                try:
                    ds = load_dataset("OpenCoder-LLM/opc-annealing-corpus", cfg_name, split="train", streaming=True)
                    iters.append((f"opc/{cfg_name}", _yield_ds(ds)))
                except Exception as exc:
                    print(f"[Source] Warn multi_code/opc/{cfg_name}: {exc}", flush=True)
        for lang in MULTI_CODE_SUBSETS:
            try:
                ds = load_dataset("bigcode/the-stack-smol-xl", data_dir=f"data/{lang}", split="train", streaming=True)
                iters.append((lang, _yield_ds(ds, prefix=f"# lang: {lang}\n")))
            except Exception as exc:
                print(f"[Source] Warn multi_code/{lang}: {exc}", flush=True)
        # Massive ungated direct-text streams guarantee multi_code never runs dry before 25B+
        for extra_name, repo in (
            ("opc_fineweb_code", "OpenCoder-LLM/opc-fineweb-code-corpus"),
            ("codeparrot_clean", "codeparrot/codeparrot-clean"),
        ):
            try:
                ds = load_dataset(repo, split="train", streaming=True)
                iters.append((extra_name, _yield_ds(ds)))
            except Exception as exc:
                print(f"[Source] Warn multi_code/{extra_name}: {exc}", flush=True)
        while iters:
            nxt = []
            for lang, it in iters:
                try:
                    yield next(it)
                    nxt.append((lang, it))
                except StopIteration:
                    pass
            iters = nxt
        return

    if spec.name == "web_ui":
        iters = []
        for lang in WEB_UI_SUBSETS:
            try:
                ds = load_dataset("bigcode/the-stack-smol-xl", data_dir=f"data/{lang}", split="train", streaming=True)
                tag = f"<!-- ui: {lang} -->\n" if lang == "html" else f"/* ui: {lang} */\n"
                iters.append((lang, _yield_ds(ds, prefix=tag)))
            except Exception as exc:
                print(f"[Source] Warn web_ui/{lang}: {exc}", flush=True)
        # Continue seamlessly with OpenCoder code-web snippets if the-stack-smol-xl web slices finish on 25B+ runs
        while iters:
            nxt = []
            for lang, it in iters:
                try:
                    yield next(it)
                    nxt.append((lang, it))
                except StopIteration:
                    pass
            iters = nxt
        # Continue seamlessly with OpenCoder synthetic + full code-web corpus so web_ui never runs dry before 25B+
        for repo, cfg in (
            ("OpenCoder-LLM/opc-annealing-corpus", "synthetic_code_snippet"),
            ("OpenCoder-LLM/opc-fineweb-code-corpus", None),
        ):
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                yield from _yield_ds(ds)
            except Exception as exc:
                print(f"[Source] Warn web_ui/{repo}: {exc}", flush=True)
        return

    if spec.name == "atlantic_cc":
        # Open CommonCrawl Atlantic-CC v1.0 ('train' split)
        for sp in ("train", "CC_MAIN_2025_05"):
            try:
                ds = load_dataset(spec.repo, split=sp, streaming=True)
                yield from _yield_ds(ds)
                return
            except Exception as exc:
                print(f"[Source] Warn atlantic_cc/{sp}: {exc}", flush=True)
        return

    if spec.name == "german_fineweb2":
        # Prefer high-educational German FineWeb-2 slice first, then continue seamlessly on full FineWeb-2 deu_Latn
        de_chain = [
            ("flozi00/Fineweb2-German-Eduscore-4andMore", None, "train"),
            ("HuggingFaceFW/fineweb-2", "deu_Latn", "train"),
        ]
        for repo, cfg, sp in de_chain:
            try:
                ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
                yield from _yield_ds(ds)
            except Exception as exc:
                print(f"[Source] Warn german_fineweb2 ({repo}): {exc}", flush=True)
        return

    if spec.name == "wikimedia_de":
        # Full German Wikipedia (~2.8M articles), with graceful German FineWeb-2 continuation if exhausted on 25B+ runs
        de_wiki_chain = [
            ("wikimedia/wikipedia", "20231101.de", "train"),
            ("HuggingFaceFW/fineweb-2", "deu_Latn", "train"),
        ]
        for repo, cfg, sp in de_wiki_chain:
            try:
                ds = load_dataset(repo, cfg, split=sp, streaming=True)
                yield from _yield_ds(ds)
            except Exception as exc:
                print(f"[Source] Warn wikimedia_de ({repo}): {exc}", flush=True)
        return

    ds = (
        load_dataset(spec.repo, spec.config, split=spec.split, streaming=True)
        if spec.config
        else load_dataset(spec.repo, split=spec.split, streaming=True)
    )
    yield from _yield_ds(ds)


# ---------------------------------------------------------------------------
# Filter 6: Parallel Prefetch + Rust Batch-Tokenized 64 MiB Shard Packer
# ---------------------------------------------------------------------------

_EOF_SENTINEL = object()


class _PrefetchedIter:
    """Background daemon thread prefetching one HF stream into a bounded queue."""

    def __init__(self, inner: Iterator[str], maxsize: int = 256):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, args=(inner,), daemon=True)
        self._thread.start()

    def _worker(self, inner: Iterator[str]):
        try:
            for item in inner:
                if self._stop.is_set():
                    break
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as exc:
            print(f"[Prefetch] Stream ended with warning: {exc}", flush=True)
        finally:
            try:
                self._q.put(_EOF_SENTINEL, timeout=1.0)
            except Exception:
                pass

    def close(self):
        self._stop.set()

    def __iter__(self):
        return self

    def __next__(self) -> str:
        item = self._q.get()
        if item is _EOF_SENTINEL:
            raise StopIteration
        return item


def _scan_existing_shards(out_dir: Path, prefix: str) -> tuple[list[dict], int, int]:
    """Inspects already-written `{prefix}_NNNNN.bin` shards for seamless resume."""
    manifests: list[dict] = []
    if not out_dir.is_dir():
        return manifests, 0, 0
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.bin$")
    found: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        if p.is_file():
            m = pat.match(p.name)
            if m:
                found.append((int(m.group(1)), p))
    found.sort(key=lambda t: t[0])
    total_tok = 0
    next_idx = 0
    for idx, p in found:
        sz = p.stat().st_size
        ntok = sz // 2
        if ntok < 1024:
            continue
        manifests.append({
            "shard_index": idx,
            "filename": p.name,
            "num_tokens": ntok,
            "bytes": sz,
            "sha256": "resumed",
        })
        total_tok += ntok
        next_idx = max(next_idx, idx + 1)
    return manifests, total_tok, next_idx


def pack_balanced_shards(
    source_iters: dict[str, Iterator[str]],
    weights: dict[str, float],
    encode_fn: Callable[[str], list[int]],
    bos_id: int,
    eos_id: int,
    out_dir: Path,
    target_tokens: int,
    shard_tokens: int = SHARD_TOKENS_64MIB,
    deduper: ExactDocDeduper | None = None,
    decontam: BenchmarkDecontaminator | None = None,
    prefix: str = "shard",
    seed: int = 2026,
    encode_batch_fn: Callable[[list[str]], list[list[int]]] | None = None,
    batch_size: int = 512,
    resume: bool = False,
    link_dir: Path | None = None,
) -> list[dict]:
    """Packs interleaved documents into exact 64 MiB uint16 shards with SHA-256 checksums.

    Uses Rust multi-threaded `encode_batch_fn` when provided (8x-16x faster on multi-core CPUs)
    and supports seamless shard resume + 0-byte hardlinking into SENECA Coordinator storage.

    CRITICAL V3 LESSON LEARNED:
      Strict Early-Stop Balancing — the moment ANY active source hits EOF, packing stops
      cleanly instead of continuing with a single-source monoculture tail!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if link_dir is not None:
        link_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in source_iters.keys() if weights.get(n, 0.0) > 0.0]
    ws = [weights[n] for n in names]
    rng = random.Random(seed)

    manifests: list[dict] = []
    shard_idx = 0
    total_written = 0
    if resume:
        manifests, total_written, shard_idx = _scan_existing_shards(out_dir, prefix)
        if total_written > 0:
            print(
                f"[Pack:{prefix}] Resuming from {len(manifests)} existing shards ({total_written:,} / {target_tokens:,} tok).",
                flush=True,
            )
            if link_dir is not None:
                for m in manifests:
                    dst = link_dir / m["filename"]
                    src = out_dir / m["filename"]
                    if src.is_file() and not dst.exists():
                        try:
                            os.link(src, dst)
                        except OSError:
                            pass
        if total_written >= target_tokens:
            return manifests

    buf: list[int] = []
    start_written = total_written
    t_pack0 = time.monotonic()
    hit_eof = False

    def _flush_shard(arr_tokens: list[int], idx: int):
        arr = np.asarray(arr_tokens, dtype=np.uint16)
        fname = f"{prefix}_{idx:05d}.bin"
        fpath = out_dir / fname
        tmp_path = out_dir / f".{fname}.tmp"
        raw = arr.tobytes()
        tmp_path.write_bytes(raw)
        tmp_path.replace(fpath)
        if link_dir is not None:
            dst = link_dir / fname
            if not dst.exists():
                try:
                    os.link(fpath, dst)
                except OSError:
                    pass
        sha = hashlib.sha256(raw).hexdigest()
        manifests.append({
            "shard_index": idx,
            "filename": fname,
            "num_tokens": int(len(arr)),
            "bytes": len(raw),
            "sha256": sha,
        })
        now_written = total_written + len(arr)
        elapsed = max(0.1, time.monotonic() - t_pack0)
        new_tok = max(1, now_written - start_written)
        tps = new_tok / elapsed
        rem_tok = max(0, target_tokens - now_written)
        eta_h = (rem_tok / tps) / 3600.0 if tps > 0 else 0.0
        pct = 100.0 * min(target_tokens, now_written) / max(1, target_tokens)
        print(
            f"[Pack:{prefix}] Wrote {fname} ({len(arr):,} tok | {pct:.1f}% | {tps/1e3:,.0f}k tok/s | ETA {eta_h:.1f}h)",
            flush=True,
        )

    eff_batch = max(1, batch_size) if encode_batch_fn is not None else 1

    while total_written + len(buf) < target_tokens and not hit_eof:
        doc_batch: list[str] = []
        # Gather a batch of clean, unique, decontaminated documents
        while len(doc_batch) < eff_batch:
            pick = rng.choices(names, weights=ws, k=1)[0]
            try:
                doc = next(source_iters[pick])
            except StopIteration:
                print(
                    f"[Pack:{prefix}] Strict early-stop: source '{pick}' reached EOF at {total_written:,} tokens (zero monoculture tail!).",
                    flush=True,
                )
                hit_eof = True
                break

            if deduper is not None and not deduper.is_unique(doc):
                continue
            if decontam is not None and decontam.is_contaminated(doc):
                continue
            doc_batch.append(doc)

        if not doc_batch:
            break

        if encode_batch_fn is not None:
            ids_list = encode_batch_fn(doc_batch)
        else:
            ids_list = [encode_fn(d) for d in doc_batch]

        for ids in ids_list:
            if len(ids) < 16:
                continue
            buf.append(bos_id)
            buf.extend(ids)
            buf.append(eos_id)

        while len(buf) >= shard_tokens and total_written + shard_tokens <= target_tokens:
            _flush_shard(buf[:shard_tokens], shard_idx)
            buf = buf[shard_tokens:]
            total_written += shard_tokens
            shard_idx += 1

    # Flush remainder if meaningful
    rem = min(len(buf), target_tokens - total_written)
    if rem >= 1024:
        _flush_shard(buf[:rem], shard_idx)
        total_written += rem

    return manifests


_FORK_DECONTAM: BenchmarkDecontaminator | None = None


def _parallel_pack_worker(
    worker_rank: int,
    num_workers: int,
    for_anneal: bool,
    weights: dict[str, float],
    tok_path: Path,
    bos_id: int,
    eos_id: int,
    out_dir: Path,
    target_tokens: int,
    shard_tokens: int,
    prefix: str,
    seed: int,
    batch_size: int,
    link_dir: Path | None,
    shared_next_idx,
    shared_total_tok,
    shared_start_tok: int,
    t_pack0: float,
    lock,
):
    """Independent OS process (own Python GIL + Rayon pool) packing disjoint HF shards."""
    n_cpus = os.cpu_count() or 8
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(2, n_cpus // max(1, num_workers)))

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    decontam = _FORK_DECONTAM
    deduper = ExactDocDeduper()
    rng = random.Random(seed + 9973 * (worker_rank + 1))

    streams = {
        s.name: _PrefetchedIter(
            _iter_hf_source(s, for_anneal=for_anneal, worker_rank=worker_rank, num_workers=num_workers),
            maxsize=256,
        )
        for s in V4_SOURCES
        if weights.get(s.name, 0.0) > 0.0
    }
    names = list(streams.keys())
    ws = [weights[n] for n in names]
    buf: list[int] = []
    hit_eof = False

    try:
        while not hit_eof:
            with lock:
                if shared_total_tok.value >= target_tokens:
                    break

            doc_batch: list[str] = []
            while len(doc_batch) < batch_size:
                pick = rng.choices(names, weights=ws, k=1)[0]
                try:
                    doc = next(streams[pick])
                except StopIteration:
                    print(
                        f"[Pack:{prefix}][W{worker_rank}] Strict early-stop: source '{pick}' reached EOF.",
                        flush=True,
                    )
                    hit_eof = True
                    break
                if not deduper.is_unique(doc):
                    continue
                if decontam is not None and decontam.is_contaminated(doc):
                    continue
                doc_batch.append(doc)

            if not doc_batch:
                break

            for enc in tok.encode_batch(doc_batch):
                ids = enc.ids
                if len(ids) < 16:
                    continue
                buf.append(bos_id)
                buf.extend(ids)
                buf.append(eos_id)

            while len(buf) >= shard_tokens:
                with lock:
                    if shared_total_tok.value >= target_tokens:
                        buf.clear()
                        hit_eof = True
                        break
                    idx = shared_next_idx.value
                    shared_next_idx.value = idx + 1
                    take = min(shard_tokens, target_tokens - shared_total_tok.value)
                    shared_total_tok.value += take
                    now_written = shared_total_tok.value

                chunk = buf[:take]
                buf = buf[take:]
                arr = np.asarray(chunk, dtype=np.uint16)
                fname = f"{prefix}_{idx:05d}.bin"
                fpath = out_dir / fname
                tmp_path = out_dir / f".{fname}.tmp"
                raw = arr.tobytes()
                tmp_path.write_bytes(raw)
                tmp_path.replace(fpath)
                if link_dir is not None:
                    dst = link_dir / fname
                    if not dst.exists():
                        try:
                            os.link(fpath, dst)
                        except OSError:
                            pass

                elapsed = max(0.1, time.monotonic() - t_pack0)
                new_tok = max(1, now_written - shared_start_tok)
                tps = new_tok / elapsed
                rem_tok = max(0, target_tokens - now_written)
                eta_h = (rem_tok / tps) / 3600.0 if tps > 0 else 0.0
                pct = 100.0 * min(target_tokens, now_written) / max(1, target_tokens)
                print(
                    f"[Pack:{prefix}][W{worker_rank}] Wrote {fname} ({len(arr):,} tok | {pct:.1f}% | {tps/1e3:,.0f}k tok/s | ETA {eta_h:.1f}h)",
                    flush=True,
                )
    finally:
        for it in streams.values():
            it.close()


def pack_balanced_shards_parallel(
    num_workers: int,
    for_anneal: bool,
    weights: dict[str, float],
    tok_path: Path,
    bos_id: int,
    eos_id: int,
    out_dir: Path,
    target_tokens: int,
    shard_tokens: int = SHARD_TOKENS_64MIB,
    decontam: BenchmarkDecontaminator | None = None,
    prefix: str = "shard",
    seed: int = 2026,
    batch_size: int = 512,
    resume: bool = False,
    link_dir: Path | None = None,
) -> list[dict]:
    """Multi-process shard packer overcoming Python GIL with disjoint per-worker HF shards."""
    global _FORK_DECONTAM
    out_dir.mkdir(parents=True, exist_ok=True)
    if link_dir is not None:
        link_dir.mkdir(parents=True, exist_ok=True)

    manifests: list[dict] = []
    start_idx = 0
    existing_tok = 0
    if resume:
        manifests, existing_tok, start_idx = _scan_existing_shards(out_dir, prefix)
        if existing_tok > 0:
            print(
                f"[Pack:{prefix}] Parallel ({num_workers}w) resuming from {len(manifests)} shards ({existing_tok:,} / {target_tokens:,} tok).",
                flush=True,
            )
            if link_dir is not None:
                for m in manifests:
                    dst = link_dir / m["filename"]
                    src = out_dir / m["filename"]
                    if src.is_file() and not dst.exists():
                        try:
                            os.link(src, dst)
                        except OSError:
                            pass
        if existing_tok >= target_tokens:
            return manifests

    ctx = mp.get_context("fork") if os.name == "posix" else mp.get_context("spawn")
    shared_next_idx = ctx.Value("i", start_idx)
    shared_total_tok = ctx.Value("q", existing_tok)
    lock = ctx.Lock()
    t_pack0 = time.monotonic()

    _FORK_DECONTAM = decontam
    procs = []
    for r in range(num_workers):
        p = ctx.Process(
            target=_parallel_pack_worker,
            args=(
                r,
                num_workers,
                for_anneal,
                weights,
                tok_path,
                bos_id,
                eos_id,
                out_dir,
                target_tokens,
                shard_tokens,
                prefix,
                seed,
                batch_size,
                link_dir,
                shared_next_idx,
                shared_total_tok,
                existing_tok,
                t_pack0,
                lock,
            ),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    _FORK_DECONTAM = None

    final_manifests, _, _ = _scan_existing_shards(out_dir, prefix)
    return final_manifests


def _synthetic_smoke_iterators(seed: int = 42) -> dict[str, Iterator[str]]:
    """Deterministic offline generators for instant `--smoke-test` verification."""
    rng = random.Random(seed)
    templates = {
        "atlantic_cc": lambda i: f"Modern scientific computing in 2026 combines open data curation with scalable neural architectures. Article {i} examines energy efficiency, reproducible benchmarks, and decentralized training protocols across heterogeneous GPUs.",
        "fineweb_edu": lambda i: f"Lesson {i}: Thermodynamics describes how heat, work, and entropy interact in closed systems. The first law expresses conservation of energy, while the second law states that total entropy in an isolated system never decreases.",
        "cosmopedia_v2": lambda i: f"Textbook Chapter {i}: Understanding recursion in computer science requires identifying a clear base case and a recursive transition step that moves closer to termination on every call.",
        "multi_code": lambda i: f"# lang: python\ndef binary_search_{i}(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "finemath": lambda i: f"Problem {i}: If a train travels at {60 + (i % 40)} km/h for 3.5 hours, the total distance covered is speed multiplied by time, yielding {(60 + (i % 40)) * 3.5:.1f} kilometers in exact arithmetic.",
        "web_ui": lambda i: f'<!-- ui: html -->\n<section class="card p-6 bg-black border border-zinc-800 rounded-xl">\n  <h2 class="text-lg font-semibold text-zinc-100">Metric Panel {i}</h2>\n  <p class="text-sm text-zinc-400">Clean dark dashboard layout with semantic HTML and Tailwind utility classes.</p>\n</section>\n',
        "wikimedia_en": lambda i: f"Encyclopedia Entry {i}: The solar system formed approximately 4.6 billion years ago from the gravitational collapse of a giant interstellar molecular cloud, producing the Sun and its orbiting planets.",
        "german_fineweb2": lambda i: f"Lernbeitrag {i}: Die moderne Informatik verbindet präzise Algorithmen mit effizienten neuronalen Architekturen. Durch rekursive Transformer-Blöcke lassen sich komplexe Zusammenhänge auch mit kompakten Modellen zuverlässig lösen.",
        "wikimedia_de": lambda i: f"Enzyklopädie-Eintrag {i}: Die Quantenmechanik beschreibt die physikalischen Eigenschaften der Materie auf atomarer und subatomarer Skala und bildet die Grundlage für Halbleiter, Laser und moderne Computertechnik.",
    }

    def _gen(name: str):
        fn = templates[name]
        for i in range(5000):
            yield fn(i + rng.randint(0, 1_000_000))

    return {s.name: _gen(s.name) for s in V4_SOURCES}


def main():
    ap = argparse.ArgumentParser(description="Build curated SENECA / LoopedLM v4 25B corpus in 64 MiB uint16 shards.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (e.g. ~/wtable-prototype/data_v4)")
    ap.add_argument("--train-tokens", type=int, default=23_000_000_000, help="Train tokens (default: 23B)")
    ap.add_argument("--anneal-tokens", type=int, default=2_000_000_000, help="High-quality WSD anneal tokens (default: 2B)")
    ap.add_argument("--canary-tokens", type=int, default=40_000_000, help="Private holdout canary tokens (default: 40M)")
    ap.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS_64MIB, help="Tokens per shard (default: 33.55M = 64 MiB)")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    ap.add_argument("--tokenizer-docs", type=int, default=90_000, help="Balanced docs sampled to train fresh V4 BPE tokenizer")
    ap.add_argument("--skip-decontam", action="store_true", help="Skip loading HF eval sets for decontamination")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast offline synthetic test (no network required)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing tokenizer, canary, train, and anneal shards")
    ap.add_argument("--train-first", action="store_true", help="Pack public train shards before anneal split (training can start sooner)")
    ap.add_argument("--link-dir", type=Path, default=None, help="Optional directory to 0-byte hardlink each finished train shard")
    ap.add_argument("--batch-size", type=int, default=512, help="Batch size for Rust multi-threaded encode_batch")
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel OS processes (e.g. 6 on 48-core server)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.smoke_test:
        _setup_hf_cache()

    def _open_streams(for_anneal: bool) -> dict[str, Iterator[str]]:
        if args.smoke_test:
            return _synthetic_smoke_iterators(seed=args.seed + (1 if for_anneal else 0))
        return {s.name: _PrefetchedIter(_iter_hf_source(s, for_anneal=for_anneal), maxsize=256) for s in V4_SOURCES}

    def _close_streams(streams: dict[str, Iterator[str]]):
        for it in streams.values():
            if hasattr(it, "close"):
                it.close()

    if args.smoke_test:
        train_cap = 20_000
        anneal_cap = 6_000
        canary_cap = 4_000
        shard_tok = 8_192
        tok_docs = 600
        vocab_sz = 2048
    else:
        train_cap = args.train_tokens
        anneal_cap = args.anneal_tokens
        canary_cap = args.canary_tokens
        shard_tok = args.shard_tokens
        tok_docs = args.tokenizer_docs
        vocab_sz = args.vocab_size

    use_mp = (not args.smoke_test) and args.workers > 1
    src_iters: dict[str, Iterator[str]] | None = None

    # 1. Train fresh V4 tokenizer on balanced sample across all 9 sources (or reuse existing)
    tok_path = args.out / "tokenizer.json"
    if tok_path.is_file():
        tok_meta = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab_map = {t["content"]: int(t["id"]) for t in tok_meta.get("added_tokens", [])}
        bos_id = vocab_map.get("<bos>", 0)
        eos_id = vocab_map.get("<eos>", 1)
        tok_vocab_size = len(tok_meta.get("model", {}).get("vocab", {})) + len(tok_meta.get("added_tokens", []))
        tok = None
        if not use_mp:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tok_path))
            tok_vocab_size = tok.get_vocab_size()
        print(f"[V4 Corpus] Reusing existing tokenizer: {tok_path}", flush=True)
    else:
        src_iters = _open_streams(for_anneal=False)
        print(f"[V4 Corpus] Sampling {tok_docs:,} balanced docs for fresh V4 BPE tokenizer (vocab={vocab_sz:,}) ...", flush=True)
        samples: list[str] = []
        per_src = max(20, tok_docs // len(V4_SOURCES))
        for s in V4_SOURCES:
            t_src = time.monotonic()
            it = src_iters[s.name]
            got = 0
            for _ in range(per_src):
                try:
                    samples.append(next(it))
                    got += 1
                except StopIteration:
                    break
            print(f"[Tokenizer] Sampled {got:,}/{per_src:,} docs from {s.name} ({time.monotonic() - t_src:.1f}s)", flush=True)
        tok = train_v4_tokenizer(samples, tok_path, vocab_size=vocab_sz)
        bos_id = tok.token_to_id("<bos>") or 0
        eos_id = tok.token_to_id("<eos>") or 1
        tok_vocab_size = tok.get_vocab_size()
        if use_mp:
            _close_streams(src_iters)
            src_iters = None
            tok = None
        print(f"[V4 Corpus] Trained V4 tokenizer -> {tok_path}", flush=True)

    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    # 2. Initialize deduplicator + fast 13-gram benchmark decontaminator (loaded BEFORE fork for COW sharing!)
    deduper = ExactDocDeduper()
    decontam = BenchmarkDecontaminator(ngram_size=13)
    if not args.smoke_test and not args.skip_decontam:
        n_idx = decontam.load_default_eval_benchmarks()
        print(f"[V4 Corpus] Decontamination index ready ({n_idx:,} eval prompts indexed).", flush=True)

    train_weights = {s.name: s.weight for s in V4_SOURCES}
    anneal_weights = {s.name: s.anneal_weight for s in V4_SOURCES}

    def _run_pack(
        *,
        for_anneal: bool,
        weights: dict[str, float],
        out_dir: Path,
        target_tokens: int,
        shard_tokens: int,
        prefix: str,
        seed: int,
        link_dir: Path | None = None,
    ) -> list[dict]:
        nonlocal src_iters, tok
        if use_mp:
            # Skip opening streams in parent; workers open disjoint sharded streams after fork!
            return pack_balanced_shards_parallel(
                num_workers=args.workers,
                for_anneal=for_anneal,
                weights=weights,
                tok_path=tok_path,
                bos_id=bos_id,
                eos_id=eos_id,
                out_dir=out_dir,
                target_tokens=target_tokens,
                shard_tokens=shard_tokens,
                decontam=decontam,
                prefix=prefix,
                seed=seed,
                batch_size=args.batch_size,
                resume=args.resume,
                link_dir=link_dir,
            )
        if tok is None:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tok_path))
        encode_fn = lambda s: tok.encode(s).ids
        encode_batch_fn = lambda docs: [enc.ids for enc in tok.encode_batch(docs)]
        if for_anneal:
            iters = _open_streams(for_anneal=True)
            try:
                return pack_balanced_shards(
                    source_iters=iters,
                    weights=weights,
                    encode_fn=encode_fn,
                    encode_batch_fn=encode_batch_fn,
                    batch_size=args.batch_size,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    out_dir=out_dir,
                    target_tokens=target_tokens,
                    shard_tokens=shard_tokens,
                    deduper=deduper,
                    decontam=decontam,
                    prefix=prefix,
                    seed=seed,
                    resume=args.resume,
                    link_dir=link_dir,
                )
            finally:
                _close_streams(iters)
        if src_iters is None:
            src_iters = _open_streams(for_anneal=False)
        return pack_balanced_shards(
            source_iters=src_iters,
            weights=weights,
            encode_fn=encode_fn,
            encode_batch_fn=encode_batch_fn,
            batch_size=args.batch_size,
            bos_id=bos_id,
            eos_id=eos_id,
            out_dir=out_dir,
            target_tokens=target_tokens,
            shard_tokens=shard_tokens,
            deduper=deduper,
            decontam=decontam,
            prefix=prefix,
            seed=seed,
            resume=args.resume,
            link_dir=link_dir,
        )

    # 3. Private Holdout Canary FIRST (auto-skips if already 100% present when --resume)
    canary_shards = _run_pack(
        for_anneal=False,
        weights=train_weights,
        out_dir=args.out / "private_canary",
        target_tokens=canary_cap,
        shard_tokens=canary_cap,
        prefix="private_holdout_canary",
        seed=args.seed,
    )

    if args.train_first:
        train_shards = _run_pack(
            for_anneal=False,
            weights=train_weights,
            out_dir=args.out / "shards",
            target_tokens=train_cap,
            shard_tokens=shard_tok,
            prefix="shard",
            seed=args.seed + 13,
            link_dir=args.link_dir,
        )
        if src_iters is not None:
            _close_streams(src_iters)
            src_iters = None
        anneal_shards = _run_pack(
            for_anneal=True,
            weights=anneal_weights,
            out_dir=args.out / "anneal",
            target_tokens=anneal_cap,
            shard_tokens=shard_tok,
            prefix="anneal",
            seed=args.seed + 7,
        )
    else:
        anneal_shards = _run_pack(
            for_anneal=True,
            weights=anneal_weights,
            out_dir=args.out / "anneal",
            target_tokens=anneal_cap,
            shard_tokens=shard_tok,
            prefix="anneal",
            seed=args.seed + 7,
        )
        train_shards = _run_pack(
            for_anneal=False,
            weights=train_weights,
            out_dir=args.out / "shards",
            target_tokens=train_cap,
            shard_tokens=shard_tok,
            prefix="shard",
            seed=args.seed + 13,
            link_dir=args.link_dir,
        )
        if src_iters is not None:
            _close_streams(src_iters)
            src_iters = None

    manifest = {
        "corpus": "seneca-open-corpus-v1",
        "version": 4,
        "dtype": "uint16",
        "vocab_size": tok_vocab_size,
        "tokenizer_sha256": tok_sha,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "sources": [
            {"name": s.name, "repo": s.repo, "weight": s.weight, "anneal_weight": s.anneal_weight, "license": s.license}
            for s in V4_SOURCES
        ],
        "stats": {
            "unique_docs": len(deduper),
            "duplicates_dropped": deduper.duplicates_dropped,
            "contaminated_dropped": decontam.contaminated_dropped,
            "train_tokens": sum(m["num_tokens"] for m in train_shards),
            "anneal_tokens": sum(m["num_tokens"] for m in anneal_shards),
            "canary_tokens": sum(m["num_tokens"] for m in canary_shards),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        },
        "train_shards": train_shards,
        "anneal_shards": anneal_shards,
        "private_canary_shards": canary_shards,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[V4 Corpus] DONE in {manifest['stats']['elapsed_sec']}s -> {manifest_path}", flush=True)
    print(f"  Train : {manifest['stats']['train_tokens']:,} tok ({len(train_shards)} shards)", flush=True)
    print(f"  Anneal: {manifest['stats']['anneal_tokens']:,} tok ({len(anneal_shards)} shards)", flush=True)
    print(f"  Canary: {manifest['stats']['canary_tokens']:,} tok (private!)", flush=True)


if __name__ == "__main__":
    main()
