"""
Download a raw text corpus from Hugging Face and write it in the
`<@x(x!>`-delimited one-doc-per-line format that finetune.build_dataset expects
(each document on its own line, internal newlines replaced by '<@x(x!>').

Output: <DATA_ROOT>/<dataset>/data.txt

Datasets are streamed (never fully materialized in memory). Run as a CPU job;
this is network-bound, not compute-bound.
"""

import argparse
import os
import re

from datasets import load_dataset
from transformers import AutoTokenizer

DATA_ROOT = os.environ.get("PM_DATA_ROOT", "data")  # where download_data.py writes <dataset>/data.txt

# Per-dataset source config. text_field = which column holds the document text.
# data_dir selects a subdirectory (used by the-stack to pick a language).
DATASETS = {
    "fineweb": dict(
        repo="HuggingFaceFW/fineweb",
        config="CC-MAIN-2025-26",
        data_dir=None,
        split="train",
        text_field="text",
        max_docs=1_010_000,
    ),
    "enron": dict(
        repo="corbt/enron-emails",
        config=None,
        data_dir=None,
        split="train",
        text_field="body",
        max_docs=None,          # take the whole corpus (~517K emails, ~175M tokens)
    ),
    "code": dict(
        repo="bigcode/the-stack",   # GATED: needs HF_TOKEN + accepted terms
        config=None,
        data_dir="data/python",     # python subset
        split="train",
        text_field="content",
        max_docs=100_000,           # ~2.8k tok/file -> ~280M tokens
    ),
    "pg19": dict(
        repo="emozilla/pg19",       # parquet mirror (deepmind/pg19 is script-based, unsupported)
        config=None,
        data_dir=None,
        split="train",
        text_field="text",
        max_docs=1_600,             # ~105.5k tok/book (measured) -> ~169M tokens (margin over 128M)
    ),
    "wildchat": dict(
        repo="allenai/WildChat",
        config=None,
        data_dir=None,
        split="train",
        text_field=None,
        serialize="conversation",   # join {role: content} turns
        lang_filter="English",      # ~51% English; ~1412 tok/conv
        max_docs=110_000,           # ~155M tokens (margin over 128M)
    ),
    "owm": dict(
        repo="open-web-math/open-web-math",
        config=None,
        data_dir=None,
        split="train",
        text_field="text",
        max_docs=85_000,            # ~1868 tok/doc -> ~159M tokens
    ),
}

# Run-1 slice sizes = ROWS consumed by Run-1, used as the Run-2 fresh-disjoint offset.
# wildchat: Run-1 streamed 110k English + 115,238 skipped = 225,238 rows; round up.
RUN1_SIZES = {"fineweb": 1_010_000, "code": 100_000, "pg19": 1_600,
              "enron": 517_401, "wildchat": 226_000, "owm": 85_000}


def extract_text(ex, cfg):
    """Return the document text for one row, or '' to skip."""
    if cfg.get("serialize") == "conversation":
        conv = ex.get("conversation") or []
        return "\n".join(f"{t.get('role')}: {t.get('content','')}" for t in conv).strip()
    val = ex.get(cfg["text_field"])
    return str(val).strip() if val else ""

DELIM = "<@x(x!>"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    p.add_argument("--out", default=None)
    p.add_argument("--tokenizer",
                   default="EleutherAI/pythia-1.4b",
                   help="Tokenizer used only for the token-count report.")
    p.add_argument("--count_tokens", action="store_true",
                   help="Tokenize every written doc to report exact total tokens "
                        "(slower). Off by default; a char/4 estimate is always printed.")
    p.add_argument("--offset", type=int, default=0,
                   help="Skip this many rows before writing (Run-2 fresh disjoint slice).")
    p.add_argument("--run2", action="store_true",
                   help="Convenience: set offset = Run-1 slice size for this dataset, "
                        "and write to <DATA_ROOT>/<dataset>_run2/data.txt.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = DATASETS[args.dataset]

    offset = args.offset
    subdir = args.dataset
    if args.run2:
        offset = RUN1_SIZES[args.dataset]   # skip the Run-1 slice → fresh disjoint data
        subdir = f"{args.dataset}_run2"
    out_path = args.out or os.path.join(DATA_ROOT, subdir, "data.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    max_docs = cfg["max_docs"]
    print(f"Dataset: {args.dataset}  repo={cfg['repo']} config={cfg['config']} "
          f"max_docs={max_docs} offset={offset} lang_filter={cfg.get('lang_filter')}", flush=True)
    print(f"Writing to: {out_path}", flush=True)

    ds = load_dataset(
        cfg["repo"], name=cfg["config"], data_dir=cfg.get("data_dir"),
        split=cfg["split"], streaming=True,
    )
    if offset:
        ds = ds.skip(offset)

    tok = None
    if args.count_tokens:
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    n_written = 0
    n_skipped = 0
    total_chars = 0
    total_tokens = 0
    lang = cfg.get("lang_filter")

    # Stop when max_docs are WRITTEN (not just streamed) — needed with lang_filter.
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in ds:
            if lang is not None and ex.get("language") != lang:
                n_skipped += 1
                continue
            text = extract_text(ex, cfg)
            if not text:
                n_skipped += 1
                continue
            line = re.sub(r"\n+", DELIM, text)
            f.write(line + "\n")
            n_written += 1
            total_chars += len(line)
            if tok is not None:
                total_tokens += len(tok.encode(text, add_special_tokens=False))
            if n_written % 25_000 == 0:
                print(f"  ... {n_written:,} docs written", flush=True)
            if max_docs is not None and n_written >= max_docs:
                break

    est_tokens = int(total_chars / 4)  # rough ~4 chars/token
    print(f"\nDone. Wrote {n_written:,} docs ({n_skipped:,} empty skipped)", flush=True)
    print(f"Total chars: {total_chars:,}", flush=True)
    print(f"Estimated tokens (chars/4): {est_tokens:,} (~{est_tokens/1e6:.1f}M)", flush=True)
    if tok is not None:
        print(f"Exact tokens: {total_tokens:,} (~{total_tokens/1e6:.1f}M)", flush=True)
    print(f"Need for 1M seqs x 128 tokens: 128,000,000 (~128M)", flush=True)
    check = total_tokens if tok is not None else est_tokens
    if check < 128_000_000:
        print("WARNING: fewer tokens than needed — build_dataset will CYCLE (duplicate) "
              "data to fill 1M sequences. This inflates memorization; consider a larger source.",
              flush=True)


if __name__ == "__main__":
    main()
