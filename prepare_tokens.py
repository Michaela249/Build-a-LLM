"""
Validate fineweb_tokens.txt against fineweb_corpus.txt with GPT-4o's o200k_base tokenizer.

- Encodes the corpus with tiktoken's o200k_base encoding.
- Compares the result with the comma-separated IDs in the tokens file.
- Checks that decoding the IDs gives back the corpus exactly.
- If the file is missing or does not match, writes the regenerated IDs to
  fineweb_tokens_regenerated.txt (the original file is never overwritten).

Run on its own:   python prepare_tokens.py
train.py also imports validate() from here, so training always uses IDs that match the corpus.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import tiktoken

ENCODING = "o200k_base"  # GPT-4o tokenizer


def read_corpus(path):
    # newline="" keeps the text byte-for-byte (no newline translation)
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    if text.startswith("﻿"):  # strip a BOM if an editor added one
        text = text[1:]
    return text


def read_token_file(path):
    raw = Path(path).read_text(encoding="utf-8")
    parts = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
    return [int(p) for p in parts]


def write_token_file(path, ids):
    Path(path).write_text(", ".join(str(i) for i in ids), encoding="utf-8")


def validate(corpus_path="fineweb_corpus.txt", tokens_path="fineweb_tokens.txt",
             regenerated_path="fineweb_tokens_regenerated.txt", verbose=True):
    """Return (token_ids, report). token_ids always match the corpus."""
    enc = tiktoken.get_encoding(ENCODING)
    corpus = read_corpus(corpus_path)
    expected = enc.encode_ordinary(corpus)

    report = {
        "encoding": ENCODING,
        "corpus_path": str(corpus_path),
        "tokens_path": str(tokens_path),
        "corpus_chars": len(corpus),
        "expected_token_count": len(expected),
        "roundtrip_decode_matches_corpus": enc.decode(expected) == corpus,
    }

    given = None
    try:
        given = read_token_file(tokens_path)
        report["given_token_count"] = len(given)
    except FileNotFoundError:
        report["error"] = "tokens file not found"
    except ValueError as e:
        report["error"] = f"tokens file could not be parsed as integers: {e}"

    match = given is not None and given == expected
    report["tokens_match_corpus"] = match

    if given is not None and not match:
        first = next((i for i, (a, b) in enumerate(zip(given, expected)) if a != b),
                     min(len(given), len(expected)))
        report["first_mismatch_index"] = first
        report["given_near_mismatch"] = given[first:first + 5]
        report["expected_near_mismatch"] = expected[first:first + 5]
        report["context_text"] = enc.decode(expected[max(0, first - 5):first + 5])

    if match:
        report["action"] = "used the provided token file"
    else:
        write_token_file(regenerated_path, expected)
        report["action"] = f"regenerated token IDs from the corpus -> {regenerated_path}"
        report["regenerated_path"] = str(regenerated_path)

    if verbose:
        print("=== Token validation (o200k_base) ===")
        for k, v in report.items():
            print(f"  {k}: {v}")
        print()
    return expected, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default="fineweb_corpus.txt")
    p.add_argument("--tokens", default="fineweb_tokens.txt")
    p.add_argument("--regenerated", default="fineweb_tokens_regenerated.txt")
    p.add_argument("--report", default="token_validation.json")
    a = p.parse_args()
    _, report = validate(a.corpus, a.tokens, a.regenerated)
    Path(a.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved to {a.report}")
    sys.exit(0)


if __name__ == "__main__":
    main()
