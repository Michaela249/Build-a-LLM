"""
Pick a short sentence that appears exactly in fineweb_corpus.txt, use its first few
words as the prompt, and generate 100 completions with the trained tiny model.
Results are saved to corpus_completions.txt.

Usage (from the folder that contains train.py and complete_sky.py):
    python complete_corpus_sentence.py
    python complete_corpus_sentence.py --checkpoint outputs/run_YYYYMMDD_HHMMSS/checkpoint.pt

How the sentence is chosen (deterministic, no randomness):
  1. Split the corpus into sentences at . ! ? followed by a space.
  2. Keep "clean" short sentences: --min-words..--max-words words, starting with a
     capital letter, ending in . ! or ?, without table pipes, URLs or many digits.
  3. Rank them by how common their opening word is among all sentence openings in the
     corpus (e.g. "The", "It"), then by shorter length, then by position in the corpus.
  4. Take the first --beginning-words words as the beginning. Encode it exactly as it
     will be fed to the model and check that every o200k token is in the checkpoint's
     saved vocabulary. If any token is missing, move on to the next candidate.
"""
import argparse
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import tiktoken

from complete_sky import complete, find_checkpoint, load_checkpoint
from prepare_tokens import ENCODING, read_corpus
from train import TinyGPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="path to checkpoint.pt (default: newest run)")
    p.add_argument("--corpus", default="fineweb_corpus.txt")
    p.add_argument("--beginning-words", type=int, default=3)
    p.add_argument("--min-words", type=int, default=5)
    p.add_argument("--max-words", type=int, default=12)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="completion i uses seed + i")
    p.add_argument("--out", default="corpus_completions.txt")
    return p.parse_args()


def split_sentences(corpus):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", corpus) if s.strip()]


def is_clean(sentence, min_words, max_words):
    words = sentence.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if not sentence[0].isupper() or sentence[-1] not in ".!?":
        return False
    if any(c in sentence for c in "|@*[]{}") or "http" in sentence or "www." in sentence:
        return False
    if sum(c.isdigit() for c in sentence) > 2:
        return False
    letters = sum(c.isalpha() for c in sentence)
    return letters / len(sentence) > 0.7


def main():
    args = parse_args()
    corpus = read_corpus(args.corpus)
    enc = tiktoken.get_encoding(ENCODING)

    ckpt_path = find_checkpoint(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]
    internal_to_orig = ckpt["internal_to_orig"]
    orig_to_internal = {t: i for i, t in enumerate(internal_to_orig)}

    sentences = split_sentences(corpus)
    opening_counts = Counter(s.split()[0] for s in sentences)
    candidates = [(i, s) for i, s in enumerate(sentences)
                  if is_clean(s, args.min_words, args.max_words)
                  and len(s.split()) > args.beginning_words]
    candidates.sort(key=lambda c: (-opening_counts[c[1].split()[0]], len(c[1].split()), c[0]))

    chosen, beginning, prompt_orig, rejected = None, None, None, []
    for _, sentence in candidates:
        assert sentence in corpus  # appears exactly in the corpus
        begin = " ".join(sentence.split()[:args.beginning_words])
        ids = enc.encode_ordinary(begin)
        missing = [enc.decode([t]) for t in ids if t not in orig_to_internal]
        if missing:
            rejected.append((sentence, begin, missing))
            continue
        chosen, beginning, prompt_orig = sentence, begin, ids
        break

    if chosen is None:
        raise SystemExit(f"No suitable sentence found among {len(candidates)} candidates; "
                         "try --beginning-words 2 or a wider --min-words/--max-words range.")

    print(f"Checkpoint: {ckpt_path} (step {ckpt.get('step')}, final loss {ckpt.get('final_loss')})")
    print(f"Candidates: {len(candidates)} | rejected before choosing: {len(rejected)}")
    for s, b, m in rejected:
        print(f"  skipped {b!r} (from {s!r}): tokens not in vocab {m}")
    print(f"Chosen sentence: {chosen!r}")
    print(f"Beginning:       {beginning!r} -> o200k tokens {prompt_orig}")
    print(f"All beginning tokens in saved vocabulary: yes\n")

    model = TinyGPT(cfg["vocab_size"], cfg["ctx"], cfg["d_model"], cfg["layers"],
                    cfg["heads"], cfg["dropout"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    prompt_internal = [orig_to_internal[t] for t in prompt_orig]

    lines = []
    for i in range(args.n):
        new = complete(model, prompt_internal, internal_to_orig, args, args.seed + i)
        text = " ".join((beginning + enc.decode(new)).split("\n"))
        lines.append(f"{i + 1:03d}\t{text}")
        print(lines[-1], flush=True)

    header = [
        f"# generated: {datetime.now().isoformat(timespec='seconds')}",
        f"# checkpoint: {ckpt_path}",
        f"# training step: {ckpt.get('step')} | final training loss: {ckpt.get('final_loss')}",
        f"# chosen sentence (exact corpus text): {chosen}",
        f"# beginning ({args.beginning_words} words): {beginning}",
        f"# beginning o200k token IDs: {prompt_orig} (all present in saved vocabulary)",
        f"# opening word '{chosen.split()[0]}' starts {opening_counts[chosen.split()[0]]} "
        f"of {len(sentences)} corpus sentences",
        f"# candidates skipped for out-of-vocabulary tokens: {len(rejected)}",
        f"# n={args.n} max_new_tokens={args.max_new_tokens} temperature={args.temperature} "
        f"top_k={args.top_k} seeds={args.seed}..{args.seed + args.n - 1}",
        "",
    ]
    Path(args.out).write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(f"\nSaved {args.n} completions to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
