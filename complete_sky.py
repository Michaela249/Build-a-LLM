"""
Load the tiny transformer trained by train.py and complete "The sky is" 100 times.
Results are saved to sky_completions.txt.

Usage (from the folder that contains train.py):
    python complete_sky.py
    python complete_sky.py --checkpoint outputs/run_YYYYMMDD_HHMMSS/checkpoint.pt

By default the newest outputs/run_*/checkpoint.pt is used. Completion i uses
seed (--seed + i), so the whole file is reproducible.

Note: the model only knows tokens that occur in fineweb_corpus.txt. Any prompt
token outside that vocabulary has no embedding and cannot be fed to the model;
the script reports such tokens in the console and in the output file header.
"""
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import tiktoken

from prepare_tokens import ENCODING
from train import TinyGPT


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="path to checkpoint.pt (default: newest run)")
    p.add_argument("--prompt", default="The sky is")
    p.add_argument("--n", type=int, default=100, help="number of completions")
    p.add_argument("--max-new-tokens", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0, help="completion i uses seed + i")
    p.add_argument("--out", default="sky_completions.txt")
    return p.parse_args()


def find_checkpoint(path):
    if path:
        return Path(path)
    found = sorted(Path("outputs").glob("run_*/checkpoint.pt"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("No checkpoint found in outputs/run_*/. Run train.py first or pass --checkpoint.")
    return found[-1]


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Your own checkpoint from train.py; fall back if the safe loader rejects a type in it.
        return torch.load(path, map_location="cpu", weights_only=False)


@torch.no_grad()
def complete(model, prompt_internal, internal_to_orig, args, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.tensor([prompt_internal], dtype=torch.long)
    new_orig = []
    for _ in range(args.max_new_tokens):
        logits = model(idx[:, -model.ctx:])[:, -1, :] / args.temperature
        if args.top_k:
            k = min(args.top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        new_orig.append(internal_to_orig[nxt.item()])
    return new_orig


def main():
    args = parse_args()
    ckpt_path = find_checkpoint(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path)
    cfg = ckpt["config"]
    internal_to_orig = ckpt["internal_to_orig"]
    orig_to_internal = {t: i for i, t in enumerate(internal_to_orig)}

    model = TinyGPT(cfg["vocab_size"], cfg["ctx"], cfg["d_model"], cfg["layers"],
                    cfg["heads"], cfg["dropout"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    enc = tiktoken.get_encoding(ENCODING)

    prompt_orig = enc.encode_ordinary(args.prompt)
    unknown = [enc.decode([t]) for t in prompt_orig if t not in orig_to_internal]
    prompt_internal = [orig_to_internal[t] for t in prompt_orig if t in orig_to_internal]
    if unknown:
        print(f"WARNING: prompt tokens not in the training vocabulary (model cannot see them): {unknown}")
    if not prompt_internal:
        raise SystemExit("None of the prompt tokens are in the training vocabulary.")
    fed_text = enc.decode([internal_to_orig[i] for i in prompt_internal])

    print(f"Checkpoint: {ckpt_path} (step {ckpt.get('step')}, final loss {ckpt.get('final_loss')})")
    print(f"Prompt: {args.prompt!r} | tokens fed to the model: {fed_text!r}")

    lines = []
    for i in range(args.n):
        new = complete(model, prompt_internal, internal_to_orig, args, args.seed + i)
        text = args.prompt + enc.decode(new)
        text = " ".join(text.split("\n"))  # keep one completion per line
        lines.append(f"{i + 1:03d}\t{text}")
        print(lines[-1], flush=True)

    header = [
        f"# generated: {datetime.now().isoformat(timespec='seconds')}",
        f"# checkpoint: {ckpt_path}",
        f"# training step: {ckpt.get('step')} | final training loss: {ckpt.get('final_loss')}",
        f"# prompt: {args.prompt!r} | tokens fed to the model: {fed_text!r}",
        f"# out-of-vocabulary prompt tokens: {unknown if unknown else 'none'}",
        f"# n={args.n} max_new_tokens={args.max_new_tokens} temperature={args.temperature} "
        f"top_k={args.top_k} seeds={args.seed}..{args.seed + args.n - 1}",
        "",
    ]
    Path(args.out).write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(f"\nSaved {args.n} completions to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
