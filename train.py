"""
Train a tiny, randomly initialized causal transformer on the FineWeb sample (CPU, ~60 s).

Pipeline
  1. Validate fineweb_tokens.txt against fineweb_corpus.txt (o200k_base); regenerate if needed.
  2. Remap the observed o200k token IDs to a compact internal vocabulary (0..V-1).
  3. Train a next-token-prediction transformer until the training-time budget is used up.
     Live lines: step | loss | elapsed time | tokens/second
  4. Generate text from the same prompt and the same sampling seed before training,
     every N updates, and at the end, streaming tokens as they are produced.
     Internal IDs are mapped back to o200k IDs for decoding.
  5. Save the log, loss plot, samples and checkpoint in outputs/run_<timestamp>/.

"elapsed" counts training time only; time spent generating samples is excluded from
the 60 s budget, so the run takes somewhat longer on the wall clock.
"""
import argparse
import codecs
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

from prepare_tokens import ENCODING, validate


# ---------------------------------------------------------------- utilities
class Tee:
    """Write everything printed to the console into a log file too."""
    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, "w", encoding="utf-8")

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default="fineweb_corpus.txt")
    p.add_argument("--tokens", default="fineweb_tokens.txt")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--seconds", type=float, default=60.0, help="training-time budget")
    p.add_argument("--seed", type=int, default=42, help="seed for init and batches")
    # model
    p.add_argument("--ctx", type=int, default=64)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    # sampling
    p.add_argument("--prompt", default="The company is")
    p.add_argument("--sample-every", type=int, default=20)
    p.add_argument("--sample-tokens", type=int, default=40)
    p.add_argument("--sample-seed", type=int, default=1234)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    return p.parse_args()


# ---------------------------------------------------------------- model
class TinyGPT(nn.Module):
    def __init__(self, vocab_size, ctx, d_model, n_layer, n_head, dropout):
        super().__init__()
        self.ctx = ctx
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model, n_head, dim_feedforward=4 * d_model, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        causal = torch.triu(torch.full((ctx, ctx), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, idx):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.blocks(x, mask=self.causal_mask[:T, :T], is_causal=True)
        return self.head(self.ln_f(x))


def get_batch(data, batch_size, ctx, gen):
    ix = torch.randint(0, len(data) - ctx - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x, y


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, enc, prompt_internal, internal_to_orig, args, label):
    """Sample with a fixed seed and stream decoded text to the console."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(args.sample_seed)
    idx = torch.tensor([prompt_internal], dtype=torch.long)
    prompt_orig = [internal_to_orig[i] for i in prompt_internal]

    print(f"\n--- sample [{label}] ---")
    print(enc.decode(prompt_orig), end="", flush=True)
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    new_orig = []
    for _ in range(args.sample_tokens):
        logits = model(idx[:, -model.ctx:])[:, -1, :] / args.temperature
        if args.top_k:
            k = min(args.top_k, logits.size(-1))
            kth = torch.topk(logits, k).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
        orig = internal_to_orig[nxt.item()]
        new_orig.append(orig)
        # tokens can split UTF-8 characters, so decode bytes incrementally
        print(utf8.decode(enc.decode_single_token_bytes(orig)), end="", flush=True)
    print(utf8.decode(b"", final=True))
    print("--- end sample ---\n", flush=True)
    model.train(was_training)
    return {
        "label": label,
        "prompt": enc.decode(prompt_orig),
        "text": enc.decode(prompt_orig + new_orig),
        "generated_token_ids_o200k": new_orig,
    }


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    run_dir = Path(args.out_dir) / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(sys.stdout, run_dir / "train_log.txt")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. tokens
    token_ids, report = validate(args.corpus, args.tokens,
                                 regenerated_path=run_dir / "fineweb_tokens_regenerated.txt")
    (run_dir / "token_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    enc = tiktoken.get_encoding(ENCODING)

    # 2. compact vocabulary
    internal_to_orig = sorted(set(token_ids))
    orig_to_internal = {t: i for i, t in enumerate(internal_to_orig)}
    data = torch.tensor([orig_to_internal[t] for t in token_ids], dtype=torch.long)
    V = len(internal_to_orig)
    if len(data) <= args.ctx + 1:
        raise SystemExit(f"Corpus has only {len(data)} tokens; reduce --ctx.")
    print(f"Corpus tokens: {len(data)} | compact vocab: {V} (of {enc.n_vocab} o200k IDs)")

    # prompt -> internal IDs (tokens never seen in the corpus cannot be represented)
    prompt_orig = enc.encode_ordinary(args.prompt)
    unknown = [t for t in prompt_orig if t not in orig_to_internal]
    if unknown:
        print(f"WARNING: prompt tokens not in corpus vocab, dropped: "
              f"{[enc.decode([t]) for t in unknown]}")
    prompt_internal = [orig_to_internal[t] for t in prompt_orig if t in orig_to_internal]
    if not prompt_internal:
        prompt_internal = [data[0].item()]
        print("WARNING: empty prompt after filtering; using the corpus's first token.")
    prompt_internal = prompt_internal[-args.ctx:]

    # 3. model
    model = TinyGPT(V, args.ctx, args.d_model, args.layers, args.heads, args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batch_gen = torch.Generator().manual_seed(args.seed)
    print(f"Model parameters: {n_params:,} | torch threads: {torch.get_num_threads()} | "
          f"budget: {args.seconds:.0f}s training time")

    config = vars(args) | {"vocab_size": V, "corpus_tokens": len(data), "n_params": n_params,
                           "encoding": ENCODING, "torch_version": torch.__version__,
                           "torch_threads": torch.get_num_threads()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    samples = [generate(model, enc, prompt_internal, internal_to_orig, args, "step 0 (before training)")]
    samples[-1]["step"] = 0

    csv_f = open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["step", "loss", "elapsed_s", "tokens_per_s"])

    print(f"{'step':>6} | {'loss':>8} | {'elapsed':>9} | {'tokens/s':>10}")
    steps, losses = [], []
    step, train_time, loss_val = 0, 0.0, float("nan")
    model.train()
    while train_time < args.seconds:
        t0 = time.perf_counter()
        x, y = get_batch(data, args.batch_size, args.ctx, batch_gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        dt = time.perf_counter() - t0
        train_time += dt
        step += 1
        loss_val = loss.item()
        tps = args.batch_size * args.ctx / dt
        print(f"{step:>6} | {loss_val:>8.4f} | {train_time:>8.2f}s | {tps:>10.0f}", flush=True)
        writer.writerow([step, f"{loss_val:.6f}", f"{train_time:.4f}", f"{tps:.1f}"])
        csv_f.flush()
        steps.append(step)
        losses.append(loss_val)
        if step % args.sample_every == 0:
            samples.append(generate(model, enc, prompt_internal, internal_to_orig, args, f"step {step}"))
            samples[-1]["step"] = step
    csv_f.close()

    samples.append(generate(model, enc, prompt_internal, internal_to_orig, args, f"final (step {step})"))
    samples[-1]["step"] = step

    # 5. save artifacts
    with open(run_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(run_dir / "samples.txt", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(f"=== {s['label']} ===\n{s['text']}\n\n")

    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "config": config,
        "internal_to_orig": internal_to_orig,  # index = internal ID, value = o200k ID
        "step": step,
        "train_seconds": train_time,
        "final_loss": loss_val,
    }, run_dir / "checkpoint.pt")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ema, smooth = None, []
    for l in losses:
        ema = l if ema is None else 0.95 * ema + 0.05 * l
        smooth.append(ema)
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, losses, alpha=0.35, label="loss per step")
    plt.plot(steps, smooth, label="EMA (0.95)")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.title(f"Tiny transformer on FineWeb sample ({train_time:.0f}s CPU training)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / "loss.png", dpi=150)

    print(f"Done: {step} steps, {train_time:.1f}s training time, final loss {loss_val:.4f}")
    print(f"Saved to {run_dir.resolve()}:")
    for name in ["train_log.txt", "train_log.csv", "loss.png", "samples.txt", "samples.jsonl",
                 "checkpoint.pt", "config.json", "token_validation.json"]:
        print(f"  {name}")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
