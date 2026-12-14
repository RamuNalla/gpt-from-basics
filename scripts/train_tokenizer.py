"""Train the BPE tokenizer on the first N MB of TinyStories and report how well it does.

Usage:
    python3 scripts/train_tokenizer.py
    python3 scripts/train_tokenizer.py --megabytes 20 --vocab-size 1000   # quick trial
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.bpe import EOT, BPETokenizer, count_chunks  # noqa: E402


def read_head(path, megabytes):
    """First `megabytes` MB of a text file, cut after the last complete story."""
    with open(path, "rb") as f:
        raw = f.read(int(megabytes * 1e6))
    text = raw.decode("utf-8", errors="ignore")  # a cut mid-character is dropped
    end = text.rfind(EOT)
    return text[: end + len(EOT)] if end != -1 else text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-path", default="data/TinyStoriesV2-GPT4-train.txt")
    p.add_argument("--valid-path", default="data/TinyStoriesV2-GPT4-valid.txt")
    p.add_argument("--megabytes", type=float, default=200)
    p.add_argument("--vocab-size", type=int, default=4095, help="bytes + merges; <|endoftext|> becomes the next id")
    p.add_argument("--out", default="results/tokenizer.json")
    p.add_argument("--log-every", type=int, default=250)
    args = p.parse_args()

    t0 = time.time()
    text = read_head(args.train_path, args.megabytes)
    print(f"Read {len(text) / 1e6:.1f}M characters, {text.count(EOT):,} stories ({time.time() - t0:.1f}s)")

    t0 = time.time()
    counts = count_chunks([text])
    print(f"Counted chunks: {len(counts):,} unique, {sum(counts.values()):,} total ({time.time() - t0:.1f}s)")

    t0 = time.time()
    tok = BPETokenizer.train(counts, args.vocab_size, log_every=args.log_every)
    print(f"Trained {len(tok.merges):,} merges in {time.time() - t0:.1f}s; <|endoftext|> id = {tok.eot_id}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tok.save(args.out)
    print(f"Saved to {args.out}")

    # Evaluate on held-out validation text.
    valid = read_head(args.valid_path, 5)
    t0 = time.time()
    ids = tok.encode(valid)
    enc_time = time.time() - t0
    n_chars, n_tokens, n_stories = len(valid), len(ids), valid.count(EOT)
    print(f"\nValidation sample: {n_chars:,} chars -> {n_tokens:,} tokens ({enc_time:.1f}s)")
    print(f"  chars/token = {n_chars / n_tokens:.2f} | tokens/story = {n_tokens / n_stories:.0f}")
    print(f"  round-trip exact: {tok.decode(ids) == valid}")

    longest = sorted(range(256, tok.eot_id), key=lambda i: -len(tok.vocab[i]))[:10]
    print("  longest tokens:", [tok.vocab[i].decode("utf-8", errors="replace") for i in longest])
    demo = "Once upon a time, there was a little girl named Lily."
    pieces = [tok.vocab[i].decode("utf-8", errors="replace") for i in tok.encode(demo)]
    print(f"  demo: {pieces}")


if __name__ == "__main__":
    main()
