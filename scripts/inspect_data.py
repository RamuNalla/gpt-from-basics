"""Inspect a TinyStories text file: story count, length stats, samples, non-ASCII characters.

Usage:
    python scripts/inspect_data.py data/TinyStoriesV2-GPT4-valid.txt
    python scripts/inspect_data.py data/TinyStoriesV2-GPT4-train.txt --samples 3 --seed 0
"""
import argparse
import os
import random
import statistics
from collections import Counter

EOT = "<|endoftext|>"


def load_stories(path):
    """Read the whole file and split it into stories on the <|endoftext|> separator."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Pieces between separators; strip whitespace and drop empty pieces
    # (the file ends with a separator, which leaves an empty piece).
    stories = [s.strip() for s in text.split(EOT)]
    return [s for s in stories if s]


def percentile(sorted_values, p):
    """p-th percentile (0-100) of an already sorted list, nearest-rank method."""
    index = min(len(sorted_values) - 1, int(len(sorted_values) * p / 100))
    return sorted_values[index]


def describe(name, values):
    """Print min / median / mean / 95th percentile / max for a list of numbers."""
    v = sorted(values)
    print(
        f"  {name:<6} min={v[0]:>6}  median={int(statistics.median(v)):>6}  "
        f"mean={statistics.fmean(v):>8.1f}  p95={percentile(v, 95):>6}  max={v[-1]:>6}"
    )


def count_non_ascii(stories):
    """Count each non-ASCII character. Skips pure-ASCII stories with the fast str.isascii()."""
    counter = Counter()
    for s in stories:
        if not s.isascii():
            counter.update(c for c in s if ord(c) > 127)
    return counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="path to a TinyStories .txt file")
    parser.add_argument("--samples", type=int, default=3, help="how many random stories to print")
    parser.add_argument("--seed", type=int, default=0, help="seed so the samples are repeatable")
    args = parser.parse_args()

    stories = load_stories(args.path)
    char_lens = [len(s) for s in stories]
    word_lens = [len(s.split()) for s in stories]

    # 1. File size and totals
    size_mb = os.path.getsize(args.path) / 1e6
    print(f"File: {args.path}")
    print(f"Size: {size_mb:.1f} MB | stories: {len(stories):,} | total chars: {sum(char_lens):,}")

    # 2. Length statistics
    print("Story length:")
    describe("chars", char_lens)
    describe("words", word_lens)

    # 3. Non-ASCII characters
    non_ascii = count_non_ascii(stories)
    n_stories_non_ascii = sum(1 for s in stories if not s.isascii())
    print(
        f"Non-ASCII: {len(non_ascii)} distinct characters, {sum(non_ascii.values()):,} occurrences, "
        f"in {n_stories_non_ascii:,} stories"
    )
    for ch, n in non_ascii.most_common(15):
        print(f"  {ch!r} (U+{ord(ch):04X}): {n:,}")

    # 4. Random sample stories (repeatable via the seed)
    rng = random.Random(args.seed)
    for i, s in enumerate(rng.sample(stories, min(args.samples, len(stories))), 1):
        print(f"\n--- sample {i} ({len(s)} chars, {len(s.split())} words) ---\n{s}")


if __name__ == "__main__":
    main()
