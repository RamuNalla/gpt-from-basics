"""Byte-level BPE tokenizer, built in stages.

Stage A: get_pair_counts, merge.
Stage B: train_bpe, build_vocab.
"""


def get_pair_counts(ids_seqs, counts=None):
    """Count adjacent token pairs across many sequences.

    ids_seqs: list of token-id lists (one per unique word).
    counts:   optional list, same length, with how often each sequence occurs.
              If None, every sequence counts once.
    Returns a dict {(a, b): total_count}.
    """
    if counts is None:
        counts = [1] * len(ids_seqs)
    pair_counts = {}
    for ids, n in zip(ids_seqs, counts):
        for pair in zip(ids, ids[1:]):  # every adjacent (left, right) pair
            pair_counts[pair] = pair_counts.get(pair, 0) + n
    return pair_counts


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`, scanning left to right.

    Returns a new list; the input is not modified.
    """
    a, b = pair
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2  # skip both tokens we just merged
        else:
            out.append(ids[i])
            i += 1
    return out
