from src.data.bpe import get_pair_counts, merge


def test_merge_basic():
    assert merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]


def test_merge_overlap_goes_left_to_right():
    # [1,1,1] has the pair (1,1) at positions 0-1 and 1-2; left-to-right takes the first.
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge([1, 1, 1, 1], (1, 1), 9) == [9, 9]


def test_merge_absent_pair_unchanged():
    assert merge([1, 2, 3], (3, 1), 9) == [1, 2, 3]


def test_merge_edge_cases():
    assert merge([], (1, 2), 9) == []
    assert merge([1], (1, 2), 9) == [1]
    assert merge([1, 2], (1, 2), 9) == [9]


def test_merge_does_not_modify_input():
    ids = [1, 2, 3]
    merge(ids, (1, 2), 9)
    assert ids == [1, 2, 3]


def test_pair_counts_unweighted():
    assert get_pair_counts([[1, 2, 3], [1, 2]]) == {(1, 2): 2, (2, 3): 1}


def test_pair_counts_weighted():
    assert get_pair_counts([[1, 2, 3], [1, 2]], counts=[1, 5]) == {(1, 2): 6, (2, 3): 1}


def test_pair_counts_short_sequences():
    assert get_pair_counts([[], [7]]) == {}


def test_pair_counts_counts_overlaps():
    # [1,1,1] contains the pair (1,1) twice (positions 0-1 and 1-2).
    assert get_pair_counts([[1, 1, 1]]) == {(1, 1): 2}


# ---------- Stage B ----------
import pytest

from src.data.bpe import build_vocab, train_bpe


def test_train_hand_worked_example():
    # "aaabdaaabac": a=97 b=98 c=99 d=100.
    # Round 2 is a tie between (256,97) and (97,98) at count 2; the larger pair must win.
    merges = train_bpe({b"aaabdaaabac": 1}, vocab_size=259)
    assert merges == [((97, 97), 256), ((256, 97), 257), ((257, 98), 258)]


def test_train_vocab_size_is_exact():
    text = b"the quick brown fox jumps over the lazy dog " * 5
    words = {w: text.split().count(w) for w in set(text.split())}
    # 8 unique words, 32 letters: at most 32 - 8 = 24 merges exist, so ask for 14.
    merges = train_bpe(words, vocab_size=270)
    assert len(merges) == 270 - 256
    assert [m[1] for m in merges] == list(range(256, 270))


def test_train_is_deterministic():
    words = {b"low": 5, b"lower": 2, b"newest": 6, b"widest": 3}
    assert train_bpe(words, 280) == train_bpe(words, 280)


def test_train_weights_matter():
    # (c,d) is in a word that occurs 10 times, (a,b) in a word that occurs once.
    merges = train_bpe({b"ab": 1, b"cd": 10}, vocab_size=257)
    assert merges == [((99, 100), 256)]


def test_train_stops_when_nothing_left_to_merge():
    merges = train_bpe({b"ab": 1}, vocab_size=1000)
    assert merges == [((97, 98), 256)]  # one merge, then every word is a single token


def test_train_rejects_tiny_vocab():
    with pytest.raises(ValueError):
        train_bpe({b"ab": 1}, vocab_size=100)


def test_build_vocab():
    merges = train_bpe({b"aaabdaaabac": 1}, vocab_size=259)
    vocab = build_vocab(merges)
    assert vocab[97] == b"a"
    assert vocab[256] == b"aa"
    assert vocab[257] == b"aaa"
    assert vocab[258] == b"aaab"
    assert len(vocab) == 259


# ---------- Stage C ----------
from src.data.bpe import BPETokenizer

TEXTS = [
    "hello world",
    "Tom said, \"Let's play!\"",
    "café ñandú",
    "curly “quotes” and ’apostrophes’ — dash…",
    "emoji 😀 and 日本語",
    "",
]


def test_roundtrip_untrained_tokenizer():
    tok = BPETokenizer()  # no merges: ids are just the raw bytes
    for s in TEXTS:
        assert tok.decode(tok.encode(s)) == s


def test_roundtrip_trained_tokenizer():
    words = {b"the": 10, b"cat": 5, b"sat": 4, b"on": 6, b"mat": 3, b"hello": 2, b"world": 2}
    tok = BPETokenizer.train(words, vocab_size=300)
    for s in TEXTS + ["the cat sat on the mat"]:
        assert tok.decode(tok.encode(s)) == s


def test_encode_hand_worked_example():
    tok = BPETokenizer.train({b"aaabdaaabac": 1}, vocab_size=259)
    assert tok.encode("aaabdaaabac") == [258, 100, 258, 97, 99]


def test_merges_apply_in_learned_order():
    # Rule 1 merges (a,b)=256, rule 2 merges (b,c)=257. On "abc" both match, and the
    # earlier rule must win: [256, 99]. Applying rule 2 first would give [97, 257].
    tok = BPETokenizer(merges=[((97, 98), 256), ((98, 99), 257)])
    assert tok.encode("abc") == [256, 99]


def test_merges_build_on_earlier_merges():
    tok = BPETokenizer(merges=[((98, 99), 256), ((97, 256), 257)])
    assert tok.encode("abc") == [257]


def test_decode_partial_multibyte_does_not_crash():
    tok = BPETokenizer()
    ids = tok.encode("é")  # two bytes: [195, 169]
    assert len(ids) == 2
    assert tok.decode(ids[:1]) == "�"


def test_empty_and_single_character():
    tok = BPETokenizer.train({b"ab": 1}, vocab_size=257)
    assert tok.encode("") == []
    assert tok.encode("a") == [97]
    assert tok.decode([]) == ""


def test_trained_tokenizer_compresses():
    words = {b"the": 10, b"cat": 5, b"sat": 4, b"on": 6, b"mat": 3}
    tok = BPETokenizer.train(words, vocab_size=280)
    s = "the cat sat on the mat"
    assert len(tok.encode(s)) < len(s.encode("utf-8"))


# ---------- Stage D ----------
from src.data.bpe import EOT, count_chunks, split_chunks

CORPUS = (
    "Once upon a time, there was a little girl named Lily. She loved her cat, Tom! "
    "\"Let's play,\" said Lily. They played all day; it was 3 o'clock when Mom called.\n"
) * 20


def _replay_encode(tok, text):
    """Slow reference encoder: apply every merge, in learned order, to each chunk."""
    out = []
    for chunk in split_chunks(text):
        ids = list(chunk.encode("utf-8"))
        for pair, new_id in tok.merges:
            ids = merge(ids, pair, new_id)
        out.extend(ids)
    return out


def test_split_chunks_expected_pieces():
    assert split_chunks("Hello, world! It's 2 big.") == [
        "Hello", ",", " world", "!", " It", "'", "s", " 2", " big", ".",
    ]


def test_split_chunks_double_space():
    assert split_chunks("a  b") == ["a", " ", " b"]


def test_split_chunks_reassemble_exactly():
    for s in TEXTS + ["a  b\n\nc   ", "  leading", "trailing  ", "snake_case_name", "x\ty\r\nz"]:
        assert "".join(split_chunks(s)) == s


def test_merges_never_cross_chunk_boundaries():
    tok = BPETokenizer.train(count_chunks([CORPUS]), vocab_size=400)
    for token_id, data in tok.vocab.items():
        if token_id >= 256 and token_id != tok.eot_id:
            # a merged token may contain a space only at its start (" word"), never at its end
            assert not (len(data) > 1 and data.endswith(b" ") and data.strip() != b"")


def test_rank_based_encode_matches_replay():
    tok = BPETokenizer.train(count_chunks([CORPUS]), vocab_size=400)
    for s in [CORPUS, "Lily and Tom played!", "unseen words: zebra, quokka 42", ""]:
        assert tok.encode(s) == _replay_encode(tok, s)


def test_eot_id_and_roundtrip():
    tok = BPETokenizer.train(count_chunks([CORPUS]), vocab_size=300)
    assert tok.eot_id == 256 + len(tok.merges)
    assert tok.encode(EOT) == [tok.eot_id]
    s = f"first story.{EOT}second story.{EOT}"
    ids = tok.encode(s)
    assert ids.count(tok.eot_id) == 2
    assert tok.decode(ids) == s


def test_eot_never_produced_by_merges():
    tok = BPETokenizer.train(count_chunks([f"abc{EOT}abc{EOT}abc"] * 5), vocab_size=300)
    assert all(new_id != tok.eot_id for _, new_id in tok.merges)
    assert b"<|" not in b"".join(tok.vocab[i] for i in range(256, tok.eot_id))


def test_cache_does_not_change_results():
    tok = BPETokenizer.train(count_chunks([CORPUS]), vocab_size=350)
    first = tok.encode(CORPUS)
    second = tok.encode(CORPUS)  # now served from the cache
    assert first == second


def test_save_load_roundtrip(tmp_path):
    tok = BPETokenizer.train(count_chunks([CORPUS]), vocab_size=350)
    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = BPETokenizer.load(path)
    assert tok2.merges == tok.merges
    assert tok2.eot_id == tok.eot_id
    s = f"Lily and Tom played all day.{EOT}"
    assert tok2.encode(s) == tok.encode(s)
