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
