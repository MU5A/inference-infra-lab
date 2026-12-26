from __future__ import annotations

import random

import pytest

from inferlab.kvalloc import FirstFit, FixedSlots, Paged


def test_fixed_slots_hand_out_whole_slots_and_no_more():
    m = FixedSlots(100, 30)
    assert [m.admit(i, 1, 30) for i in range(4)] == [True, True, True, False]
    assert m.reserved == 90
    assert m.grow(0, 30) and not m.grow(0, 31)
    m.free(1)
    assert m.reserved == 60 and m.admit(9, 1, 30)
    assert m.fits_alone(30) and not m.fits_alone(31)


def test_first_fit_reuses_the_first_hole_that_is_large_enough():
    m = FirstFit(100)
    for seq, limit in ((0, 20), (1, 30), (2, 20)):
        assert m.admit(seq, 1, limit)
    m.free(0)
    m.free(2)
    assert m.holes() == [(0, 20), (50, 50)]
    assert m.admit(3, 1, 25) and m.regions[3] == (50, 25)
    assert m.admit(4, 1, 20) and m.regions[4] == (0, 20)
    assert m.reserved == 75
    assert m.grow(3, 25) and not m.grow(3, 26)


def test_first_fit_counts_a_refusal_only_when_the_free_memory_was_enough_but_split():
    m = FirstFit(100)
    for seq in range(5):
        assert m.admit(seq, 1, 20)
    m.free(1)
    m.free(3)
    assert not m.admit(8, 1, 41) and m.no_hole == 0  # 40 cells are free, so this is a plain no
    assert not m.admit(9, 1, 40) and m.no_hole == 1  # 40 are free, in two holes of 20


def test_paged_takes_blocks_only_as_tokens_need_them():
    m = Paged(70, 16)  # four blocks; the last six cells are never used
    assert m.admit(0, 16, 64) and m.reserved == 16
    assert m.grow(0, 16) and m.reserved == 16
    assert m.grow(0, 17) and m.reserved == 32
    assert m.fits_alone(64) and not m.fits_alone(65)


def test_a_paged_refusal_changes_nothing_and_spare_blocks_are_kept():
    m = Paged(64, 16)
    assert not m.admit(0, 33, 64, spare=2) and m.reserved == 0 and m.table == {}
    assert m.admit(0, 32, 64, spare=2)
    assert not m.grow(0, 65) and m.reserved == 32


def test_paged_never_gives_one_cell_to_two_tokens_and_gets_every_block_back():
    rng = random.Random(3)
    m = Paged(256, 8)
    size: dict[int, int] = {}
    scattered = False
    for step in range(3000):
        if size and rng.random() < 0.3:
            seq = rng.choice(sorted(size))
            m.free(seq)
            del size[seq]
        elif size and rng.random() < 0.6:
            seq = rng.choice(sorted(size))
            if m.grow(seq, size[seq] + 5):
                size[seq] += 5
        elif m.admit(step, 10, 100):
            size[step] = 10
        cells = [m.cell(s, i) for s, n in size.items() for i in range(n)]
        assert len(cells) == len(set(cells)) and all(0 <= c < 256 for c in cells)
        assert m.reserved == sum(m.needed(n) for n in size.values()) * 8
        scattered |= any(
            b - a != 1 for t in m.table.values() for a, b in zip(t, t[1:], strict=False)
        )
    assert scattered  # blocks of one sequence did end up apart
    for seq in list(size):
        m.free(seq)
    assert m.reserved == 0 and sorted(m.free_list) == list(range(32))


@pytest.mark.parametrize(
    "make", [lambda: FixedSlots(10, 11), lambda: Paged(10, 0), lambda: FirstFit(0)]
)
def test_impossible_sizes_are_refused(make):
    with pytest.raises(ValueError):
        make()
