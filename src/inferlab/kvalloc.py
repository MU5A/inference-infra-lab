"""Day 8 (label S): three ways to hand out a fixed number of KV cache cells, one cell per token.

FixedSlots  the memory is cut into equal slots and each sequence gets a whole one
FirstFit    each sequence reserves one contiguous region for its prompt plus its output limit, in
            the first hole that is large enough
Paged       the memory is cut into small blocks; a sequence gets blocks as it grows, from anywhere

`admit` reserves memory for a sequence that is about to hold `tokens` and may reach `limit`.
`grow` makes room for a sequence to hold `tokens`. Both return False when there is no room and then
change nothing. `reserved` is the number of cells that are not available to anybody else.
"""

from __future__ import annotations


class Allocator:
    grows = False  # True when a sequence can run out of memory after it was admitted

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be at least 1 cell")
        self.capacity = capacity
        self.no_hole = 0  # refusals although enough cells were free in total

    def fits_alone(self, limit: int) -> bool:
        return limit <= self.capacity


class FixedSlots(Allocator):
    def __init__(self, capacity: int, slot: int):
        super().__init__(capacity)
        if not 1 <= slot <= capacity:
            raise ValueError("a slot must hold at least 1 cell and fit in the memory")
        self.slot = slot
        self.count = capacity // slot
        self.held: set[int] = set()

    @property
    def reserved(self) -> int:
        return len(self.held) * self.slot

    def fits_alone(self, limit: int) -> bool:
        return limit <= self.slot

    def admit(self, seq: int, tokens: int, limit: int, spare: int = 0) -> bool:
        if len(self.held) >= self.count:
            return False
        self.held.add(seq)
        return True

    def grow(self, seq: int, tokens: int) -> bool:
        return tokens <= self.slot

    def free(self, seq: int) -> None:
        self.held.remove(seq)


class FirstFit(Allocator):
    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.regions: dict[int, tuple[int, int]] = {}  # sequence -> (start, length)

    @property
    def reserved(self) -> int:
        return sum(length for _, length in self.regions.values())

    def holes(self) -> list[tuple[int, int]]:
        out, at = [], 0
        for start, length in sorted(self.regions.values()):
            if start > at:
                out.append((at, start - at))
            at = start + length
        if at < self.capacity:
            out.append((at, self.capacity - at))
        return out

    def admit(self, seq: int, tokens: int, limit: int, spare: int = 0) -> bool:
        for start, length in self.holes():
            if length >= limit:
                self.regions[seq] = (start, limit)
                return True
        if self.capacity - self.reserved >= limit:
            self.no_hole += 1
        return False

    def grow(self, seq: int, tokens: int) -> bool:
        return tokens <= self.regions[seq][1]

    def free(self, seq: int) -> None:
        del self.regions[seq]


class Paged(Allocator):
    grows = True

    def __init__(self, capacity: int, block: int):
        super().__init__(capacity)
        if not 1 <= block <= capacity:
            raise ValueError("a block must hold at least 1 cell and fit in the memory")
        self.block = block
        self.blocks = capacity // block
        self.free_list = list(range(self.blocks - 1, -1, -1))
        self.table: dict[int, list[int]] = {}  # sequence -> its blocks, in token order

    @property
    def reserved(self) -> int:
        return (self.blocks - len(self.free_list)) * self.block

    def fits_alone(self, limit: int) -> bool:
        return self.needed(limit) <= self.blocks

    def needed(self, tokens: int) -> int:
        return -(-tokens // self.block)

    def admit(self, seq: int, tokens: int, limit: int, spare: int = 0) -> bool:
        """`spare` blocks must stay free, so that a newcomer does not at once starve the rest."""
        if len(self.free_list) < self.needed(tokens) + spare:
            return False
        self.table[seq] = []
        return self.grow(seq, tokens)

    def grow(self, seq: int, tokens: int) -> bool:
        extra = self.needed(tokens) - len(self.table[seq])
        if extra > len(self.free_list):
            return False
        for _ in range(extra):
            self.table[seq].append(self.free_list.pop())
        return True

    def cell(self, seq: int, position: int) -> int:
        """The physical cell of a sequence's token: what paged attention looks up."""
        return self.table[seq][position // self.block] * self.block + position % self.block

    def free(self, seq: int) -> None:
        self.free_list.extend(reversed(self.table.pop(seq)))
