"""A single CPU test allocation with aligned, coalescing, generation-checked views."""

from bisect import bisect_left
from dataclasses import dataclass
import time


class Exhausted(MemoryError):
    pass


def aligned(size):
    return (size + 511) // 512 * 512


@dataclass(frozen=True)
class Extent:
    start: int
    charged: int
    used: int
    generation: int


class Backing:
    def __init__(self, size):
        if size <= 0 or aligned(size) != size:
            raise ValueError("Aligned, positive slab capacity required")
        self.capacity = size
        self.tensor = bytearray(size)
        self.holes = [(0, size)]
        self.live = {}
        self.current = self.payload = self.peak = self.serial = self.denials = 0
        self.allocate_seconds = self.release_seconds = 0.0

    def reserve(self, size, high=False):
        start_time = time.perf_counter()
        n = aligned(size)
        if n <= 0:
            raise ValueError("Cannot store an empty record")
        indexes = range(len(self.holes) - 1, -1, -1) if high else range(len(self.holes))
        for i in indexes:
            start, end = self.holes[i]
            if end - start < n:
                continue
            address = end - n if high else start
            residual = (start, address) if high else (address + n, end)
            if end - start == n:
                self.holes.pop(i)
            else:
                self.holes[i] = residual
            self.serial += 1
            extent = Extent(address, n, size, self.serial)
            self.live[self.serial] = extent
            self.current += n
            self.payload += size
            self.peak = max(self.peak, self.current)
            self.allocate_seconds += time.perf_counter() - start_time
            return memoryview(self.tensor)[address : address + size], extent
        self.denials += 1
        self.allocate_seconds += time.perf_counter() - start_time
        raise Exhausted("No contiguous global extent")

    def release(self, extent):
        start_time = time.perf_counter()
        if self.live.get(extent.generation) != extent:
            raise RuntimeError("Stale global extent generation")
        del self.live[extent.generation]
        left, right = extent.start, extent.start + extent.charged
        index = bisect_left(self.holes, (left, right))
        if index and self.holes[index - 1][1] == left:
            left = self.holes.pop(index - 1)[0]
            index -= 1
        if index < len(self.holes) and self.holes[index][0] == right:
            right = self.holes.pop(index)[1]
        self.holes.insert(index, (left, right))
        self.current -= extent.charged
        self.payload -= extent.used
        self.release_seconds += time.perf_counter() - start_time

    def report(self):
        free = self.capacity - self.current
        if free != sum(b - a for a, b in self.holes):
            raise RuntimeError("Global free extent accounting diverged")
        largest = max((b - a for a, b in self.holes), default=0)
        return {
            "backing_bytes": self.capacity,
            "live_charged_bytes": self.current,
            "live_payload_bytes": self.payload,
            "peak_live_charged_bytes": self.peak,
            "free_bytes": free,
            "largest_free_bytes": largest,
            "external_fragmentation_bytes": free - largest,
            "alignment_waste_bytes": self.current - self.payload,
            "live_extents": len(self.live),
            "free_extents": len(self.holes),
            "extent_denials": self.denials,
            "allocate_seconds": self.allocate_seconds,
            "release_seconds": self.release_seconds,
        }

    def verify(self):
        intervals = self.holes + [
            (e.start, e.start + e.charged) for e in self.live.values()
        ]
        cursor = 0
        for a, b in sorted(intervals):
            if a != cursor or b <= a or a % 512 or b % 512:
                raise AssertionError("Corrupt slab partition")
            cursor = b
        if cursor != self.capacity:
            raise AssertionError("Incomplete slab partition")
        return self.report()
