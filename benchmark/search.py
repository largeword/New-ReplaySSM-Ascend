"""Search client concurrency while ranking observed vLLM running peaks."""

from collections.abc import Callable


def search(
    min_batch: int,
    max_batch: int,
    mode: str,
    run: Callable[[int], int | None],
) -> tuple[int, int] | None:
    """Return (client batch, peak running) or None if no size qualifies.

    A valid latency miss returns None from run(). Measurement errors propagate.
    Two passes are required to win, and a miss on either attempt disqualifies
    that size. Keep the higher observed peak, breaking ties by smaller client
    batch. Binary search assumes monotone latency compliance, not peak size.
    """
    if not 1 <= min_batch <= max_batch:
        raise ValueError("Expected 1 <= min_batch <= max_batch")
    if mode not in ("binary", "full"):
        raise ValueError("Expected binary or full search")

    peaks: dict[int, int] = {}
    repeated: set[int] = set()

    def measure(size: int) -> int:
        peak = run(size)
        if peak is None:
            return 0
        if type(peak) is not int or peak <= 0:
            raise ValueError(f"Invalid observed running peak at client batch {size}: {peak!r}")
        return peak

    def probe(size: int, confirm: bool = False) -> bool:
        if size not in peaks:
            peaks[size] = measure(size)
        if confirm and size not in repeated:
            repeat = measure(size)
            peaks[size] = max(peaks[size], repeat) if peaks[size] and repeat else 0
            repeated.add(size)
        return peaks[size] > 0

    def boundary(high: int, confirm: bool = False) -> int:
        """Largest passing client batch, or min_batch - 1 if none passed."""
        if mode == "full":
            for size in range(high, min_batch - 1, -1):
                if peaks[size] and probe(size, confirm):
                    return size
            return min_batch - 1

        low = min_batch
        if probe(high, confirm):
            return high
        if not probe(low, confirm):
            return min_batch - 1
        while high - low > 1:
            mid = (low + high) // 2
            if probe(mid, confirm):
                low = mid
            else:
                high = mid
        return low

    if mode == "full":
        for size in range(min_batch, max_batch + 1):
            probe(size)
    else:
        probe(min_batch)

    limit = boundary(max_batch)
    if limit < max_batch:
        probe(limit + 1, confirm=True)
    if limit < min_batch:
        return None
    if not probe(limit, confirm=True):
        if limit == min_batch:
            return None
        # After an unstable boundary, require two passes during the lower search.
        limit = boundary(limit - 1, confirm=True)
        probe(limit + 1, confirm=True)

    # A smaller client batch may have achieved a larger running peak. Confirm
    # the best observed candidate even if it lies away from the latency boundary.
    for size in sorted(peaks, key=lambda b: (-peaks[b], b)):
        if peaks[size] and probe(size, confirm=True):
            return size, peaks[size]
    return None
