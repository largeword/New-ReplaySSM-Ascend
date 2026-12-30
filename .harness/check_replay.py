"""Exhaust the fixed per-request policy on the installed page geometry."""

from itertools import product

from replayssm_ascend.layout import GDNReplayLayout


def expected_plan(layout, pending, accepted, boundary, moved):
    """One active row. The accepted prefix includes the ordinary target step."""
    if not 0 <= pending <= layout.capacity - layout.query_len:
        raise ValueError("verify would overrun the page")
    if not 1 <= accepted <= layout.query_len:
        raise ValueError("invalid accepted prefix")
    total = pending + accepted
    if boundary or moved or total >= layout.flush_threshold:
        return total, 0
    return 0, total


def main():
    cases = 0
    for (keys, heads), d in product(((4, 8), (4, 12), (8, 24)), (1, 3, 7)):
        layout = GDNReplayLayout(heads, d, 128, 128, keys)
        if (layout.flush_threshold, layout.capacity, layout.query_len) != (d, 2 * d, d + 1):
            raise AssertionError(layout)
        for p, n, boundary, moved in product(range(d), range(1, d + 2), (False, True), (False, True)):
            flushed, kept = expected_plan(layout, p, n, boundary, moved)
            if (
                flushed + kept != p + n
                or kept + layout.query_len > layout.capacity
                or flushed > layout.capacity
                or (boundary or moved)
                and kept
            ):
                raise AssertionError((heads, d, p, n, boundary, moved))
            cases += 1
        for p, n in ((d, 1), (-1, 1), (0, 0), (0, d + 2)):
            try:
                expected_plan(layout, p, n, False, False)
            except ValueError:
                continue
            raise AssertionError((heads, d, p, n))
    print(f"ReplaySSM layout and CPU policy passed for {cases} valid cases")


if __name__ == "__main__":
    main()
