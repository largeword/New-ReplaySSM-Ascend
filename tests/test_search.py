from collections import Counter

import pytest

from benchmark.search import search


@pytest.mark.parametrize("mode", ["binary", "full"])
@pytest.mark.parametrize("low,high", [(1, 1), (5, 6), (4, 13), (1, 64)])
def test_every_monotone_boundary(mode, low, high):
    for limit in range(low - 1, high + 1):
        calls = Counter()

        def run(batch):
            assert low <= batch <= high
            calls[batch] += 1
            return batch if batch <= limit else None

        expected = (limit, limit) if limit >= low else None
        assert search(low, high, mode, run) == expected
        assert next(iter(calls)) == high
        assert all(count == (2 if batch == limit else 1) for batch, count in calls.items())
        if limit < high:
            assert calls[limit + 1] == 1
        if mode == "full":
            assert list(calls) == list(range(high, low - 1, -1))
        else:
            assert calls.total() <= 4 + (high - low).bit_length()


@pytest.mark.parametrize(
    "ceiling_results, expected, first_probes",
    [
        ([32, 32], (32, 32), [32, 32]),
        ([None], (16, 16), [32, 16]),
        ([32, None], (16, 16), [32, 32, 16]),
    ],
)
def test_binary_starts_at_requested_concurrency(ceiling_results, expected, first_probes):
    calls = []
    ceiling = iter(ceiling_results)

    def run(batch):
        calls.append(batch)
        if batch == 32:
            return next(ceiling)
        return batch if batch <= 16 else None

    assert search(1, 32, "binary", run) == expected
    assert calls[: len(first_probes)] == first_probes
    assert 1 not in calls
    assert all(calls.count(batch) == 1 for batch in calls if 16 < batch < 32)
    if expected[0] == 32:
        assert calls == [32, 32]


@pytest.mark.parametrize(
    "low, high, threshold, expected",
    [
        (1, 32, 11, [32, 16, 8, 12, 10, 11]),
        (1, 31, 3, [31, 15, 7, 3, 5, 4]),
        (6, 32, 6, [32, 16, 8, 6, 7]),
        (6, 32, 0, [32, 16, 8, 6]),
    ],
)
def test_halves_until_first_pass_then_bisects(low, high, threshold, expected):
    calls = []

    def run(batch):
        calls.append(batch)
        return batch if batch <= threshold else None

    winner = search(low, high, "binary", run)
    assert calls == expected + ([threshold] if threshold >= low else [])
    assert winner == ((threshold, threshold) if threshold >= low else None)


@pytest.mark.parametrize("mode", ["binary", "full"])
def test_retest_failure_searches_lower(mode):
    calls = Counter()

    def run(batch):
        calls[batch] += 1
        if batch > (32 if calls[batch] == 1 else 15):
            return None
        return batch

    assert search(1, 64, mode, run) == (15, 15)
    assert calls[15] == calls[16] == calls[32] == 2
    assert calls[33] == 1
    assert max(calls.values()) == 2
    if mode == "binary":
        assert calls.total() < 32


@pytest.mark.parametrize("mode", ["binary", "full"])
@pytest.mark.parametrize("results", [(None,), (4, None)])
def test_any_missed_limit_excludes_client(mode, results):
    rounds = iter(results)
    assert search(4, 4, mode, lambda _: next(rounds)) is None
    assert list(rounds) == []


@pytest.mark.parametrize("mode", ["binary", "full"])
@pytest.mark.parametrize("repeat, expected", [(8, (8, 8)), (6, (8, 7)), (None, (15, 5))])
def test_highest_observed_peak_away_from_latency_boundary(mode, repeat, expected):
    calls = Counter()

    def run(batch):
        calls[batch] += 1
        if batch == 8:
            return 7 if calls[batch] == 1 else repeat
        if batch == 15:
            return 5
        if batch == 16:
            return None
        return min(batch, 4)

    assert search(1, 16, mode, run) == expected
    assert calls[8] == calls[15] == 2
    assert calls[16] == 1


def test_full_search_finds_non_monotone_pass_and_breaks_ties():
    values = {2: 2, 4: 4, 6: 4}
    assert search(1, 8, "full", values.get) == (4, 4)


def test_measurement_errors_are_not_latency_failures():
    def run(batch):
        if batch == 1:
            return 1
        raise RuntimeError("missing metrics")

    with pytest.raises(RuntimeError, match="missing metrics"):
        search(1, 8, "binary", run)


@pytest.mark.parametrize("low,high,mode", [(0, 5, "binary"), (2, 1, "full"), (1, 2, "invalid")])
def test_invalid_search_rejected_before_measurement(low, high, mode):
    with pytest.raises(ValueError):
        search(low, high, mode, lambda _: pytest.fail("unexpected measurement"))


@pytest.mark.parametrize("peak", [0, -1, True, 3.5])
def test_invalid_observations_raise(peak):
    with pytest.raises(ValueError, match="Invalid observed running peak"):
        search(1, 8, "binary", lambda _: peak)
