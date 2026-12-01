import time

from xarm_twin import host_clock


def smallest_positive_step_ns(clock, calls=200_000):
    previous, smallest = clock(), None
    for _ in range(calls):
        now = clock()
        step = now - previous
        if step > 0 and (smallest is None or step < smallest):
            smallest = step
        previous = now
    return smallest


def test_both_clocks_resolve_well_below_a_millisecond():
    for clock in (host_clock.mono_ns, host_clock.unix_ns):
        step = smallest_positive_step_ns(clock)
        assert step is not None and step < 1_000_000, (clock.__name__, step)


def test_unix_clock_agrees_with_the_system_time():
    assert abs(host_clock.unix_ns() - time.time_ns()) < 50_000_000


def test_describe_names_each_clock():
    description = host_clock.describe()
    assert set(description) == {"mono", "unix"}
    assert description["mono"]["function"] == "time.perf_counter_ns"
    assert description["unix"]["function"]
