"""Sub-millisecond host clocks for stamping socket reads. Stdlib only (ctypes).

On Windows, CPython's `time.monotonic_ns()` is GetTickCount64 (~15.6 ms steps) and `time.time_ns()` may be
GetSystemTimeAsFileTime (also ~15.6 ms steps on older builds), too coarse for a 100 Hz stream. So:

- `mono_ns()` is `time.perf_counter_ns()` (QueryPerformanceCounter on Windows): monotonic, arbitrary origin.
- `unix_ns()` is GetSystemTimePreciseAsFileTime on Windows (FILETIME, 100 ns units since 1601-01-01 UTC, converted
  to ns since 1970-01-01 UTC) and `time.time_ns()` elsewhere.
- `describe()` names the function behind each and, where Python exposes one, its `time.get_clock_info`.
"""
import sys
import time

_FILETIME_TO_UNIX_100NS = 116_444_736_000_000_000  # 1601-01-01 to 1970-01-01 in 100 ns units


def mono_ns() -> int:
    return time.perf_counter_ns()


def _clock_info(name: str) -> dict:
    info = time.get_clock_info(name)
    return {"implementation": info.implementation, "resolution_s": info.resolution,
            "monotonic": info.monotonic, "adjustable": info.adjustable}


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _precise_time = ctypes.WinDLL("kernel32").GetSystemTimePreciseAsFileTime
    _precise_time.argtypes = [ctypes.POINTER(wintypes.FILETIME)]
    _precise_time.restype = None

    def unix_ns() -> int:
        filetime = wintypes.FILETIME()
        _precise_time(ctypes.byref(filetime))
        ticks = (filetime.dwHighDateTime << 32) | filetime.dwLowDateTime
        return (ticks - _FILETIME_TO_UNIX_100NS) * 100

    _UNIX = {"function": "kernel32.GetSystemTimePreciseAsFileTime (ctypes)", "resolution_s": 1e-7,
             "adjustable": True}
else:
    def unix_ns() -> int:
        return time.time_ns()

    _UNIX = {"function": "time.time_ns", **_clock_info("time")}


def describe() -> dict:
    return {"mono": {"function": "time.perf_counter_ns", **_clock_info("perf_counter")}, "unix": dict(_UNIX)}
