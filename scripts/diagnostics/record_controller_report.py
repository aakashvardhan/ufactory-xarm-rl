r"""Record the xArm controller's real-time state report (TCP port 30003, pushed at ~100 Hz). Read-only.

The report port is push-only: the recorder connects, never sends a byte and stores the exact bytes it receives
together with the host time of every socket read. It cannot reach a command port (502) or the other report
ports (30000-30002): the port is fixed to 30003 and the CLI has no port option. The socket is wrapped so that
send, sendall and sendto raise, and `bytes_sent` in summary.json is 0 by construction.

Every read is stamped with `xarm_twin.host_clock` (perf_counter and GetSystemTimePreciseAsFileTime on Windows,
both sub-millisecond); Python's time.monotonic_ns() is ~15.6 ms coarse on Windows and would quantise the stamps.

Output directory (must not exist; written under a temporary sibling name and renamed at the end):
  report.bin       every received byte, in order, unmodified
  report-recv.csv  one row per non-empty recv: byte_offset, nbytes, host_mono_ns, host_unix_ns
  summary.json     host, port, start/end UTC, bytes, end_reason, packets, packet_length, tail_bytes, rate and
                   interval statistics, host_clock (which clock functions stamped the reads), bytes_sent

Rate statistics in summary.json use the host monotonic stamps of the reads. Several packets delivered by one read
share that read's stamp, so `median_interval_ms`, `p99_interval_ms` and `max_gap_ms` are computed over the reads
that delivered at least one packet, and `rate_hz` = (packets - 1) / (last packet's stamp - first packet's stamp).

The controller's packets can arrive in bursts (seen at the bench: ~5 packets every ~47 ms), which makes arrival
stamps up to a burst interval late. Two measures, both receive-side only:
  - the socket asks Windows to acknowledge every segment (SIO_TCP_SET_ACK_FREQUENCY = 1; `ack_frequency` in
    summary.json says whether it applied), which stops a Nagle-style sender from holding packets back;
  - `controller_report.sample_times` reconstructs each packet's sample time from the fixed controller period.
    summary.json gives `sample_period_ms`, `arrival_latency_p99_ms` / `_max_ms` (how late arrivals were behind
    the sample times) and `max_step_ms` / `sample_times_ok` (no skipped samples, so the sample times hold).

A status line (seconds, bytes, packets) goes to stderr about every 5 s. The recording ends with end_reason
"seconds" (--seconds reached), "stop" (Ctrl+C), "stalled" (connected but no data for --stall-seconds),
"peer_closed", "reset" or "error". The exit code is 0 only for "seconds" or "stop" with a stream that parsed.
At the end the first packet's length field is printed; the documented layout is 87 bytes.

Usage: C:\IsaacLab3\.venv\Scripts\python.exe scripts\diagnostics\record_controller_report.py 192.168.1.220 logs\report_run1 --seconds 60
Ctrl+C stops cleanly and still writes summary.json.
"""
import argparse
import csv
import json
import os
import signal
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from xarm_twin import host_clock  # noqa: E402
from xarm_twin.controller_report import (  # noqa: E402
    PACKET_BYTES,
    RECV_HEADER,
    REALTIME_PORT,
    SAMPLE_DISCONTINUITY_MS,
    first_length_field,
    load_recording,
)

DEFAULT_HOST = "192.168.1.220"  # the active arm; .241 is the other one and is never reached by default
LOOPBACK = "127.0.0.1"  # allowed with any port only so tests can run a local fake controller
RECV_TIMEOUT_S = 0.25
CONNECT_TIMEOUT_S = 5.0
DEFAULT_STALL_S = 2.0
STATUS_PERIOD_S = 5.0
CLEAN_END_REASONS = ("seconds", "stop")


SIO_TCP_SET_ACK_FREQUENCY = 0x98000017  # _WSAIOW(IOC_VENDOR, 23)
ACK_FREQUENCY = 1  # acknowledge every segment instead of every second one / on the delayed-ACK timer


def set_ack_frequency(sock: socket.socket, frequency: int = ACK_FREQUENCY) -> dict:
    """Ask Windows to acknowledge every received TCP segment on `sock` (SIO_TCP_SET_ACK_FREQUENCY).

    A sender that waits for acknowledgements before sending more small segments (Nagle's algorithm) then sends each
    packet when it is ready instead of in bursts. This changes only the TCP acknowledgements the host's network stack
    sends anyway; the recorder still writes no application byte. Returns {"requested", "applied"[, "error"]};
    failure is not fatal (the sample times are reconstructed either way).
    """
    result = {"requested": int(frequency), "applied": False}
    if sys.platform != "win32":
        return {**result, "error": "SIO_TCP_SET_ACK_FREQUENCY exists only on Windows"}
    import ctypes
    from ctypes import wintypes

    ws2 = ctypes.WinDLL("ws2_32", use_last_error=True)
    ws2.WSAIoctl.argtypes = [ctypes.c_size_t, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, ctypes.c_void_p]
    ws2.WSAIoctl.restype = ctypes.c_int
    value, returned = wintypes.DWORD(frequency), wintypes.DWORD(0)
    rc = ws2.WSAIoctl(sock.fileno(), SIO_TCP_SET_ACK_FREQUENCY, ctypes.byref(value), ctypes.sizeof(value),
                      None, 0, ctypes.byref(returned), None, None)
    if rc != 0:
        return {**result, "error": f"WSAIoctl failed with WSA error {ws2.WSAGetLastError()}"}
    return {**result, "applied": True}


class ReadOnlySocket:
    """Exposes only recv, settimeout and close; every send path raises."""

    def __init__(self, sock: socket.socket):
        self._sock = sock

    def recv(self, nbytes: int) -> bytes:
        return self._sock.recv(nbytes)

    def settimeout(self, timeout: float | None) -> None:
        self._sock.settimeout(timeout)

    def close(self) -> None:
        self._sock.close()

    def send(self, *args, **kwargs):
        raise RuntimeError("read-only recorder")

    sendall = sendto = send


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rate_stats(directory: Path) -> dict:
    """Rate and intervals from the packets' read stamps (see the module docstring)."""
    stats = dict.fromkeys(("rate_hz", "median_interval_ms", "p99_interval_ms", "max_gap_ms"))
    mono = np.asarray(load_recording(directory)["t_host_mono_s"], dtype=np.float64)
    if len(mono) >= 2 and mono[-1] > mono[0]:
        stats["rate_hz"] = float((len(mono) - 1) / (mono[-1] - mono[0]))
    reads = np.unique(mono)  # one stamp per read that completed at least one packet
    if len(reads) >= 2:
        dt_ms = np.diff(reads) * 1e3
        stats.update(median_interval_ms=float(np.median(dt_ms)), p99_interval_ms=float(np.percentile(dt_ms, 99)),
                     max_gap_ms=float(dt_ms.max()))
    return stats


def _status(started: float, total: int, length: int | None) -> None:
    packets = total // length if length is not None and length >= PACKET_BYTES else "?"
    print(f"[{time.perf_counter() - started:7.1f} s] {total} bytes, {packets} packets", file=sys.stderr, flush=True)


def record(host: str, output: Path, seconds: float | None, *, port: int = REALTIME_PORT,
           stop: threading.Event | None = None, stall_seconds: float = DEFAULT_STALL_S) -> dict:
    """Record the real-time report from `host` into the new directory `output`; return the summary."""
    if port != REALTIME_PORT and host != LOOPBACK:
        raise ValueError(f"refusing port {port}: this recorder only reads the real-time report on port {REALTIME_PORT}")
    if not stall_seconds > 0:
        raise ValueError(f"stall_seconds must be positive, got {stall_seconds}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    partial = output.with_name(f".{output.name}.partial")
    if partial.exists():
        raise FileExistsError(f"{partial} exists from an earlier run; remove it first")

    raw = socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S)
    ack_frequency = set_ack_frequency(raw)
    sock = ReadOnlySocket(raw)
    started_utc = _utc_now()
    total = 0
    head = b""  # the first 4 bytes, for the status line's packet count
    partial.mkdir(parents=True)
    # Ctrl+C only sets this flag, so no exception can interrupt a write halfway and leave report.bin and
    # report-recv.csv out of step. (Handlers can be installed from the main thread only.)
    interrupted = threading.Event()
    previous_handler = None
    if threading.current_thread() is threading.main_thread():
        previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: interrupted.set())
    end_reason, error, failure = None, None, None
    try:
        sock.settimeout(RECV_TIMEOUT_S)
        started = last_data = next_status = time.perf_counter()
        next_status += STATUS_PERIOD_S
        deadline = None if seconds is None else started + seconds
        with open(partial / "report.bin", "wb") as bin_file, \
                open(partial / "report-recv.csv", "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(RECV_HEADER)
            while True:
                now = time.perf_counter()
                if now >= next_status:
                    _status(started, total, first_length_field(head))
                    next_status += STATUS_PERIOD_S
                if interrupted.is_set() or (stop is not None and stop.is_set()):
                    end_reason = "stop"
                    break
                if deadline is not None and now >= deadline:
                    end_reason = "seconds"
                    break
                if now - last_data >= stall_seconds:
                    end_reason = "stalled"
                    break
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                mono_ns, unix_ns = host_clock.mono_ns(), host_clock.unix_ns()
                if not chunk:  # the controller closed the connection
                    end_reason = "peer_closed"
                    break
                last_data = mono_ns / 1e9
                bin_file.write(chunk)
                writer.writerow([total, len(chunk), mono_ns, unix_ns])
                bin_file.flush()
                csv_file.flush()
                total += len(chunk)
                if len(head) < 4:
                    head = (head + chunk)[:4]
    except (ConnectionResetError, ConnectionAbortedError):  # the controller dropped the client
        end_reason = "reset"
    except Exception as exc:  # still write the summary and rename below, then re-raise
        end_reason, error, failure = "error", repr(exc), exc
    finally:
        sock.close()
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    ended_utc = _utc_now()

    data = (partial / "report.bin").read_bytes()
    summary = {"host": host, "port": port, "started_utc": started_utc, "ended_utc": ended_utc, "bytes": total,
               "end_reason": end_reason, "packet_length": first_length_field(data)}
    if error is not None:
        summary["error"] = error
    try:
        recording = load_recording(partial)
        summary.update(packets=len(recording["command_count"]), tail_bytes=recording["tail_bytes"],
                       **_rate_stats(partial))
        timing = recording["sample_timing"] or {}
        summary.update(
            sample_period_ms=timing["period_s"] * 1e3 if timing else None,
            arrival_latency_p99_ms=timing.get("arrival_latency_p99_ms"),
            arrival_latency_max_ms=timing.get("arrival_latency_max_ms"),
            max_step_ms=timing.get("max_step_ms"),
            sample_times_ok=bool(timing) and timing["max_step_ms"] <= SAMPLE_DISCONTINUITY_MS,
        )
    except ValueError as exc:  # corrupt length field or receive log out of step: keep the raw files, say so
        summary.update(packets=None, tail_bytes=None, rate_hz=None, median_interval_ms=None, p99_interval_ms=None,
                       max_gap_ms=None, sample_period_ms=None, arrival_latency_p99_ms=None,
                       arrival_latency_max_ms=None, max_step_ms=None, sample_times_ok=False, stream_error=str(exc))
    summary["ack_frequency"] = ack_frequency
    summary["host_clock"] = host_clock.describe()
    summary["bytes_sent"] = 0  # by construction: ReadOnlySocket has no send path
    (partial / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if output.exists():
        raise FileExistsError(f"{output} appeared during the recording; the data is in {partial}")
    os.rename(partial, output)
    if failure is not None:
        raise failure
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 1)[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", metavar="HOST", help=f"controller address; must be {DEFAULT_HOST} unless --allow-host")
    parser.add_argument("output", metavar="OUTPUT", type=Path, help="new directory to write (must not exist)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this many seconds (default: until Ctrl+C)")
    parser.add_argument("--stall-seconds", type=float, default=DEFAULT_STALL_S,
                        help=f"end as 'stalled' after this long connected with no data (default {DEFAULT_STALL_S})")
    parser.add_argument("--allow-host", action="store_true", help=f"allow a host other than {DEFAULT_HOST}")
    args = parser.parse_args(argv)
    if args.host != DEFAULT_HOST and not args.allow_host:
        parser.error(f"HOST must be {DEFAULT_HOST} (the active arm); pass --allow-host to use {args.host}")
    if not args.stall_seconds > 0:
        parser.error("--stall-seconds must be positive")
    summary = record(args.host, args.output, args.seconds, stall_seconds=args.stall_seconds)
    print(json.dumps(summary, indent=2))
    length = summary.get("packet_length")
    print(f"\n*** PACKET LENGTH FIELD: {length} (documented layout: {PACKET_BYTES} bytes) ***")
    if length is not None and length != PACKET_BYTES:
        print(f"*** The length field is not {PACKET_BYTES}: only the first {PACKET_BYTES} bytes of each packet are "
              "parsed. Check the firmware's report layout before trusting the fields. ***")
    clean = summary.get("stream_error") is None and summary.get("end_reason") in CLEAN_END_REASONS
    if not clean:
        print(f"*** RECORDING DID NOT END CLEANLY: end_reason={summary.get('end_reason')!r}, "
              f"stream_error={summary.get('stream_error')!r} ***", file=sys.stderr)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
