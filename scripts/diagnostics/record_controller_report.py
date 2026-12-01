r"""Record the xArm controller's real-time state report (TCP port 30003, pushed at ~100 Hz). Read-only.

The report port is push-only: the recorder connects, never sends a byte and stores the exact bytes it receives
together with the host time of every socket read. It cannot reach a command port (502) or the other report
ports (30000-30002): the port is fixed to 30003 and the CLI has no port option. The socket is wrapped so that
send, sendall and sendto raise, and `bytes_sent` in summary.json is 0 by construction.

Output directory (must not exist; written under a temporary sibling name and renamed at the end):
  report.bin       every received byte, in order, unmodified
  report-recv.csv  one row per non-empty recv: byte_offset, nbytes, host_mono_ns, host_unix_ns
  summary.json     host, port, start/end UTC, bytes, end_reason, packets, tail_bytes, interval statistics, bytes_sent

Usage: C:\IsaacLab3\.venv\Scripts\python.exe scripts\diagnostics\record_controller_report.py 192.168.1.220 logs\report_run1 --seconds 60
ecord_controller_report.py 192.168.1.220 logs
eport_run1 --seconds 60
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
from xarm_twin.controller_report import RECV_HEADER, REALTIME_PORT, load_recording, split_stream  # noqa: E402

DEFAULT_HOST = "192.168.1.220"  # the active arm; .241 is the other one and is never reached by default
LOOPBACK = "127.0.0.1"  # allowed with any port only so tests can run a local fake controller
RECV_TIMEOUT_S = 0.25
CONNECT_TIMEOUT_S = 5.0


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


def _interval_stats(directory: Path) -> dict:
    keys = ("median_interval_ms", "p99_interval_ms", "max_interval_ms")
    mono = load_recording(directory)["t_host_mono_s"]
    if len(mono) < 2:
        return dict.fromkeys(keys)
    dt_ms = np.diff(mono) * 1e3
    return dict(zip(keys, (float(np.median(dt_ms)), float(np.percentile(dt_ms, 99)), float(dt_ms.max()))))


def record(host: str, output: Path, seconds: float | None, *, port: int = REALTIME_PORT,
           stop: threading.Event | None = None) -> dict:
    """Record the real-time report from `host` into the new directory `output`; return the summary."""
    if port != REALTIME_PORT and host != LOOPBACK:
        raise ValueError(f"refusing port {port}: this recorder only reads the real-time report on port {REALTIME_PORT}")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    partial = output.with_name(f".{output.name}.partial")
    if partial.exists():
        raise FileExistsError(f"{partial} exists from an earlier run; remove it first")

    sock = ReadOnlySocket(socket.create_connection((host, port), timeout=CONNECT_TIMEOUT_S))
    started_utc = _utc_now()
    total = 0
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
        deadline = None if seconds is None else time.monotonic() + seconds
        with open(partial / "report.bin", "wb") as bin_file,                 open(partial / "report-recv.csv", "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(RECV_HEADER)
            while True:
                if interrupted.is_set() or (stop is not None and stop.is_set()):
                    end_reason = "stop"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    end_reason = "seconds"
                    break
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                mono_ns, unix_ns = time.monotonic_ns(), time.time_ns()
                if not chunk:  # the controller closed the connection
                    end_reason = "peer_closed"
                    break
                bin_file.write(chunk)
                writer.writerow([total, len(chunk), mono_ns, unix_ns])
                bin_file.flush()
                csv_file.flush()
                total += len(chunk)
    except (ConnectionResetError, ConnectionAbortedError):  # the controller dropped the client
        end_reason = "reset"
    except Exception as exc:  # still write the summary and rename below, then re-raise
        end_reason, error, failure = "error", repr(exc), exc
    finally:
        sock.close()
        if previous_handler is not None:
            signal.signal(signal.SIGINT, previous_handler)
    ended_utc = _utc_now()

    summary = {"host": host, "port": port, "started_utc": started_utc, "ended_utc": ended_utc, "bytes": total,
               "end_reason": end_reason}
    if error is not None:
        summary["error"] = error
    try:
        packets, tail = split_stream((partial / "report.bin").read_bytes())
        summary.update(packets=len(packets), tail_bytes=len(tail), **_interval_stats(partial))
    except ValueError as exc:  # corrupt length field or receive log out of step: keep the raw files, say so
        summary.update(packets=None, tail_bytes=None, median_interval_ms=None, p99_interval_ms=None,
                       max_interval_ms=None, stream_error=str(exc))
    summary["bytes_sent"] = 0  # by construction: ReadOnlySocket has no send path
    (partial / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if output.exists():
        raise FileExistsError(f"{output} appeared during the recording; the data is in {partial}")
    os.rename(partial, output)
    if failure is not None:
        raise failure
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("host", metavar="HOST", help=f"controller address; must be {DEFAULT_HOST} unless --allow-host")
    parser.add_argument("output", metavar="OUTPUT", type=Path, help="new directory to write (must not exist)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this many seconds (default: until Ctrl+C)")
    parser.add_argument("--allow-host", action="store_true", help=f"allow a host other than {DEFAULT_HOST}")
    args = parser.parse_args(argv)
    if args.host != DEFAULT_HOST and not args.allow_host:
        parser.error(f"HOST must be {DEFAULT_HOST} (the active arm); pass --allow-host to use {args.host}")
    summary = record(args.host, args.output, args.seconds)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
