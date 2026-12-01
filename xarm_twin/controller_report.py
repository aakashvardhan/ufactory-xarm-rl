"""Parser for the xArm controller's real-time report (TCP port 30003, ~100 Hz). Pure Python + numpy.

Layout (UFACTORY xArm-Python-SDK `__handle_report_real`), 87 bytes per packet:
  0-3    length, u32 big-endian (87 in the SDK; a larger, constant value is accepted and only the first 87 bytes
         are parsed, since the firmware on the bench is unverified)
  4      state (low 4 bits) | mode (high 4 bits)
  5-6    command count, u16 big-endian
  7-34   7 joint angles, rad, float32 little-endian
  35-58  TCP x, y, z (mm), roll, pitch, yaw (rad), float32 little-endian
  59-86  7 joint torques, float32 little-endian
The report carries no gripper value, no timestamp and no packet counter, so timing comes from the host
receive times of the socket reads (`report-recv.csv`).
"""
import csv
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REALTIME_PORT = 30003
PACKET_BYTES = 87
NOMINAL_PERIOD_S = 0.010


@dataclass(frozen=True)
class ReportSample:
    state: int
    mode: int
    command_count: int
    joints_rad: tuple[float, ...]
    tcp: tuple[float, ...]
    torques: tuple[float, ...]


def _check_length(field: int) -> None:
    if field < PACKET_BYTES:
        raise ValueError(f"packet length field {field} is below the documented {PACKET_BYTES}")


def parse_packet(packet: bytes) -> ReportSample:
    """Parse one packet. Its length field may exceed 87 (newer firmware); only the first 87 bytes are read."""
    if len(packet) < 4:
        raise ValueError(f"packet length {len(packet)} bytes, too short for a length field")
    (field,) = struct.unpack_from(">I", packet, 0)
    _check_length(field)
    if len(packet) != field:
        raise ValueError(f"packet length {len(packet)} bytes, but its length field says {field}")
    flags = packet[4]
    (count,) = struct.unpack_from(">H", packet, 5)
    return ReportSample(
        state=flags & 0x0F,
        mode=flags >> 4,
        command_count=count,
        joints_rad=struct.unpack_from("<7f", packet, 7),
        tcp=struct.unpack_from("<6f", packet, 35),
        torques=struct.unpack_from("<7f", packet, 59),
    )


def split_stream(data: bytes) -> tuple[list[tuple[int, bytes]], bytes]:
    """Split a byte stream into (offset, packet) pairs for every complete packet, plus the unconsumed tail.

    Packets are cut on the length field L. The first header sets L, which may be PACKET_BYTES or more (firmware
    that appends fields after the documented layout); every later packet must carry the same L. A length field
    below PACKET_BYTES, or one that differs from the first, raises ValueError ("length"); there is no attempt to
    resynchronise.
    """
    packets: list[tuple[int, bytes]] = []
    offset = 0
    length = None
    while len(data) - offset >= 4:
        (field,) = struct.unpack_from(">I", data, offset)
        _check_length(field)
        if length is None:
            length = field
        elif field != length:
            raise ValueError(f"packet length field changed from {length} to {field} at byte {offset}")
        if len(data) - offset < length:
            break
        packets.append((offset, data[offset:offset + length]))
        offset += length
    return packets, data[offset:]


def first_length_field(data: bytes) -> int | None:
    """The length field of the stream's first header as received (not validated), or None before 4 bytes."""
    return struct.unpack_from(">I", data, 0)[0] if len(data) >= 4 else None


RECV_HEADER = ["byte_offset", "nbytes", "host_mono_ns", "host_unix_ns"]

ENVELOPE_WINDOW = 200  # packets (~2 s) per window when checking that the arrival envelope has no steps
SAMPLE_DISCONTINUITY_MS = 5.0  # a step in the envelope above this (half a sample) means skipped or stalled samples


def _lower_hull(x: np.ndarray, y: np.ndarray) -> list[int]:
    """Indices of the lower convex hull of points sorted by x (monotone chain)."""
    hull: list[int] = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) - (y[b] - y[a]) * (x[i] - x[a]) <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def sample_times(arrival_s) -> tuple[np.ndarray, dict]:
    """Reconstruct each packet's sample time from its arrival time.

    The controller samples at a fixed period but the network can deliver several packets in one burst (at the
    bench, ~5 packets every ~47 ms), so arrival times are late by up to a burst interval. Packet k was sampled at
    a + k * period, and it cannot arrive before it was sampled, so the line lies under every arrival. Of those
    lines, the one closest to the arrivals on average (the lower convex hull edge above the mean index) is used.
    Its offset includes the smallest network latency, which is constant and below a millisecond on a direct link.

    The fit assumes no skipped samples. `max_step_ms` checks that: the minimum of (arrival - fitted time) over
    consecutive windows of ENVELOPE_WINDOW packets should be flat; a jump between neighbouring windows larger than
    SAMPLE_DISCONTINUITY_MS means samples were skipped or the stream stalled, and the sample times are not trusted.

    Returns (sample times in the arrival clock, info: period_s, arrival_latency_{median,p99,max}_ms, max_step_ms).
    """
    t = np.asarray(arrival_s, dtype=np.float64)
    n = t.size
    if n < 3:
        raise ValueError(f"need at least 3 packets to fit sample times, got {n}")
    k = np.arange(n, dtype=np.float64)
    y = t - t[0]  # relative times keep the hull arithmetic exact enough
    hull = _lower_hull(k, y)
    mean_k = k.mean()
    edge = next(j for j in range(len(hull) - 1) if k[hull[j + 1]] >= mean_k)
    i0, i1 = hull[edge], hull[edge + 1]
    period = (y[i1] - y[i0]) / (k[i1] - k[i0])
    fitted = y[i0] + (k - k[i0]) * period
    late = y - fitted  # >= 0 up to rounding
    windows = [late[s:s + ENVELOPE_WINDOW].min() for s in range(0, n - ENVELOPE_WINDOW + 1, ENVELOPE_WINDOW)]
    max_step = float(np.abs(np.diff(windows)).max()) * 1e3 if len(windows) >= 2 else 0.0
    info = {
        "period_s": float(period),
        "arrival_latency_median_ms": float(np.median(late)) * 1e3,
        "arrival_latency_p99_ms": float(np.percentile(late, 99)) * 1e3,
        "arrival_latency_max_ms": float(late.max()) * 1e3,
        "max_step_ms": max_step,
    }
    return t[0] + fitted, info


def load_recording(directory: Path) -> dict[str, np.ndarray | int]:
    """Load `report.bin` and `report-recv.csv` written by the recorder.

    report-recv.csv has the header `byte_offset,nbytes,host_mono_ns,host_unix_ns`, one row per socket read
    (byte_offset is the offset of that read's first byte in report.bin). Each packet is stamped with the host
    times of the read that delivered its last byte.

    The receive log is validated against report.bin: the header must be exactly RECV_HEADER, the rows must
    start at offset 0, be contiguous (offset[i+1] == offset[i] + nbytes[i]) and end exactly at len(report.bin);
    otherwise ValueError ("receive log ..."). Raw bytes are split first, so a corrupt length field in a trailing
    header still raises ValueError ("length"). A short tail (fewer than 4 bytes, or a valid header without its
    full packet, as when a recorder is stopped mid-packet) is dropped from the arrays and reported as the
    integer `tail_bytes` in the result. `packet_length` is the stream's length field (None for an empty stream).

    `t_sample_mono_s` / `t_sample_unix_s` are the packets' reconstructed sample times (see `sample_times`), and
    `sample_timing` its info dict (None below 3 packets, when the sample times are the arrival times). Use the
    sample times for anything that needs when a joint value was true; the arrival times only say when it was read.
    """
    directory = Path(directory)
    data = (directory / "report.bin").read_bytes()
    with open(directory / "report-recv.csv", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != RECV_HEADER:
            raise ValueError(f"receive log header {header}, expected {RECV_HEADER}")
        rows = [r for r in reader if r]
    try:
        table = np.array([[int(v) for v in r] for r in rows], dtype=np.int64).reshape(len(rows), 4)
    except ValueError as exc:
        raise ValueError(f"receive log has a malformed row: {exc}") from exc
    offsets, nbytes, mono_ns, unix_ns = table.T
    ends = offsets + nbytes
    if len(rows) and offsets[0] != 0:
        raise ValueError(f"receive log starts at byte {offsets[0]}, expected 0")
    if len(rows) > 1 and not np.array_equal(offsets[1:], ends[:-1]):
        raise ValueError("receive log rows are not contiguous (gap or overlap in byte offsets)")
    covered = int(ends[-1]) if len(rows) else 0
    if covered != len(data):
        raise ValueError(f"receive log covers {covered} bytes but report.bin has {len(data)}")

    packets, tail = split_stream(data)
    samples = [parse_packet(p) for _, p in packets]
    last_byte = np.array([off + len(p) for off, p in packets], dtype=np.int64)
    # First read whose end offset covers the packet's last byte delivered that byte.
    read_idx = np.searchsorted(ends, last_byte, side="left")
    n = len(samples)
    t_mono = mono_ns[read_idx] / 1e9 if n else np.zeros(0)
    t_unix = unix_ns[read_idx] / 1e9 if n else np.zeros(0)
    if n >= 3:
        t_sample_mono, timing = sample_times(t_mono)
        # The unix clock is adjustable; carry the mono sample times over with the median unix-mono offset of the reads.
        unix_minus_mono = float(np.median(unix_ns - mono_ns)) / 1e9
        t_sample_unix = t_sample_mono + unix_minus_mono
    else:
        t_sample_mono, t_sample_unix, timing = t_mono, t_unix, None
    return {
        "t_host_unix_s": t_unix,
        "t_host_mono_s": t_mono,
        "t_sample_mono_s": t_sample_mono,
        "t_sample_unix_s": t_sample_unix,
        "sample_timing": timing,
        "joints_rad": np.array([s.joints_rad for s in samples], dtype=np.float64).reshape(n, 7),
        "tcp": np.array([s.tcp for s in samples], dtype=np.float64).reshape(n, 6),
        "torques": np.array([s.torques for s in samples], dtype=np.float64).reshape(n, 7),
        "state": np.array([s.state for s in samples], dtype=np.int64),
        "mode": np.array([s.mode for s in samples], dtype=np.int64),
        "command_count": np.array([s.command_count for s in samples], dtype=np.int64),
        "tail_bytes": len(tail),
        "packet_length": first_length_field(data),
    }
