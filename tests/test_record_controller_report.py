import socket
import threading
import time

import pytest

import sys

from tests_support_report import packet
from scripts.diagnostics.record_controller_report import ReadOnlySocket, main, record, set_ack_frequency
from xarm_twin.controller_report import load_recording


def fake_controller(payload, chunks):
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    received = []

    def serve():
        connection, _ = server.accept()
        connection.settimeout(0.5)
        for start in range(0, len(payload), chunks):
            connection.sendall(payload[start:start + chunks])
        try:
            received.append(connection.recv(1024))
        except socket.timeout:
            received.append(b"")
        connection.close()
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1], received


def test_recorder_sends_nothing_and_keeps_the_exact_bytes(tmp_path):
    payload = b"".join(packet(count=i) for i in range(5))
    port, received = fake_controller(payload, chunks=50)  # deliberately splits packets across reads
    summary = record("127.0.0.1", tmp_path / "rec", seconds=1.0, port=port)
    assert (tmp_path / "rec" / "report.bin").read_bytes() == payload
    assert summary["packets"] == 5 and summary["bytes_sent"] == 0
    assert summary["ack_frequency"]["requested"] == 1
    assert {"sample_period_ms", "arrival_latency_p99_ms", "max_step_ms", "sample_times_ok"} <= set(summary)
    assert received == [b""]  # the fake controller saw zero bytes from the recorder
    assert list(load_recording(tmp_path / "rec")["command_count"]) == [0, 1, 2, 3, 4]


def forbid_network(monkeypatch):
    def touched(*args, **kwargs):
        raise AssertionError("network touched")

    monkeypatch.setattr(socket, "create_connection", touched)


def test_recorder_refuses_any_port_but_the_realtime_report(tmp_path, monkeypatch):
    forbid_network(monkeypatch)  # a regressed guard must never be able to reach the real arm
    for port in (502, 30000, 30001, 30002):
        with pytest.raises(ValueError, match="30003"):
            record("192.168.1.220", tmp_path / f"p{port}", seconds=0.1, port=port)


def test_cli_refuses_the_second_arm_without_allow_host(tmp_path, monkeypatch):
    forbid_network(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        main(["192.168.1.241", str(tmp_path / "rec")])
    assert exc.value.code != 0
    assert not (tmp_path / "rec").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="SIO_TCP_SET_ACK_FREQUENCY is a Windows socket option")
def test_ack_frequency_is_set_on_a_windows_tcp_socket():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(server.getsockname())
    try:
        assert set_ack_frequency(client) == {"requested": 1, "applied": True}
    finally:
        client.close()
        server.close()


def test_read_only_socket_cannot_send():
    sock = socket.socket()
    try:
        wrapped = ReadOnlySocket(sock)
        for send in (wrapped.send, wrapped.sendall, wrapped.sendto):
            with pytest.raises(RuntimeError, match="read-only recorder"):
                send(b"x")
    finally:
        sock.close()


def test_recorder_refuses_an_existing_output(tmp_path, monkeypatch):
    forbid_network(monkeypatch)
    (tmp_path / "rec").mkdir()
    with pytest.raises(FileExistsError):
        record("127.0.0.1", tmp_path / "rec", seconds=0.1)


def test_a_controller_that_stops_sending_without_closing_ends_as_stalled(tmp_path):
    payload = b"".join(packet(count=i) for i in range(6))
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    release = threading.Event()

    def serve():  # sends six packets 10 ms apart, then goes silent with the connection held open
        connection, _ = server.accept()
        for i in range(6):
            connection.sendall(payload[87 * i:87 * (i + 1)])
            time.sleep(0.010)
        release.wait(10.0)
        connection.close()
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    started = time.monotonic()
    try:
        summary = record("127.0.0.1", tmp_path / "rec", seconds=8.0, port=server.getsockname()[1], stall_seconds=0.6)
    finally:
        release.set()
    assert summary["end_reason"] == "stalled"
    assert time.monotonic() - started < 4.0
    assert summary["packets"] == 6 and summary["packet_length"] == 87 and summary["bytes_sent"] == 0
    assert summary["rate_hz"] is not None and summary["rate_hz"] > 0 and summary["max_gap_ms"] is not None
    assert summary["host_clock"]["mono"]["function"] == "time.perf_counter_ns"
    assert (tmp_path / "rec" / "report.bin").read_bytes() == payload


@pytest.mark.parametrize("summary, code", [
    ({"end_reason": "seconds", "packet_length": 87}, 0),
    ({"end_reason": "stop", "packet_length": 87}, 0),
    ({"end_reason": "stalled", "packet_length": 87}, 1),
    ({"end_reason": "peer_closed", "packet_length": 87}, 1),
    ({"end_reason": "reset", "packet_length": 87}, 1),
    ({"end_reason": "seconds", "packet_length": 86, "stream_error": "packet length field 86"}, 1),
])
def test_main_exits_non_zero_unless_the_recording_ended_as_asked(tmp_path, monkeypatch, capsys, summary, code):
    import scripts.diagnostics.record_controller_report as recorder

    monkeypatch.setattr(recorder, "record", lambda *args, **kwargs: summary)
    assert recorder.main(["127.0.0.1", str(tmp_path / "rec"), "--allow-host"]) == code
    assert f"PACKET LENGTH FIELD: {summary['packet_length']}" in capsys.readouterr().out


def test_stop_event_ends_a_recording_that_loads(tmp_path):
    payload = b"".join(packet(count=i) for i in range(4))
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    release = threading.Event()

    def serve():  # sends everything, then holds the connection open until the test is done
        connection, _ = server.accept()
        connection.sendall(payload)
        release.wait(5.0)
        connection.close()
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    stop = threading.Event()
    timer = threading.Timer(0.3, stop.set)
    timer.start()
    try:
        summary = record("127.0.0.1", tmp_path / "rec", seconds=None, port=server.getsockname()[1], stop=stop)
    finally:
        release.set()
        timer.cancel()
    assert summary["end_reason"] == "stop"
    assert summary["bytes"] == len(payload) == (tmp_path / "rec" / "report.bin").stat().st_size
    assert summary["packets"] == 4 and summary["tail_bytes"] == 0
    assert list(load_recording(tmp_path / "rec")["command_count"]) == [0, 1, 2, 3]
    assert not (tmp_path / ".rec.partial").exists()
