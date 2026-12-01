import socket
import threading

import pytest

from tests_support_report import packet
from scripts.diagnostics.record_controller_report import record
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
    assert received == [b""]  # the fake controller saw zero bytes from the recorder
    assert list(load_recording(tmp_path / "rec")["command_count"]) == [0, 1, 2, 3, 4]


def test_recorder_refuses_any_port_but_the_realtime_report(tmp_path):
    for port in (502, 30000, 30001, 30002):
        with pytest.raises(ValueError, match="30003"):
            record("192.168.1.220", tmp_path / f"p{port}", seconds=0.1, port=port)
