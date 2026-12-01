import struct

PACKET_BYTES = 87  # duplicated on purpose: the helper must not import the code under test
JOINTS = (2.9395, 0.5515, -3.2463, 0.1868, 1.5289, 0.1920, -1.5167)
TCP = (354.4, -92.6, 136.6, -2.8693, -0.7278, -0.2723)


def packet(state=2, mode=2, count=7, joints=JOINTS, tcp=TCP, torques=(0.1,) * 7, length=PACKET_BYTES):
    body = bytes([state | mode << 4]) + struct.pack(">H", count)
    body += struct.pack("<7f", *joints) + struct.pack("<6f", *tcp) + struct.pack("<7f", *torques)
    return struct.pack(">I", length) + body
