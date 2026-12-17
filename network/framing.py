"""A length-prefixed record stream for local telemetry experiments."""
import struct

HEADER = struct.Struct("!H")
LIMIT = 4096


def encode(payload):
    if not 0 < len(payload) <= LIMIT:
        raise ValueError("Invalid record size")
    return HEADER.pack(len(payload)) + payload


class Decoder:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, chunk):
        self.buffer.extend(chunk)
        frames = []
        pos = 0
        while len(self.buffer) - pos >= HEADER.size:
            length, = HEADER.unpack_from(self.buffer, pos)
            if not 0 < length <= LIMIT:
                self.buffer.clear()
                raise ValueError("Invalid record size")
            end = pos + HEADER.size + length
            if end > len(self.buffer):
                break
            frames.append(bytes(self.buffer[pos + HEADER.size:end]))
            pos = end
        del self.buffer[:pos]
        return frames

    def finish(self):
        if self.buffer:
            raise EOFError("Partial record at end of stream")
