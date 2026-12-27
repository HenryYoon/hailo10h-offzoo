"""Pi side: drop-in for the mmapped PLE table; fetches rows from ple_server.py."""
import socket, struct, numpy as np
class RemoteRows:
    def __init__(self, width, host="127.0.0.1", port=8765):
        self.w = width; self.c = socket.create_connection((host, port)); self.c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    def __getitem__(self, ids):
        ids = np.asarray(ids, "<i4").reshape(-1); self.c.sendall(struct.pack("<I", ids.size) + ids.tobytes())
        need = ids.size * self.w * 2; b = bytearray()
        while len(b) < need:
            x = self.c.recv(need - len(b))
            if not x: raise EOFError("ple server closed")
            b += x
        return np.frombuffer(bytes(b), "<u2").reshape(ids.size, self.w)
