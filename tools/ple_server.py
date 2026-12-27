"""Serve rows of ple_bf16.npy over TCP (PC side). usage: ple_server.py <host_dir> [port]"""
import socket, struct, sys, numpy as np
tbl = np.load(f"{sys.argv[1]}/ple_bf16.npy", mmap_mode="r"); port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", port)); s.listen(4)
print("serving", tbl.shape, tbl.dtype, "on", port, flush=True)
def rd(c, n):
    b = b""
    while len(b) < n:
        x = c.recv(n - len(b))
        if not x: raise EOFError
        b += x
    return b
while True:
    c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            n = struct.unpack("<I", rd(c, 4))[0]; ids = np.frombuffer(rd(c, 4 * n), "<i4")
            c.sendall(np.ascontiguousarray(tbl[ids]).tobytes())
    except (EOFError, ConnectionError): c.close()
