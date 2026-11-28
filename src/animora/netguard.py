"""Proof of offline operation: blocks and records every non-loopback socket connection while active."""
from __future__ import annotations
import os, socket, ipaddress

class NetworkAttempt(Exception): pass

class NetworkGuard:
    def __init__(self, block: bool = True):
        self.block, self.attempts, self.allowed_local = block, [], 0
    @staticmethod
    def _is_local(addr) -> bool:
        if isinstance(addr, str): return True  # AF_UNIX path
        host = addr[0]
        try: ip = ipaddress.ip_address(host)
        except ValueError: return host == "localhost"
        return ip.is_loopback
    def __enter__(self):
        self._orig = socket.socket.connect; self._orig_ex = socket.socket.connect_ex
        guard = self
        def check(addr):
            if guard._is_local(addr): guard.allowed_local += 1; return True
            guard.attempts.append(str(addr[0]) if not isinstance(addr, str) else addr)
            return not guard.block
        def connect(s, addr, *a, **k):
            if not check(addr): raise NetworkAttempt(f"blocked outbound connection to {addr}")
            return guard._orig(s, addr, *a, **k)
        def connect_ex(s, addr, *a, **k):
            if not check(addr): return 111
            return guard._orig_ex(s, addr, *a, **k)
        socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
        self._env = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "DIFFUSERS_OFFLINE")}
        for k in self._env: os.environ[k] = "1"
        return self
    def __exit__(self, *exc):
        socket.socket.connect, socket.socket.connect_ex = self._orig, self._orig_ex
        for k, v in self._env.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    def report(self) -> dict:
        return {"external_connection_attempts": len(self.attempts), "attempted_hosts": sorted(set(self.attempts)),
                "blocked": self.block, "loopback_connections": self.allowed_local,
                "note": "Python-level socket guard: covers this process (torch/diffusers/transformers). Native code that bypasses Python sockets is not covered."}
