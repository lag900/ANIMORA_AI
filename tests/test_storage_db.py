import hashlib, threading, pytest, functools
from http.server import HTTPServer, SimpleHTTPRequestHandler
from animora import storage, db

def test_migrations_idempotent():
    con = db.connect(); assert db.migrate(con) == []
    assert {r[0] for r in con.execute("select name from sqlite_master where type='table'")} >= {"facts", "tasks", "characters", "task_deps"}

def test_disk_floor_enforced(tmp_path):
    with pytest.raises(storage.DiskFloorViolation): storage.check_disk_floor(str(tmp_path), 10**15)
    storage.check_disk_floor(str(tmp_path), 1, floor_gb=0)

class RangeHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        p = self.translate_path(self.path); data = open(p, "rb").read(); rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0]); self.send_response(206); data = data[start:]
        else: self.send_response(200)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, *a): pass

def serve(d):
    srv = HTTPServer(("127.0.0.1", 0), functools.partial(RangeHandler, directory=str(d)))
    threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv

def test_download_requires_consent(tmp_path):
    with pytest.raises(storage.ConsentRequired): storage.download_resumable("http://127.0.0.1:1/x", str(tmp_path / "x"), "0")

def test_resumable_verified_download(tmp_path):
    data = bytes(range(256)) * 4096
    (tmp_path / "srv").mkdir(); (tmp_path / "srv" / "m.bin").write_bytes(data)
    srv = serve(tmp_path / "srv"); url = f"http://127.0.0.1:{srv.server_port}/m.bin"
    dest = str(tmp_path / "out" / "m.bin"); (tmp_path / "out").mkdir()
    (tmp_path / "out" / "m.bin.part").write_bytes(data[:300000])  # simulated interrupted download
    sha = hashlib.sha256(data).hexdigest()
    assert storage.download_resumable(url, dest, sha, True, floor_gb=0) == dest
    assert open(dest, "rb").read() == data
    with pytest.raises(storage.IntegrityError): storage.download_resumable(url, str(tmp_path / "out" / "b.bin"), "bad", True, floor_gb=0)
    assert not (tmp_path / "out" / "b.bin").exists()
    srv.shutdown()
