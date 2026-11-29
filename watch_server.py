"""Экран обучения: открыть http://127.0.0.1:8741 пока идёт python train.py."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from config import CHECKPOINT_DIR, IMAGE_DIR

PORT = 8741
ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "watch" / "index.html"
LIVE = CHECKPOINT_DIR / "live.json"


def sample_paths():
    found = []
    for folder_root in (IMAGE_DIR / "train", IMAGE_DIR / "staff_test"):
        if not folder_root.is_dir():
            continue
        for folder in sorted(p for p in folder_root.iterdir() if p.is_dir()):
            staff = sorted(folder.glob("staff_*.png"))
            plain = [p for p in sorted(folder.glob("*.png")) if not p.name.startswith(("bad_", "garbage_", "filth_"))]
            pick = (staff or plain)[:1]
            found.extend(pick)
    return found[:12]


SAMPLES = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = PAGE.read_bytes()
            self._send(200, "text/html; charset=utf-8", body)
            return
        if path == "/live.json":
            if LIVE.is_file():
                self._send(200, "application/json; charset=utf-8", LIVE.read_bytes())
            else:
                self._send(200, "application/json; charset=utf-8", b'{"running": false, "history": []}')
            return
        if path.startswith("/sample/") and path.endswith(".png"):
            try:
                index = int(path[len("/sample/") : -4])
            except ValueError:
                self._send(404, "text/plain", b"no")
                return
            if index < 0 or index >= len(SAMPLES):
                self._send(404, "text/plain", b"no")
                return
            self._send(200, "image/png", SAMPLES[index].read_bytes())
            return
        self._send(404, "text/plain", b"no")

    def _send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    global SAMPLES
    SAMPLES = sample_paths()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Экран обучения: http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
