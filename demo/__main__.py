"""Local demo viewer (synthetic scans).    python -m demo [--port 8765]"""
from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .core import CONDITIONS, MAX_BLUR_MM, MAX_NOISE_HU, PX, Demo, to_uint8

PAGE = Path(__file__).with_name("index.html")


def make_server(demo: Demo, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200):
            self._send(json.dumps(obj).encode(), "application/json", status)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/info":
                self._json({"cases": len(demo.y), "conditions": CONDITIONS, "px": PX,
                            "scorer": demo.scorer.name, "max_blur_mm": MAX_BLUR_MM,
                            "max_noise_hu": MAX_NOISE_HU})
            elif url.path in ("/api/analyze", "/api/tally"):
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    quality = (q.get("condition", "clean"), float(q.get("blur_mm", 0)),
                               float(q.get("noise_hu", 0)))
                    if url.path == "/api/tally":
                        return self._json(demo.tally(*quality))
                    r = demo.analyze(int(q.get("case", 0)), *quality)
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
                r["volumes"] = [base64.b64encode(to_uint8(v)).decode() for v in r["volumes"]]
                self._json(r)
            else:
                self._json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)      # this computer only


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print("preparing synthetic cases ...", flush=True)
    server = make_server(Demo(), a.port)
    print(f"viewer ready: http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
