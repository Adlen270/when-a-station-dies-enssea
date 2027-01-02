"""When a Station Dies: local explorer of the frozen RASP-Net replay.

    python app/app.py                 # starts the explorer on this computer only and opens it in Edge

A small standard-library server on 127.0.0.1 hands the verified replay to the page; every interaction then runs in the browser.
It reads files and never writes any. The only outside requests are OpenStreetMap street tiles, and only at street zoom.
"""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import queue
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # before numpy: it would otherwise reserve about 30 MB per processor core

from app.explorer import ASSETS, Replay, ReplayError  # noqa: E402

HOST, PORTS = "127.0.0.1", range(8765, 8775)
WORKERS = 12                                             # a browser opens at most 6 connections to one address
FOLDERS = {"static": APP / "static", "geo": APP / "geo"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".geojson": "application/geo+json; charset=utf-8", ".svg": "image/svg+xml", ".txt": "text/plain; charset=utf-8"}
POLICY = ("default-src 'self'; img-src 'self' data: https://tile.openstreetmap.org; object-src 'none'; base-uri 'none'; "
          "form-action 'none'; frame-ancestors 'none'")


def identity(assets):
    """Same project folder, same server code, same data: only then may a running explorer be reused."""
    h = hashlib.sha256(f"{APP}|{Path(assets).resolve()}".encode())
    for f in (APP / "app.py", APP / "explorer.py", Path(assets) / "model_info.json"):
        h.update(f.read_bytes() if f.is_file() else b"-")
    return dict(app="when-a-station-dies-explorer", id=h.hexdigest()[:16])


class Server(HTTPServer):
    """Answers with threads that all exist, with their whole stack, before the first request.

    When Windows runs out of memory, starting a thread per request (as ThreadingHTTPServer does) can freeze the server for good,
    because Thread.start() waits for a thread that never came up, and a stack that cannot grow ends the program. Both happened on
    the project PC on 28 December 2026.
    """

    allow_reuse_address = os.name != "nt"                # on Windows, reuse would let two programs share the port
    request_queue_size = 64

    def __init__(self, port, replay, who):
        self.replay, self.who, self.meta = replay, who, json.dumps(replay.meta(), separators=(",", ":")).encode()
        self.accepted = queue.SimpleQueue()
        super().__init__((HOST, port), Handler)
        previous = threading.stack_size(512 * 1024)      # Windows sets this much aside at once
        for _ in range(WORKERS):
            threading.Thread(target=self.work, daemon=True).start()
        threading.stack_size(previous)

    def process_request(self, request, client_address):
        self.accepted.put((request, client_address))

    def work(self):
        while True:
            request, client_address = self.accepted.get()
            try:
                try:
                    self.finish_request(request, client_address)
                finally:
                    self.shutdown_request(request)
            except Exception:                            # lose this one answer, never the thread
                with contextlib.suppress(Exception):
                    self.handle_error(request, client_address)

    def serve(self):
        while True:
            try:
                return self.serve_forever()
            except MemoryError:                          # Windows ran out for a moment
                time.sleep(1)

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, MemoryError)):      # closed tabs and shortages pass
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    """One answer per connection, so that open but idle connections cannot occupy the threads."""

    server_version, sys_version = "StationExplorer", ""
    timeout = 5                                          # seconds to wait for a request; browsers also open connections they never use

    def log_message(self, *args):
        pass

    def reply(self, body, kind, status=200, name=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", POLICY)
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def fail(self, status, message):
        self.reply(message.encode(), "text/plain; charset=utf-8", status)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self.connection.settimeout(60)                   # a browser short of memory may read slowly
        port, replay = self.server.server_address[1], self.server.replay
        if self.headers.get("Host") not in (f"{HOST}:{port}", f"localhost:{port}"):
            return self.fail(403, "This explorer only answers on this computer.")
        url = urlsplit(self.path)
        parts = [p for p in unquote(url.path).split("/") if p]
        try:
            if not parts:
                return self.file(FOLDERS["static"], ["index.html"])
            if parts[0] in FOLDERS:
                return self.file(FOLDERS[parts[0]], parts[1:])
            if parts == ["api", "identity"]:
                return self.reply(json.dumps(self.server.who).encode(), "application/json")
            if parts == ["api", "meta"]:
                return self.reply(self.server.meta, "application/json")
            if parts in (["api", "expected"], ["api", "recorded"]):
                array = getattr(replay, parts[1])
                return self.reply(memoryview(array).cast("B"), "application/octet-stream")
            if len(parts) == 3 and parts[:2] == ["api", "station"]:
                s = self.integer(parts[2], replay.n)
                return self.reply(json.dumps(replay.station(s), separators=(",", ":")).encode(), "application/json")
            if len(parts) == 3 and parts[:2] == ["export", "station"]:
                s = self.integer(parts[2].removesuffix(".csv"), replay.n)
                return self.reply(replay.station_csv(s).encode(), "text/csv; charset=utf-8", name=f"station_{s}_replay_week.csv")
            if parts == ["export", "window.csv"]:
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                a, b = self.integer(q["from"], replay.bins), self.integer(q["to"], replay.bins + 1)
                i = replay.leads.index(int(q["lead"]))
                name = f"stations_{replay.new_york(replay.end(a - 1))[:16].replace(':', '')}_{b - a}bins_lead{q['lead']}.csv"
                return self.reply(replay.window_csv(a, b, i).encode(), "text/csv; charset=utf-8", name=name)
        except (ValueError, KeyError):
            return self.fail(400, "Unknown station, window or lead.")
        self.fail(404, "Not found.")

    @staticmethod
    def integer(text, limit):
        value = int(text)
        if not 0 <= value < limit:
            raise ValueError(text)
        return value

    def file(self, folder, parts):
        path = folder.joinpath(*parts).resolve()
        if not path.is_relative_to(folder) or path.suffix not in TYPES or not path.is_file():
            return self.fail(404, "Not found.")
        self.reply(path.read_bytes(), TYPES[path.suffix])


def taken(port):
    """Whether a program uses this port. Binding answers at once; connecting to a closed port costs two seconds on Windows."""
    with socket.socket() as s:
        if os.name == "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind((HOST, port))
        except OSError:
            return True
    return False


def running(ports, who):
    """Port of a running explorer with this same project, code and data, or None."""
    return next((port for port in ports if taken(port) and listening(port) == who), None)


def listening(port):
    """Identity reported by the explorer on this port, or None when some other program answers."""
    try:
        c = http.client.HTTPConnection(HOST, port, timeout=2)
        c.request("GET", "/api/identity")
        r = c.getresponse()
        return json.loads(r.read(4096)) if r.status == 200 else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def show(port, browser):
    url = f"http://{HOST}:{port}/"
    print(f"\n  When a Station Dies is ready: {url}\n", flush=True)
    if not browser:
        return
    try:
        os.startfile(f"microsoft-edge:{url}")
    except (AttributeError, OSError):                    # not Windows, or Edge is missing
        webbrowser.open(url)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, help=f"use exactly this port (default: first free one from {PORTS[0]})")
    ap.add_argument("--assets", type=Path, default=ASSETS, help="folder with replay.npz, stations.csv and model_info.json")
    ap.add_argument("--no-browser", action="store_true", help="start without opening Edge")
    args = ap.parse_args(argv)
    ports, who = [args.port] if args.port else PORTS, identity(args.assets)
    port = running(ports, who)
    if port:
        print("  The explorer is already running.")
        return show(port, not args.no_browser)
    print("  Checking and loading the historical replay...", flush=True)
    try:
        replay = Replay(args.assets)
    except ReplayError as e:
        raise SystemExit(f"\n  {e}\n") from e
    for port in ports:
        try:
            server = Server(port, replay, who)
        except OSError:                                  # taken: by this explorer (double click) or by something else
            if listening(port) == who:
                return show(port, not args.no_browser)
            continue
        show(port, not args.no_browser)
        print("  Keep this window open while you use it. Close it to stop.", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve()
        return None
    raise SystemExit(f"\n  No free port between {ports[0]} and {ports[-1]}. Close another explorer window and try again.\n")


if __name__ == "__main__":
    if "streamlit" in sys.modules:                       # started with the previous command, `streamlit run app/app.py`
        import streamlit
        streamlit.error("This app no longer uses Streamlit. Double-click “Open dashboard.cmd” or run: python app/app.py")
        streamlit.stop()
    main()
