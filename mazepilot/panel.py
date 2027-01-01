"""Live decision panel: a tiny HTTP server that streams flight events to a web page.

observers.PanelObserver calls `panel.publish({...})`; the page at http://127.0.0.1:<port>/ listens on
/events (Server-Sent Events). A page opened mid-flight first receives every earlier
event, so it can be reloaded at any time. Standard library only.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("panel.html")


class Panel:
    def __init__(self, port: int = 8770, host: str = "127.0.0.1"):
        self.events: list[str] = []
        self.cond = threading.Condition()
        panel = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002 - keep the flight log clean
                del format, args

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    sent = 0
                    try:
                        while True:
                            with panel.cond:
                                panel.cond.wait_for(lambda: len(panel.events) > sent, timeout=15)
                                new = panel.events[sent:]
                            if not new:
                                self.wfile.write(b": keepalive\n\n")
                            for e in new:
                                self.wfile.write(f"data: {e}\n\n".encode())
                            sent += len(new)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_error(404)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://{host}:{port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def publish(self, event: dict) -> None:
        with self.cond:
            self.events.append(json.dumps(event))
            self.cond.notify_all()
