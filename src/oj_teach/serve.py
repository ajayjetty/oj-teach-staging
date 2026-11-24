"""A local demo page and JSON endpoint. Images stay on this machine."""
from __future__ import annotations

import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

from .predictor import Predictor
from .preprocess import BadImage

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
READ_TIMEOUT_SECONDS = 10


def make_handler(predictor: Predictor) -> type[BaseHTTPRequestHandler]:
    page = resources.files("oj_teach").joinpath("demo.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "oj-teach"
        sys_version = ""
        timeout = READ_TIMEOUT_SECONDS

        def send_body(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, value: dict[str, Any]) -> None:
            self.send_body(status, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self.send_body(200, page, "text/html; charset=utf-8")
            elif self.path == "/health":
                self.send_json(200, {"status": "ok", "task": predictor.info["task"]})
            else:
                self.send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            self.close_connection = True
            if self.path != "/predict":
                self.send_json(404, {"error": "Not found."})
                return
            if self.headers.get("Content-Type") != "application/octet-stream":
                self.send_json(415, {"error": "Send the image as application/octet-stream."})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.send_json(411, {"error": "A content length is required."})
                return
            if length <= 0:
                self.send_json(400, {"error": "The upload is empty."})
                return
            if length > MAX_UPLOAD_BYTES:
                self.send_json(413, {"error": "The image is larger than 15 MB."})
                return
            try:
                data = self.rfile.read(length)
            except socket.timeout:
                self.send_json(408, {"error": "The upload did not arrive in time."})
                return
            try:
                self.send_json(200, predictor.predict_bytes(data))
            except BadImage as error:
                self.send_json(400, {"error": str(error)})

        def log_message(self, format: str, *args: Any) -> None:
            print(f"{self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

    return Handler


def make_server(predictor: Predictor, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(predictor))
