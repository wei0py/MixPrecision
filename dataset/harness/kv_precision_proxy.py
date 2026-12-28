#!/usr/bin/env python3
"""Inject per-request MixKV precision into OpenAI Chat Completions bodies.

Pi model aliases point at `/<precision>/v1`. The proxy forwards to the MixKV
server and sets `vllm_xargs.kv_cache_precision` from the path prefix.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PRECISIONS = ("bf16", "int8", "int4", "auto")
SERVED_MODEL = ""


def split_precision(path: str) -> tuple[str | None, str]:
    trimmed = path.split("?", 1)[0]
    parts = [part for part in trimmed.split("/") if part]
    if parts and parts[0] in PRECISIONS:
        rest = "/" + "/".join(parts[1:]) if len(parts) > 1 else "/"
        return parts[0], rest
    return None, trimmed or "/"


def inject_precision(body: bytes, precision: str | None) -> bytes:
    if not precision or not body:
        return body
    try:
        payload: dict[str, Any] = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    extra = dict(payload.get("vllm_xargs") or {})
    extra["kv_cache_precision"] = precision
    payload["vllm_xargs"] = extra
    payload.setdefault("chat_template_kwargs", {"enable_thinking": False})
    if SERVED_MODEL:
        payload["model"] = SERVED_MODEL
    return json.dumps(payload).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8000"
    timeout = 300
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _copy_headers(self, headers: Any) -> None:
        for key, value in headers.items():
            if key.lower() not in {"transfer-encoding", "connection", "content-length"}:
                self.send_header(key, value)

    def _forward(self) -> None:
        precision, upstream_path = split_precision(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.command == "POST":
            body = inject_precision(body, precision)
        url = self.upstream.rstrip("/") + upstream_path
        if "?" in self.path:
            url += "?" + self.path.split("?", 1)[1]
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length"}
        }
        request = Request(url, data=body if self.command != "GET" else None, headers=headers, method=self.command)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                self.send_response(response.status)
                self._copy_headers(response.headers)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except HTTPError as error:
            payload = error.read()
            self.send_response(error.code)
            self.send_header("Content-Type", error.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except URLError as error:
            payload = json.dumps({"error": str(error.reason)}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        self._forward()

    def do_POST(self) -> None:  # noqa: N802
        self._forward()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--served-model", default="")
    args = parser.parse_args()
    global SERVED_MODEL
    SERVED_MODEL = args.served_model
    Handler.upstream = args.upstream
    Handler.timeout = args.timeout
    server = ThreadingHTTPServer((args.listen, args.port), Handler)
    host, port = server.server_address[:2]
    print(json.dumps({"listen": f"http://{host}:{port}", "upstream": args.upstream}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
