"""Measure Chat Completions requests from a local JiuwenSwarm task."""

import http.client
import json
import os
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit
from uuid import uuid4


class TaskTrace:
    def __init__(self, item):
        self.calls = []
        self.tool_results = set()
        self.required_tool = item.get("required_tool")
        self.expected = item["expected"]
        self.tool_verified = False

    def observe_tools(self, messages):
        names = {}
        for message in messages:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    names[call.get("id")] = (call.get("function") or {}).get("name")
            if message.get("role") != "tool":
                continue
            call_id = message.get("tool_call_id")
            if call_id:
                self.tool_results.add(call_id)
            if self.required_tool and names.get(call_id) == self.required_tool:
                content = message.get("content") or ""
                if isinstance(content, list):
                    content = "\n".join(part.get("text", "") for part in content
                                        if isinstance(part, dict))
                if isinstance(content, str) and self.expected in content:
                    self.tool_verified = True


class Completion:
    def __init__(self):
        self.start = time.perf_counter()
        self.first = None
        self.last = None
        self.record = {"status": "pending"}

    def observe(self, document):
        if document.get("error"):
            self.record["status"] = "model_error"
        if document.get("id"):
            self.record.setdefault("request_id", document["id"])
        for field in ("prompt_tokens", "completion_tokens"):
            count = (document.get("usage") or {}).get(field)
            if isinstance(count, int) and count >= 0:
                self.record[field] = count
        for choice in document.get("choices") or []:
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                self.record["finish_reason"] = finish_reason
            delta = choice.get("delta") or {}
            if any(delta.get(field) for field in (
                "content", "reasoning", "reasoning_content", "tool_calls", "function_call", "refusal"
            )):
                self.last = time.perf_counter()
                if self.first is None:
                    self.first = self.last

    def finish(self, status):
        if self.record["status"] != "model_error":
            self.record["status"] = status

    def record_timings(self):
        self.record["seconds"] = round(time.perf_counter() - self.start, 6)
        if self.first is not None:
            self.record["ttft_seconds"] = round(self.first - self.start, 6)
            output_tokens = self.record.get("completion_tokens", 0)
            if output_tokens > 1 and self.last > self.first:
                self.record["tpot_seconds"] = round((self.last - self.first) / (output_tokens - 1), 6)


class TraceHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def route(self, suffix):
        key, separator, path = self.path.removeprefix("/").partition("/v1/")
        trace = self.server.traces.get(key)
        if not separator or path != suffix or trace is None:
            self.send_error(404)
            return None
        return trace

    def do_GET(self):
        if self.route("models") is not None:
            self.forward("GET", "/models")

    def do_POST(self):
        trace = self.route("chat/completions")
        if trace is None:
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64 * 1024 * 1024:
                raise ValueError("invalid length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("invalid body")
        except (ValueError, OSError):
            self.send_error(400)
            return

        trace.observe_tools(payload.get("messages") or [])
        payload["temperature"] = 0
        if self.server.disable_thinking:
            payload["chat_template_kwargs"] = {
                **(payload.get("chat_template_kwargs") or {}), "enable_thinking": False,
            }
        if payload.get("stream"):
            payload["stream_options"] = {
                **(payload.get("stream_options") or {}), "include_usage": True,
            }
        self.forward("POST", "/chat/completions", payload, trace)

    def forward(self, method, suffix, payload=None, trace=None):
        target = self.server.target
        connection = http.client.HTTPConnection(target.hostname, target.port,
                                                timeout=self.server.upstream_timeout)
        headers = {"Accept-Encoding": "identity"}
        if self.headers.get("Authorization"):
            headers["Authorization"] = self.headers["Authorization"]
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        completion = Completion()
        if trace is not None:
            trace.calls.append(completion.record)
        sent_headers = False
        try:
            connection.request(method, target.path + suffix, body=body, headers=headers)
            response = connection.getresponse()
            completion.record["http_status"] = response.status
            if response.getheader("X-Request-Id"):
                completion.record["request_id"] = response.getheader("X-Request-Id")
            content_type = response.getheader("Content-Type", "application/json")
            self.send_response(response.status)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            sent_headers = True

            if response.status >= 400:
                completion.finish("http_error")
                data = response.read()
                completion.record["error_detail"] = data[:2048].decode("utf-8", errors="replace")
                self.wfile.write(data)
            elif content_type.startswith("text/event-stream"):
                self.stream_response(response, completion)
            else:
                data = response.read()
                if trace is not None:
                    completion.observe(json.loads(data))
                completion.finish("completed")
                self.wfile.write(data)
        except (OSError, http.client.HTTPException, ValueError):
            completion.finish("transport_error")
            if not sent_headers:
                self.send_error(502)
        finally:
            connection.close()
            completion.record_timings()

    def stream_response(self, response, completion):
        done = False
        for line in iter(response.readline, b""):
            if line.startswith(b"data:"):
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                elif data:
                    completion.observe(json.loads(data))
            self.wfile.write(line)
            self.wfile.flush()
        completion.finish("completed" if done or completion.record.get("finish_reason") else "incomplete")


class TraceProxy:
    def __init__(self, api_base, timeout):
        target = urlsplit(api_base)
        if target.scheme != "http" or target.hostname != "127.0.0.1":
            raise ValueError("评测只代理作业内的 vLLM 回环地址")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), TraceHandler)
        self.server.target = target
        self.server.upstream_timeout = timeout
        self.server.disable_thinking = (
            os.environ.get("MIXKV_PROFILE") == "modelarts" and os.environ.get("MIXKV_DISABLE_THINKING") == "1"
        )
        self.server.traces = {}
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    @contextmanager
    def task(self, item):
        key = uuid4().hex
        trace = TaskTrace(item)
        self.server.traces[key] = trace
        try:
            yield f"http://127.0.0.1:{self.server.server_port}/{key}/v1", trace
        finally:
            del self.server.traces[key]
