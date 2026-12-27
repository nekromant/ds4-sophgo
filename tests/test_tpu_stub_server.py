#!/usr/bin/env python3
"""TPU stub server contract tests.

Two layers:

1. Startup failure tests need no model: the server validates TPU options before
   loading the GGUF.
2. HTTP contract tests need a Qwen4 config/tokenizer GGUF.  Point
   DS4_TPU_TEST_GGUF (or --model) at a local Qwen4 GGUF.  The suite covers
   /v1/models, chat, SSE, Responses, Anthropic, tool replay, image rejection,
   determinism and cancellation.  It never loads full model weights on TPU.

A sparse/tokenizer-only Qwen4 fixture for CI is a documented follow-up; until
then, a local Qwen4 GGUF is the supported test input.
"""

import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

BINARY = os.environ.get("DS4_TPU_SERVER", "./ds4-server")
LOREM = "Lorem ipsum dolor sit amet, consectetur adipiscing elit."


def run_startup_error(args, needle):
    proc = subprocess.run([BINARY] + args, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=60)
    output = proc.stdout
    assert proc.returncode != 0, f"expected failure for {args}:\n{output}"
    assert needle in output, f"expected {needle!r} in output:\n{output}"


def startup_error_tests():
    run_startup_error(
        ["--tpu", "--bmodel", "model.bmodel", "-m", "missing.gguf",
         "--tpu-stub"],
        "not implemented")
    run_startup_error(
        ["--tpu", "-m", "missing.gguf"],
        "--tpu-stub")
    run_startup_error(
        ["--tpu", "--tpu-stub", "--ssd-streaming", "-m", "missing.gguf"],
        "does not support")
    run_startup_error(
        ["--tpu", "--tpu-stub", "--gpu-vram", "1", "-m", "missing.gguf"],
        "does not support")
    run_startup_error(
        ["--tpu-stub", "-m", "missing.gguf"],
        "require --tpu")
    run_startup_error(
        ["--tpu", "--tpu-stub-delay-ms", "5", "-m", "missing.gguf"],
        "--tpu-stub")
    print("PASS: TPU startup failure modes")


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def request(base, path, body=None, timeout=120):
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as reply:
        data = reply.read().decode()
    return data if body and body.get("stream") else json.loads(data)


def wait_ready(base, proc, deadline=180):
    end = time.monotonic() + deadline
    while True:
        assert proc.poll() is None, "server exited during startup"
        try:
            return request(base, "/v1/models", timeout=10)
        except urllib.error.URLError:
            assert time.monotonic() < end, "server startup timed out"
            time.sleep(0.2)


class Server:
    def __init__(self, model, workdir, extra):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = Path(workdir) / f"server-{self.port}.log"
        self.log = self.log_path.open("w")
        self.proc = subprocess.Popen(
            [BINARY, "-m", model, "--host", "127.0.0.1", "--port", str(self.port),
             "--ctx", "1024", "--tokens", "64"] + extra,
            stdout=self.log, stderr=subprocess.STDOUT)

    def __enter__(self):
        self.models = wait_ready(self.base, self.proc)
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def http_tests(model, workdir):
    with Server(model, workdir, ["--tpu", "--tpu-stub"]) as server:
        ids = [m["id"] for m in server.models["data"]]
        assert ids, "no model aliases advertised"
        for item in server.models["data"]:
            modalities = item["architecture"]["input_modalities"]
            assert modalities == ["text"], modalities
        chat_ids = [i for i in ids if i.endswith("-chat")]
        model_id = chat_ids[0] if chat_ids else ids[0]

        body = {"model": model_id,
                "messages": [{"role": "user", "content": "Hello"}],
                "temperature": 0, "max_tokens": 32,
                "reasoning_effort": "none"}
        cold = request(server.base, "/v1/chat/completions", body)
        warm = request(server.base, "/v1/chat/completions", body)
        assert cold["choices"][0]["message"] == warm["choices"][0]["message"]
        content = cold["choices"][0]["message"].get("content") or ""
        assert content.strip(), "empty stub completion"
        assert cold["choices"][0]["finish_reason"] in ("stop", "length")

        stream_body = dict(body, stream=True)
        raw = request(server.base, "/v1/chat/completions", stream_body)
        assert "data: [DONE]" in raw
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                json.loads(line[6:])

        responses = request(server.base, "/v1/responses", {
            "model": model_id, "input": "Hi", "max_output_tokens": 16,
            "temperature": 0, "reasoning": {"effort": "none"}})
        assert responses["object"] == "response"
        anthropic = request(server.base, "/v1/messages", {
            "model": model_id, "system": "Be precise.",
            "messages": [{"role": "user", "content": "Anthropic greeting"}],
            "thinking": {"type": "disabled"}, "max_tokens": 16,
            "temperature": 0})
        assert anthropic["type"] == "message"

        image_body = {"model": model_id, "max_tokens": 8,
                      "messages": [{"role": "user", "content": [
                          {"type": "text", "text": "what is this"},
                          {"type": "image_url",
                           "image_url": {"url": "data:image/png;base64,AAAA"}}]}]}
        try:
            request(server.base, "/v1/chat/completions", image_body)
            raise AssertionError("image request unexpectedly accepted")
        except urllib.error.HTTPError as error:
            assert 400 <= error.code < 500, error.code
            assert "image" in error.read().decode().lower()
    print("PASS: TPU /v1/models, chat, determinism, SSE, Responses, Anthropic, image rejection")


def tool_tests(model, workdir):
    tool_text = ('<tool_call>\n'
                 '<function=get_weather>\n'
                 '<parameter=city>\n'
                 'Paris\n'
                 '</parameter>\n'
                 '</function>\n'
                 '</tool_call>')
    with Server(model, workdir,
                ["--tpu", "--tpu-stub", "--tpu-stub-text", tool_text]) as server:
        ids = [m["id"] for m in server.models["data"]]
        chat_ids = [i for i in ids if i.endswith("-chat")]
        model_id = chat_ids[0] if chat_ids else ids[0]
        body = {"model": model_id,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": [{"type": "function", "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object",
                                   "properties": {"city": {"type": "string"}}}}}],
                "temperature": 0, "max_tokens": 64,
                "reasoning_effort": "none"}
        reply = request(server.base, "/v1/chat/completions", body)
        message = reply["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        assert calls, f"no tool call parsed: {message}"
    print("PASS: TPU tool-call replay")


def cancellation_test(model, workdir):
    with Server(model, workdir,
                ["--tpu", "--tpu-stub", "--tpu-stub-delay-ms", "40"]) as server:
        ids = [m["id"] for m in server.models["data"]]
        chat_ids = [i for i in ids if i.endswith("-chat")]
        model_id = chat_ids[0] if chat_ids else ids[0]
        body = json.dumps({"model": model_id, "stream": True, "max_tokens": 64,
                           "reasoning_effort": "none",
                           "messages": [{"role": "user", "content": "cancel me"}]})
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json"})
        reply = conn.getresponse()
        assert reply.status == 200, reply.status
        reply.readline()  # one SSE event, then drop the connection
        conn.close()
        time.sleep(0.3)
        request(server.base, "/v1/models", timeout=10)
    print("PASS: TPU mid-stream cancellation keeps the server healthy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("DS4_TPU_TEST_GGUF"),
                        help="Qwen4 config/tokenizer GGUF (local fallback)")
    parser.add_argument("--startup-errors-only", action="store_true")
    parser.add_argument("--workdir", default=tempfile.mkdtemp(prefix="ds4-tpu-test-"))
    args = parser.parse_args()

    startup_error_tests()
    if args.startup_errors_only:
        return
    Path(args.workdir).mkdir(parents=True, exist_ok=True)
    if not args.model:
        print("SKIP: set DS4_TPU_TEST_GGUF to a Qwen4 GGUF for HTTP contract tests")
        return
    assert Path(args.model).exists(), args.model
    http_tests(args.model, args.workdir)
    tool_tests(args.model, args.workdir)
    cancellation_test(args.model, args.workdir)
    print("PASS: TPU stub server contract suite")


if __name__ == "__main__":
    main()
