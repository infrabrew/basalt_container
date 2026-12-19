"""End-to-end and unit verification suite for the Basalt middleware proxy."""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx

# Ensure proxy package root is importable
PROXY_ROOT = Path(__file__).resolve().parent.parent
if str(PROXY_ROOT) not in sys.path:
    sys.path.insert(0, str(PROXY_ROOT))

from config import CompactionMode, ProxySettings
from main import create_app
from optimizer import ContextOptimizer, DefaultDeterministicPruner, TokenCounter


class ConfigTests(unittest.TestCase):
    def test_valid_defaults(self) -> None:
        cfg = ProxySettings()
        self.assertEqual(cfg.basalt_upstream_url, "http://basalt:8080")
        self.assertEqual(cfg.soft_trigger_ratio, 0.75)
        self.assertEqual(cfg.hard_trigger_ratio, 0.90)
        self.assertEqual(cfg.target_ratio, 0.50)

    def test_invalid_watermark_ordering_raises(self) -> None:
        with self.assertRaises(ValueError):
            ProxySettings(target_ratio=0.80, soft_trigger_ratio=0.75, hard_trigger_ratio=0.90)
        with self.assertRaises(ValueError):
            ProxySettings(target_ratio=0.50, soft_trigger_ratio=0.95, hard_trigger_ratio=0.90)

    def test_invalid_upstream_url_raises(self) -> None:
        with self.assertRaises(ValueError):
            ProxySettings(basalt_upstream_url="ftp://basalt:8080")
        with self.assertRaises(ValueError):
            ProxySettings(basalt_upstream_url="not-a-url")
        with self.assertRaises(ValueError):
            ProxySettings(basalt_upstream_url="http://user:pass@basalt:8080")
        with self.assertRaises(ValueError):
            ProxySettings(basalt_upstream_url="http://basalt:8080?token=abc")


class TokenizerAndPrunerTests(unittest.TestCase):
    def test_char_heuristic_token_counter(self) -> None:
        counter = TokenCounter("")
        self.assertEqual(counter.backend_name, "char_heuristic")
        self.assertEqual(counter.count_text("a" * 40), 10)
        self.assertEqual(counter.count_text(""), 0)

    def test_hf_tokenizer_json_backend(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        vocab = {"[UNK]": 0, "hello": 1, "basalt": 2, "world": 3}
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()

        with tempfile.TemporaryDirectory() as tmpdir:
            tok_path = Path(tmpdir) / "tokenizer.json"
            tok.save(str(tok_path))

            counter = TokenCounter(str(tok_path))
            self.assertTrue(counter.backend_name.startswith("hf_tokenizer:"))
            self.assertEqual(counter.count_text("hello basalt world"), 3)

    def test_missing_tokenizer_falls_back_cleanly(self) -> None:
        counter = TokenCounter("/nonexistent/path/tokenizer.json")
        self.assertEqual(counter.backend_name, "char_heuristic")
        self.assertEqual(counter.count_text("abcd" * 5), 5)

    def test_pruner_strict_idempotency_and_code_preservation(self) -> None:
        pruner = DefaultDeterministicPruner(max_dump_chars=800)
        boilerplate = (
            "IMPORTANT NOTICE: This boilerplate disclaimer paragraph exceeds one hundred and "
            "twenty characters so that verbatim duplication within a single prompt gets removed."
        )
        sample = (
            "Header   with    extra   spaces   \r\n\r\n\r\n\r\n"
            f"{boilerplate}\n\n"
            f"{boilerplate}\n\n"
            "```python\n"
            "def keep_indent():\n"
            "    x =   1    # preserve spacing inside code fence\n"
            "    return x\n"
            "```\n\n"
            + ("ERROR: transient timeout retrying...\n" * 10)
            + ("Z" * 1200)
        )

        once = pruner.prune(sample, role="tool")
        twice = pruner.prune(once, role="tool")
        self.assertEqual(once, twice, "Pruner MUST be strictly idempotent: f(f(x)) == f(x)")
        self.assertIn("    x =   1    # preserve spacing inside code fence", once)
        self.assertIn("[... repeated 10 times ...]", once)
        self.assertIn("[... pruned oversized output ...]", once)
        self.assertEqual(once.count(boilerplate), 1)
        self.assertLessEqual(len(once), 800)


class OptimizerWatermarkTests(unittest.IsolatedAsyncioTestCase):
    def _build_conversation(self, num_turns: int, chars_per_msg: int = 400) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a precise systems assistant."}
        ]
        for idx in range(num_turns):
            messages.append({"role": "user", "content": f"Question {idx}: " + ("q" * chars_per_msg)})
            if idx % 2 == 0:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_{idx}",
                                "type": "function",
                                "function": {"name": "read_log", "arguments": "{}"},
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call_{idx}",
                        "name": "read_log",
                        "content": f"Log output {idx}: " + ("L" * (chars_per_msg * 2)),
                    }
                )
            else:
                messages.append(
                    {"role": "assistant", "content": f"Answer {idx}: " + ("a" * chars_per_msg)}
                )
        return {"model": "qwen4", "messages": messages}

    async def test_hysteresis_below_soft_trigger_leaves_payload_untouched(self) -> None:
        settings = ProxySettings(
            max_context_tokens=10000,
            soft_trigger_ratio=0.75,
            hard_trigger_ratio=0.90,
            target_ratio=0.50,
            enable_pruning=False,
        )
        opt = ContextOptimizer(settings)
        payload = self._build_conversation(num_turns=3, chars_per_msg=120)
        res = await opt.optimize(payload)

        self.assertEqual(res.metrics.compaction_tier, "none")
        self.assertFalse(res.metrics.modified)
        self.assertEqual(res.payload, payload)

    async def test_soft_trigger_trims_and_summarizes_preserving_system_and_recent(self) -> None:
        settings = ProxySettings(
            max_context_tokens=1600,
            keep_recent_turns=2,
            soft_trigger_ratio=0.75,
            hard_trigger_ratio=0.90,
            target_ratio=0.50,
            compaction_mode=CompactionMode.HYBRID,
            enable_pruning=True,
        )
        opt = ContextOptimizer(settings)
        # Craft payload around ~80-85% of 1600 tokens (~1300 tokens)
        payload = self._build_conversation(num_turns=6, chars_per_msg=300)
        raw_tokens = opt.token_counter.count_payload(payload)
        # Adjust max_context_tokens dynamically so fill_ratio lands squarely in [0.78, 0.86]
        opt.update_max_context_tokens(int(raw_tokens / 0.82))

        res = await opt.optimize(payload)
        self.assertEqual(res.metrics.compaction_tier, "soft")
        self.assertTrue(res.metrics.modified)
        self.assertLessEqual(res.metrics.fill_ratio_after, 0.55)
        self.assertGreater(res.metrics.tokens_saved, 0)

        new_msgs = res.payload["messages"]
        # System prompt preserved intact
        self.assertEqual(new_msgs[0], payload["messages"][0])
        # Most recent turn preserved intact
        self.assertEqual(new_msgs[-1], payload["messages"][-1])

    async def test_hard_trigger_drops_middle_without_orphaning_tool_messages(self) -> None:
        settings = ProxySettings(
            max_context_tokens=2000,
            keep_recent_turns=2,
            soft_trigger_ratio=0.75,
            hard_trigger_ratio=0.90,
            target_ratio=0.50,
            enable_pruning=True,
        )
        opt = ContextOptimizer(settings)
        payload = self._build_conversation(num_turns=10, chars_per_msg=400)
        raw_tokens = opt.token_counter.count_payload(payload)
        # Place fill_ratio at ~96% (hard trigger)
        opt.update_max_context_tokens(int(raw_tokens / 0.96))

        res = await opt.optimize(payload)
        self.assertEqual(res.metrics.compaction_tier, "hard")
        self.assertTrue(res.metrics.modified)
        self.assertLessEqual(res.metrics.fill_ratio_after, 0.55)

        new_msgs = res.payload["messages"]
        self.assertEqual(new_msgs[0], payload["messages"][0])
        self.assertEqual(new_msgs[-1], payload["messages"][-1])

        # Verify no orphaned role=="tool" message exists without preceding assistant(tool_calls)
        for idx, msg in enumerate(new_msgs):
            if msg.get("role") == "tool":
                self.assertGreater(idx, 0)
                prev = new_msgs[idx - 1]
                self.assertTrue(
                    prev.get("role") == "tool"
                    or (prev.get("role") == "assistant" and bool(prev.get("tool_calls"))),
                    f"Orphaned tool message at index {idx}: prev={prev}",
                )

    async def test_pluggable_async_pruner_hook(self) -> None:
        async def custom_llmlingua_stub(text: str, role: str) -> str:
            return text.replace("VERBOSE_FILLER ", "")

        settings = ProxySettings(max_context_tokens=10000, enable_pruning=True)
        opt = ContextOptimizer(settings, custom_pruner_hook=custom_llmlingua_stub)
        payload = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "VERBOSE_FILLER keep system untouched"},
                {"role": "user", "content": "VERBOSE_FILLER hello world"},
            ],
        }
        res = await opt.optimize(payload)
        self.assertEqual(res.payload["messages"][0]["content"], "VERBOSE_FILLER keep system untouched")
        self.assertEqual(res.payload["messages"][1]["content"], "hello world")

    async def test_completions_endpoint_prompt_compaction(self) -> None:
        settings = ProxySettings(
            max_context_tokens=400,
            soft_trigger_ratio=0.75,
            hard_trigger_ratio=0.90,
            target_ratio=0.50,
            enable_pruning=True,
        )
        opt = ContextOptimizer(settings)
        payload = {"model": "qwen4", "prompt": "HEAD_MARKER " + ("x" * 1600) + " TAIL_MARKER"}
        res = await opt.optimize(payload)
        self.assertEqual(res.metrics.compaction_tier, "hard")
        self.assertLessEqual(res.metrics.compacted_tokens, 210)
        self.assertIn("HEAD_MARKER", res.payload["prompt"])
        self.assertIn("TAIL_MARKER", res.payload["prompt"])

    async def test_fail_open_on_compaction_exception(self) -> None:
        settings = ProxySettings(max_context_tokens=100, enable_pruning=False)
        opt = ContextOptimizer(settings)

        async def _boom(*args: Any, **kwargs: Any) -> bool:
            raise RuntimeError("simulated compaction failure")

        opt._run_compaction = _boom  # type: ignore[method-assign]
        payload = {
            "model": "qwen4",
            "messages": [
                {"role": "user", "content": "x" * 600},
            ],
        }
        res = await opt.optimize(payload)
        self.assertTrue(res.metrics.fail_open)
        self.assertEqual(res.payload, payload)


class ProxyEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_startup_context_autodetect_and_passthrough_endpoints(self) -> None:
        seen_requests: list[httpx.Request] = []

        def mock_basalt(request: httpx.Request) -> httpx.Response:
            seen_requests.append(request)
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"object": "list", "data": [{"id": "qwen4-35b", "max_model_len": 98304}]},
                )
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "healthy"})
            return httpx.Response(404, json={"error": "not found"})

        settings = ProxySettings(
            basalt_upstream_url="http://basalt-mock:8080",
            max_context_tokens=65536,
            auto_detect_context=True,
        )
        app = create_app(settings, http_transport=httpx.MockTransport(mock_basalt))

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                # Verify minimal /proxy/health (no internal topology leaked) and startup auto-detect
                proxy_h = await client.get("/proxy/health")
                self.assertEqual(proxy_h.status_code, 200)
                self.assertEqual(proxy_h.json(), {"status": "ok"})
                self.assertEqual(app.state.optimizer.max_context_tokens, 98304)
                self.assertEqual(app.state.context_source, "auto_detected")

                # Verify OpenAPI docs are disabled by default
                self.assertEqual((await client.get("/docs")).status_code, 404)
                self.assertEqual((await client.get("/openapi.json")).status_code, 404)

                # Verify /v1/models passthrough preserves Authorization header
                models_resp = await client.get(
                    "/v1/models", headers={"Authorization": "Bearer secret-token-123"}
                )
                self.assertEqual(models_resp.status_code, 200)
                self.assertEqual(models_resp.json()["data"][0]["id"], "qwen4-35b")
                self.assertEqual(
                    seen_requests[-1].headers.get("authorization"), "Bearer secret-token-123"
                )

                # Verify /health passthrough
                health_resp = await client.get("/health")
                self.assertEqual(health_resp.status_code, 200)
                self.assertEqual(health_resp.json(), {"status": "healthy"})

                # Verify path traversal protection on /v1/models/{id}
                bad_model = await client.get("/v1/models/..%2Fsecret")
                self.assertEqual(bad_model.status_code, 400)

    async def test_chat_completions_compaction_headers_and_content_length(self) -> None:
        captured: dict[str, Any] = {}

        def mock_basalt(request: httpx.Request) -> httpx.Response:
            captured["headers"] = dict(request.headers)
            captured["raw_body"] = request.content
            captured["json"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                },
            )

        settings = ProxySettings(
            basalt_upstream_url="http://basalt-mock:8080",
            max_context_tokens=500,
            keep_recent_turns=1,
            soft_trigger_ratio=0.75,
            hard_trigger_ratio=0.90,
            target_ratio=0.50,
            auto_detect_context=False,
        )
        app = create_app(settings, http_transport=httpx.MockTransport(mock_basalt))

        payload = {
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "Old 1 " + ("a" * 600)},
                {"role": "assistant", "content": "Old reply 1 " + ("b" * 600)},
                {"role": "user", "content": "Old 2 " + ("c" * 600)},
                {"role": "assistant", "content": "Old reply 2 " + ("d" * 600)},
                {"role": "user", "content": "Latest question"},
            ],
        }

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                with self.assertLogs("basalt_proxy", level="INFO") as logs:
                    resp = await client.post(
                        "/v1/chat/completions",
                        json=payload,
                        headers={
                            "Authorization": "Bearer test-key",
                            "X-Custom-Trace": "trace-42",
                        },
                    )

                self.assertEqual(resp.status_code, 200)
                self.assertEqual(captured["headers"].get("authorization"), "Bearer test-key")
                self.assertEqual(captured["headers"].get("x-custom-trace"), "trace-42")
                self.assertEqual(
                    int(captured["headers"]["content-length"]),
                    len(captured["raw_body"]),
                    "Content-Length MUST match exact compacted payload byte length",
                )
                self.assertLess(len(captured["raw_body"]), len(json.dumps(payload).encode()))
                self.assertEqual(captured["json"]["messages"][-1]["content"], "Latest question")

                # Verify structured metrics were logged and Authorization was NOT logged
                joined_logs = "\n".join(logs.output)
                self.assertIn('"compaction_tier":"hard"', joined_logs)
                self.assertIn('"proxy_overhead_ms":', joined_logs)
                self.assertNotIn("test-key", joined_logs)

    async def test_sse_streaming_unbuffered_with_x_accel_buffering_no(self) -> None:
        sse_chunks = [
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":" Basalt"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        class StreamingBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                for c in sse_chunks:
                    yield c

            async def aclose(self) -> None:
                return None

        def mock_basalt(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                stream=StreamingBody(),
            )

        settings = ProxySettings(
            basalt_upstream_url="http://basalt-mock:8080",
            auto_detect_context=False,
        )
        app = create_app(settings, http_transport=httpx.MockTransport(mock_basalt))

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                async with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Say hi"}],
                    },
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
                    self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
                    received = [chunk async for chunk in resp.aiter_bytes()]
                    self.assertEqual(b"".join(received), b"".join(sse_chunks))

    async def test_upstream_timeout_and_connect_error_return_structured_json(self) -> None:
        def timeout_transport(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated upstream read timeout", request=request)

        def connect_err_transport(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("simulated connection refused", request=request)

        settings = ProxySettings(
            basalt_upstream_url="http://basalt-mock:8080",
            auto_detect_context=False,
        )

        # 504 on timeout
        app_timeout = create_app(settings, http_transport=httpx.MockTransport(timeout_transport))
        async with app_timeout.router.lifespan_context(app_timeout):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_timeout), base_url="http://proxy"
            ) as client:
                resp = await client.post(
                    "/v1/completions", json={"model": "qwen4", "prompt": "hi"}
                )
                self.assertEqual(resp.status_code, 504)
                body = resp.json()
                self.assertEqual(body["error"]["code"], "upstream_timeout")
                self.assertNotIn("simulated upstream read timeout", body["error"]["message"])

        # 502 on connect error
        app_conn = create_app(settings, http_transport=httpx.MockTransport(connect_err_transport))
        async with app_conn.router.lifespan_context(app_conn):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_conn), base_url="http://proxy"
            ) as client:
                resp = await client.post(
                    "/v1/completions", json={"model": "qwen4", "prompt": "hi"}
                )
                self.assertEqual(resp.status_code, 502)
                body = resp.json()
                self.assertEqual(body["error"]["code"], "upstream_unreachable")
                self.assertNotIn("simulated connection refused", body["error"]["message"])

    async def test_security_hardening_regression_guards(self) -> None:
        def mock_basalt(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/completions":
                return httpx.Response(200, content=b"x" * 2048)
            return httpx.Response(204, headers=[("Vary", "Accept"), ("Vary", "Origin")])

        settings = ProxySettings(
            basalt_upstream_url="http://basalt-mock:8080",
            auto_detect_context=False,
            max_json_depth=16,
            max_response_body_bytes=1024,
        )
        app = create_app(settings, http_transport=httpx.MockTransport(mock_basalt))

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy"
            ) as client:
                # 1. Deeply nested JSON rejected with 400 (no RecursionError)
                deep: Any = "leaf"
                for _ in range(30):
                    deep = {"nested": deep}
                deep_resp = await client.post("/v1/chat/completions", json={"messages": [deep]})
                self.assertEqual(deep_resp.status_code, 400)
                self.assertEqual(deep_resp.json()["error"]["code"], "json_too_deep")

                # 2. Compressed request body rejected with 415
                gzip_resp = await client.post(
                    "/v1/chat/completions",
                    content=b'{"messages":[]}',
                    headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                )
                self.assertEqual(gzip_resp.status_code, 415)

                # 3. Oversized upstream response bounded and rejected with 502
                big_resp = await client.post("/v1/completions", json={"prompt": "hi"})
                self.assertEqual(big_resp.status_code, 502)
                self.assertEqual(big_resp.json()["error"]["code"], "upstream_response_too_large")

                # 4. Strict model_id allowlist blocks encoded/double-slash traversal
                self.assertEqual((await client.get("/v1/models/a//b")).status_code, 400)
                self.assertEqual((await client.get("/v1/models/%252e%252e")).status_code, 400)

                # 5. Multi-valued headers preserved and 204 omits Content-Length
                health_resp = await client.get("/health")
                self.assertEqual(health_resp.status_code, 204)
                self.assertNotIn("content-length", health_resp.headers)
                self.assertEqual(health_resp.headers.get_list("vary"), ["Accept", "Origin"])

    async def test_malformed_message_types_do_not_crash_optimizer(self) -> None:
        settings = ProxySettings(max_context_tokens=100, keep_recent_turns=1, enable_pruning=True)
        opt = ContextOptimizer(settings)
        payload = {
            "model": "qwen4",
            "messages": [
                "not-a-dict",
                {"role": "assistant", "content": None, "tool_calls": [{"function": None}]},
                {"role": "user", "content": "x" * 600},
                {"role": "user", "content": "recent"},
            ],
        }
        res = await opt.optimize(payload)
        self.assertFalse(res.metrics.fail_open)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    unittest.main(verbosity=2)
