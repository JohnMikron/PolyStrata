"""Unit tests for proactive end-of-turn KV warm-up (terminal/serve/turn_warm.py)."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import contextlib
import threading
import time
from typing import Any
import unittest

try:
    from serve.turn_warm import (
        DEFAULT_CTX_SLACK,
        ServiceTurnWarmBackend,
        TurnWarmConfig,
        TurnWarmScheduler,
        add_proactive_turn_warm_arg,
        build_warm_token_ids,
        parse_proactive_turn_warm,
    )
    from serve import server as serve_mod
except ImportError:
    try:
        from terminal.serve.turn_warm import (
            DEFAULT_CTX_SLACK,
            ServiceTurnWarmBackend,
            TurnWarmConfig,
            TurnWarmScheduler,
            add_proactive_turn_warm_arg,
            build_warm_token_ids,
            parse_proactive_turn_warm,
        )
        from terminal.serve import server as serve_mod
    except ImportError:  # pragma: no cover - direct execution from terminal/serve
        from turn_warm import (
            DEFAULT_CTX_SLACK,
            ServiceTurnWarmBackend,
            TurnWarmConfig,
            TurnWarmScheduler,
            add_proactive_turn_warm_arg,
            build_warm_token_ids,
            parse_proactive_turn_warm,
        )
        import server as serve_mod


def _wait_until(predicate, timeout: float = 2.0, poll_s: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return predicate()


def _warm_threads() -> list[threading.Thread]:
    return [
        t
        for t in threading.enumerate()
        if t.name == "polystrata-turn-warm" and t.is_alive()
    ]


class FakeTokenizer:
    """Deterministic word/marker tokenizer supporting special tokens."""

    eos_token = "<|im_end|>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|im_start|>": 1001,
            "<|im_end|>": 1002,
            "<think>": 1003,
            "</think>": 1004,
            "\n": 1005,
            "<|vision_start|>": 1099,
        }
        self._next_id = 2000

    def _intern(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._vocab[piece] = tid
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        tokens: list[int] = []
        i = 0
        specials = (
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<think>",
            "</think>",
            "\n",
        )
        buf: list[str] = []
        while i < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                if buf:
                    for word in "".join(buf).split(" "):
                        if word:
                            tokens.append(self._intern(word))
                    buf.clear()
                tokens.append(self._vocab[matched])
                i += len(matched)
            else:
                buf.append(text[i])
                i += 1
        if buf:
            for word in "".join(buf).split(" "):
                if word:
                    tokens.append(self._intern(word))
        return tokens


class FakeEngine:
    """Controllable engine stub recording prefill_only calls & concurrency."""

    def __init__(
        self,
        *,
        max_context: int = 4096,
        prefill_only_cap: Any = 1,
        on_generate=None,
    ) -> None:
        self.max_context = max_context
        self.info: dict[str, Any] = {}
        if prefill_only_cap is not None:
            self.info["prefill_only"] = prefill_only_cap
        self.on_generate = on_generate

        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.active_calls: int = 0
        self.max_concurrent_calls: int = 0
        self.closed_count: int = 0

    def generate(
        self,
        ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        stop: threading.Event,
        *,
        prefill_only: bool = False,
    ) -> Iterator[int]:
        with self._lock:
            self.calls.append(
                {
                    "ids": list(ids),
                    "max_new": max_new,
                    "sampling": dict(sampling),
                    "prefill_only": prefill_only,
                    "stop": stop,
                }
            )
            self.active_calls += 1
            if self.active_calls > self.max_concurrent_calls:
                self.max_concurrent_calls = self.active_calls

        def _gen() -> Iterator[int]:
            try:
                if self.on_generate is not None:
                    yield from self.on_generate(ids, stop, prefill_only)
                else:
                    yield 0
            finally:
                with self._lock:
                    self.active_calls -= 1
                    self.closed_count += 1

        return _gen()


class FakeService:
    """Minimal Service-shaped harness exercising real ServiceTurnWarmBackend & hooks."""

    def __init__(
        self,
        engine: FakeEngine | None = None,
        tokenizer: FakeTokenizer | None = None,
        *,
        debounce_ms: float = 20.0,
        ctx_slack: int = DEFAULT_CTX_SLACK,
        enabled: bool = False,
        batch_pin: bool = False,
        batch_ctl_available: bool = True,
        batch_slots_busy: bool = False,
        vision: Any = None,
    ) -> None:
        self.engine = engine if engine is not None else FakeEngine()
        self.tok = tokenizer if tokenizer is not None else FakeTokenizer()
        self.template = None
        self.model = "qwen3.8-flash-next"
        self.vision = vision

        self.preserve_thinking = False
        self.restore_reasoning_enabled = False
        self.warm_start = False
        self.warm_stop = threading.Event()
        self.fifo = threading.Lock()
        self.status_lock = threading.Lock()
        self.status: dict[str, Any] = {"busy": False, "queued": 0}
        self.live_reqs: dict[int, tuple[dict[str, Any], Any]] = {}

        self._loaded = True
        self._batch_pin = batch_pin
        self._batch_ctl_available = batch_ctl_available
        self._batch_busy = batch_slots_busy
        self.batch_ctl_entered = 0

        self._turn_warm = TurnWarmScheduler(
            ServiceTurnWarmBackend(self),
            TurnWarmConfig(
                enabled=enabled,
                debounce_ms=debounce_ms,
                ctx_slack=ctx_slack,
            ),
        )

    @property
    def proactive_turn_warm(self) -> bool:
        return self._turn_warm.enabled

    @proactive_turn_warm.setter
    def proactive_turn_warm(self, value: bool) -> None:
        self._turn_warm.set_enabled(value)

    def loaded(self) -> bool:
        return self._loaded and self.engine is not None

    def _can_batch_pin_start(self) -> bool:
        return self._batch_pin

    @contextlib.contextmanager
    def _hold_batch_ctl(self) -> Iterator[bool]:
        self.batch_ctl_entered += 1
        yield self._batch_ctl_available

    def _batch_slots_busy(self) -> bool:
        return self._batch_busy

    def _run_entry(self) -> None:
        """Simulates top of Service._run() on real request entry."""
        self.warm_stop.set()
        self._turn_warm.cancel_active()

    def simulate_run(
        self,
        ids: list[int],
        *,
        joined_text: str = "Final answer",
        joined_reasoning: str = "step by step",
        calls: list[Any] | None = None,
        finish: str = "stop",
        raise_error: bool = False,
        cancel: threading.Event | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Mirrors Service.run() lifecycle and finally-block warm-up hook."""
        cancel_ev = cancel if cancel is not None else threading.Event()
        finished_ok = False
        had_error = False
        tool_calls = calls or []

        self._run_entry()
        with self.status_lock:
            self.status["busy"] = True
            self.status["queued"] += 1
        try:
            if raise_error:
                raise RuntimeError("simulated stream failure")
            payload = {"finish": finish}
            finished_ok = (
                payload.get("finish") not in ("cancel", "error")
                and not payload.get("error")
            )
            yield ("done", payload)
        except GeneratorExit:
            raise
        except Exception:
            had_error = True
            raise
        finally:
            with self.status_lock:
                self.status["queued"] = max(0, self.status["queued"] - 1)
                self.status["busy"] = self.status["queued"] > 0
            if (
                finished_ok
                and not had_error
                and not cancel_ev.is_set()
                and self._turn_warm.enabled
            ):
                self._turn_warm.schedule(
                    prompt_ids=ids,
                    assistant_text=joined_text,
                    assistant_reasoning=joined_reasoning,
                    include_reasoning=bool(
                        self.preserve_thinking or self.restore_reasoning_enabled
                    ),
                    has_tool_calls=bool(tool_calls),
                )

    def unload(self) -> bool:
        ok = self._turn_warm.cancel_and_wait()
        self._loaded = False
        return ok

    def close(self) -> bool:
        return self._turn_warm.shutdown()


class TestProactiveTurnWarmConfig(unittest.TestCase):
    """Config JSON + CLI flag precedence and strict type validation."""

    def test_default_off(self) -> None:
        self.assertFalse(parse_proactive_turn_warm({}))
        self.assertFalse(parse_proactive_turn_warm(None))
        self.assertFalse(parse_proactive_turn_warm({}, {"proactive_turn_warm": None}))

    def test_config_and_cli_override_precedence(self) -> None:
        self.assertTrue(parse_proactive_turn_warm({"proactive_turn_warm": True}))
        self.assertFalse(parse_proactive_turn_warm({"proactive_turn_warm": False}))
        self.assertTrue(
            parse_proactive_turn_warm(
                {"proactive_turn_warm": True}, {"proactive_turn_warm": None}
            )
        )
        self.assertFalse(
            parse_proactive_turn_warm(
                {"proactive_turn_warm": True}, {"proactive_turn_warm": False}
            )
        )
        self.assertTrue(
            parse_proactive_turn_warm(
                {"proactive_turn_warm": False}, {"proactive_turn_warm": True}
            )
        )

    def test_invalid_types_raise_value_error(self) -> None:
        for bad in ("true", "false", 1, 0, None, [], {}):
            with self.subTest(config_val=bad):
                with self.assertRaises(ValueError):
                    parse_proactive_turn_warm({"proactive_turn_warm": bad})

        for bad_over in ("yes", 1, 0, []):
            with self.subTest(override_val=bad_over):
                with self.assertRaises(ValueError):
                    parse_proactive_turn_warm({}, {"proactive_turn_warm": bad_over})

    def test_cli_flags_boolean_optional_action(self) -> None:
        parser = argparse.ArgumentParser()
        add_proactive_turn_warm_arg(parser)

        self.assertIsNone(parser.parse_args([]).proactive_turn_warm)
        self.assertIs(parser.parse_args(["--proactive-turn-warm"]).proactive_turn_warm, True)
        self.assertIs(
            parser.parse_args(["--no-proactive-turn-warm"]).proactive_turn_warm, False
        )

    def test_server_model_settings_wiring(self) -> None:
        self.assertFalse(serve_mod.model_settings({})["proactive_turn_warm"])
        self.assertTrue(
            serve_mod.model_settings({"proactive_turn_warm": True})["proactive_turn_warm"]
        )
        self.assertFalse(
            serve_mod.model_settings(
                {"proactive_turn_warm": True}, {"proactive_turn_warm": False}
            )["proactive_turn_warm"]
        )
        with self.assertRaises(ValueError):
            serve_mod.model_settings({"proactive_turn_warm": "yes"})

    def test_turn_warm_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            TurnWarmConfig(enabled=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TurnWarmConfig(debounce_ms=-1.0)
        with self.assertRaises(ValueError):
            TurnWarmConfig(debounce_ms=float("nan"))
        with self.assertRaises(ValueError):
            TurnWarmConfig(ctx_slack=-5)
        with self.assertRaises(ValueError):
            TurnWarmConfig(ctx_slack=True)  # type: ignore[arg-type]


class TestCanonicalTokenBuilder(unittest.TestCase):
    """Canonical post-turn token sequence construction and guards."""

    def setUp(self) -> None:
        self.tok = FakeTokenizer()

    def test_stripped_reasoning_and_trailing_think_open_removal(self) -> None:
        base_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        prompt_with_think = base_prompt + "<think>\n"
        prompt_ids = self.tok.encode(prompt_with_think)

        res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="hello world",
            assistant_reasoning="secret scratchpad",
            include_reasoning=False,
            tokenizer=self.tok,
            max_context=4096,
        )
        self.assertIsNone(res.skip_reason)
        expected = self.tok.encode(base_prompt + "hello world<|im_end|>\n")
        self.assertEqual(res.token_ids, expected)

    def test_preserved_reasoning_no_duplicate_think_open(self) -> None:
        base_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        prompt_with_think = base_prompt + "<think>\n"
        prompt_ids = self.tok.encode(prompt_with_think)

        res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="hello world",
            assistant_reasoning="my thoughts",
            include_reasoning=True,
            tokenizer=self.tok,
            max_context=4096,
        )
        self.assertIsNone(res.skip_reason)
        expected = self.tok.encode(
            base_prompt + "<think>\nmy thoughts\n</think>\n\nhello world<|im_end|>\n"
        )
        self.assertEqual(res.token_ids, expected)

    def test_preserved_reasoning_adds_think_open_when_absent(self) -> None:
        base_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = self.tok.encode(base_prompt)

        res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="answer",
            assistant_reasoning="thought",
            include_reasoning=True,
            tokenizer=self.tok,
            max_context=4096,
        )
        self.assertIsNone(res.skip_reason)
        expected = self.tok.encode(
            base_prompt + "<think>\nthought\n</think>\n\nanswer<|im_end|>\n"
        )
        self.assertEqual(res.token_ids, expected)

    def test_context_limit_boundary(self) -> None:
        prompt_ids = self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
        suffix_ids = self.tok.encode("hello world<|im_end|>\n")
        total_len = len(prompt_ids) + len(suffix_ids)

        skip_res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="hello world",
            assistant_reasoning="",
            include_reasoning=False,
            tokenizer=self.tok,
            max_context=total_len + 10,
            ctx_slack=10,
        )
        self.assertIsNone(skip_res.token_ids)
        self.assertEqual(skip_res.skip_reason, "context_limit")

        ok_res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="hello world",
            assistant_reasoning="",
            include_reasoning=False,
            tokenizer=self.tok,
            max_context=total_len + 11,
            ctx_slack=10,
        )
        self.assertIsNotNone(ok_res.token_ids)
        self.assertEqual(len(ok_res.token_ids or []), total_len)

    def test_vision_token_ids_skip_as_ambiguous(self) -> None:
        prompt_ids = self.tok.encode(
            "<|im_start|>user\n<|vision_start|>describe<|im_end|>\n<|im_start|>assistant\n"
        )
        res = build_warm_token_ids(
            prompt_ids=prompt_ids,
            assistant_text="a cat",
            assistant_reasoning="",
            include_reasoning=False,
            tokenizer=self.tok,
            max_context=4096,
            vision_token_ids=frozenset({1099}),
        )
        self.assertIsNone(res.token_ids)
        self.assertEqual(res.skip_reason, "ambiguous")


class TestTurnWarmScheduler(unittest.TestCase):
    """End-to-end concurrency, preemption, guard, and lifecycle tests."""

    def setUp(self) -> None:
        self.services: list[FakeService] = []

    def tearDown(self) -> None:
        for svc in self.services:
            svc.close()

    def _make_service(self, **kwargs) -> FakeService:
        svc = FakeService(**kwargs)
        self.services.append(svc)
        return svc

    def test_default_off_is_strict_noop(self) -> None:
        svc = self._make_service(enabled=False, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        list(svc.simulate_run(prompt_ids, joined_text="hello"))
        time.sleep(0.03)

        self.assertEqual(len(svc.engine.calls), 0)
        self.assertEqual(_warm_threads(), [])
        st = svc._turn_warm.stats()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["scheduled"], 0)
        self.assertEqual(st["completed"], 0)

    def test_clean_completion_triggers_debounced_prefill_and_telemetry(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=40.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        gen = svc.simulate_run(
            prompt_ids,
            joined_text="clean response",
            joined_reasoning="hidden reasoning",
            finish="stop",
        )
        kind, payload = next(gen)
        self.assertEqual(kind, "done")
        self.assertEqual(payload["finish"], "stop")
        gen.close()

        self.assertEqual(len(svc.engine.calls), 0)

        done = _wait_until(lambda: svc._turn_warm.stats()["completed"] == 1, timeout=1.5)
        self.assertTrue(done)
        self.assertEqual(len(svc.engine.calls), 1)
        call = svc.engine.calls[0]
        self.assertTrue(call["prefill_only"])
        self.assertEqual(call["max_new"], 0)
        self.assertEqual(
            call["ids"],
            svc.tok.encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nclean response<|im_end|>\n"
            ),
        )

        st = svc._turn_warm.stats()
        self.assertEqual(st["scheduled"], 1)
        self.assertEqual(st["completed"], 1)
        self.assertEqual(st["preempted"], 0)
        self.assertEqual(st["errors"], 0)
        self.assertEqual(st["last_warm_tokens"], len(call["ids"]))
        self.assertGreaterEqual(st["last_warm_ms"], 0.0)
        self.assertNotIn("clean response", repr(st))
        self.assertNotIn("hidden reasoning", repr(st))

    def test_cancelled_and_errored_requests_do_not_schedule(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        list(svc.simulate_run(prompt_ids, finish="cancel"))
        list(svc.simulate_run(prompt_ids, finish="error"))
        cancel_ev = threading.Event()
        cancel_ev.set()
        list(svc.simulate_run(prompt_ids, finish="stop", cancel=cancel_ev))
        with self.assertRaises(RuntimeError):
            list(svc.simulate_run(prompt_ids, raise_error=True))

        time.sleep(0.03)
        self.assertEqual(len(svc.engine.calls), 0)
        self.assertEqual(svc._turn_warm.stats()["scheduled"], 0)

    def test_rapid_followup_preempts_during_debounce_without_touching_engine(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=300.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        list(svc.simulate_run(prompt_ids, joined_text="first reply"))
        self.assertEqual(svc._turn_warm.stats()["scheduled"], 1)

        svc._run_entry()

        st = svc._turn_warm.stats()
        self.assertEqual(st["preempted"], 1)
        self.assertEqual(st["completed"], 0)
        self.assertEqual(len(svc.engine.calls), 0)
        self.assertTrue(_wait_until(lambda: len(_warm_threads()) == 0, timeout=1.0))

    def test_mid_warm_preemption_sets_stop_and_aborts_prefill_generator(self) -> None:
        entered = threading.Event()
        saw_stop = threading.Event()

        def blocking_prefill(ids, stop: threading.Event, prefill_only: bool):
            del ids
            assert prefill_only is True
            entered.set()
            while not stop.is_set():
                yield 0
                stop.wait(0.005)
            saw_stop.set()

        engine = FakeEngine(on_generate=blocking_prefill)
        svc = self._make_service(engine=engine, enabled=True, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        list(svc.simulate_run(prompt_ids, joined_text="long reply"))
        self.assertTrue(entered.wait(timeout=1.5), "warm-up never entered prefill_only")

        svc._run_entry()

        self.assertTrue(saw_stop.wait(timeout=1.5), "stop event was not signaled")
        self.assertTrue(
            _wait_until(lambda: engine.closed_count == 1 and engine.active_calls == 0, timeout=1.5)
        )
        self.assertTrue(svc.fifo.acquire(blocking=False))
        svc.fifo.release()

        st = svc._turn_warm.stats()
        self.assertEqual(st["preempted"], 1)
        self.assertEqual(st["completed"], 0)
        self.assertEqual(st["errors"], 0)

    def test_busy_engine_skips_cleanly_without_blocking(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        self.assertTrue(svc.fifo.acquire(blocking=False))
        try:
            svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
            self.assertTrue(
                _wait_until(lambda: svc._turn_warm.stats()["skipped_busy"] == 1, timeout=1.5)
            )
            self.assertEqual(len(svc.engine.calls), 0)
        finally:
            svc.fifo.release()

        with svc.status_lock:
            svc.status["queued"] = 1
        try:
            svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
            self.assertTrue(
                _wait_until(lambda: svc._turn_warm.stats()["skipped_busy"] == 2, timeout=1.5)
            )
            self.assertEqual(len(svc.engine.calls), 0)
        finally:
            with svc.status_lock:
                svc.status["queued"] = 0

        svc._batch_busy = True
        try:
            svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
            self.assertTrue(
                _wait_until(lambda: svc._turn_warm.stats()["skipped_busy"] == 3, timeout=1.5)
            )
            self.assertEqual(len(svc.engine.calls), 0)
        finally:
            svc._batch_busy = False

        svc_batch = self._make_service(
            enabled=True, debounce_ms=0.0, batch_pin=True, batch_ctl_available=False
        )
        svc_batch._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
        self.assertTrue(
            _wait_until(lambda: svc_batch._turn_warm.stats()["skipped_busy"] == 1, timeout=1.5)
        )
        self.assertEqual(svc_batch.batch_ctl_entered, 1)
        self.assertEqual(len(svc_batch.engine.calls), 0)

    def test_batch_pinned_mode_runs_when_ctl_acquired_and_idle(self) -> None:
        svc = self._make_service(
            enabled=True, debounce_ms=0.0, batch_pin=True, batch_ctl_available=True
        )
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="batched answer")
        self.assertTrue(
            _wait_until(lambda: svc._turn_warm.stats()["completed"] == 1, timeout=1.5)
        )
        self.assertEqual(svc.batch_ctl_entered, 1)
        self.assertEqual(len(svc.engine.calls), 1)
        self.assertTrue(svc.engine.calls[0]["prefill_only"])

    def test_engine_without_prefill_only_or_unloaded_skips_cleanly(self) -> None:
        prompt_ids = FakeTokenizer().encode(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        )

        svc0 = self._make_service(
            engine=FakeEngine(prefill_only_cap=0), enabled=True, debounce_ms=0.0
        )
        self.assertFalse(
            svc0._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
        )
        self.assertEqual(svc0._turn_warm.stats()["skipped_unsupported"], 1)
        self.assertEqual(len(svc0.engine.calls), 0)

        svc_none = self._make_service(
            engine=FakeEngine(prefill_only_cap=None), enabled=True, debounce_ms=0.0
        )
        self.assertFalse(
            svc_none._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
        )
        self.assertEqual(svc_none._turn_warm.stats()["skipped_unsupported"], 1)
        self.assertEqual(len(svc_none.engine.calls), 0)

        svc_unloaded = self._make_service(enabled=True, debounce_ms=0.0)
        svc_unloaded._loaded = False
        self.assertFalse(
            svc_unloaded._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
        )
        self.assertEqual(svc_unloaded._turn_warm.stats()["skipped_unsupported"], 1)
        self.assertEqual(len(svc_unloaded.engine.calls), 0)

    def test_context_limit_guard_skips_in_scheduler(self) -> None:
        svc = self._make_service(
            engine=FakeEngine(max_context=20),
            enabled=True,
            debounce_ms=0.0,
            ctx_slack=10,
        )
        prompt_ids = svc.tok.encode(
            "<|im_start|>user\none two three four five six<|im_end|>\n<|im_start|>assistant\n"
        )
        svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="seven eight nine")

        self.assertTrue(
            _wait_until(lambda: svc._turn_warm.stats()["skipped_context"] == 1, timeout=1.5)
        )
        self.assertEqual(len(svc.engine.calls), 0)
        self.assertEqual(svc._turn_warm.stats()["completed"], 0)

    def test_tool_calls_and_images_skipped_as_ambiguous(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        self.assertFalse(
            svc._turn_warm.schedule(
                prompt_ids=prompt_ids, assistant_text="calling tool", has_tool_calls=True
            )
        )
        self.assertFalse(
            svc._turn_warm.schedule(
                prompt_ids=prompt_ids, assistant_text="describing image", has_images=True
            )
        )
        self.assertEqual(svc._turn_warm.stats()["skipped_ambiguous"], 2)
        self.assertEqual(len(svc.engine.calls), 0)

    def test_single_flight_coalescing_during_debounce_and_inflight(self) -> None:
        svc = self._make_service(enabled=True, debounce_ms=60.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        for i in range(5):
            svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text=f"reply_{i}")

        self.assertTrue(
            _wait_until(lambda: svc._turn_warm.stats()["completed"] == 1, timeout=1.5)
        )
        self.assertEqual(len(svc.engine.calls), 1)
        self.assertEqual(svc.engine.max_concurrent_calls, 1)
        self.assertEqual(
            svc.engine.calls[0]["ids"],
            svc.tok.encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nreply_4<|im_end|>\n"
            ),
        )
        st = svc._turn_warm.stats()
        self.assertEqual(st["scheduled"], 5)
        self.assertEqual(st["coalesced"], 4)
        self.assertEqual(st["completed"], 1)

        first_entered = threading.Event()

        def staged_prefill(ids, stop: threading.Event, prefill_only: bool):
            del prefill_only
            if not first_entered.is_set():
                first_entered.set()
                while not stop.is_set():
                    yield 0
                    stop.wait(0.005)
            else:
                yield 0

        engine2 = FakeEngine(on_generate=staged_prefill)
        svc2 = self._make_service(engine=engine2, enabled=True, debounce_ms=0.0)
        prompt_ids2 = svc2.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        svc2._turn_warm.schedule(prompt_ids=prompt_ids2, assistant_text="turn_alpha")
        self.assertTrue(first_entered.wait(timeout=1.5))

        svc2._turn_warm.schedule(prompt_ids=prompt_ids2, assistant_text="turn_beta")

        self.assertTrue(
            _wait_until(lambda: svc2._turn_warm.stats()["completed"] == 1, timeout=1.5)
        )
        self.assertEqual(engine2.max_concurrent_calls, 1)
        self.assertEqual(svc2._turn_warm.stats()["coalesced"], 1)
        self.assertEqual(svc2._turn_warm.stats()["completed"], 1)
        self.assertEqual(
            engine2.calls[-1]["ids"],
            svc2.tok.encode(
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nturn_beta<|im_end|>\n"
            ),
        )

    def test_engine_exception_recorded_and_fifo_released(self) -> None:
        def failing_prefill(ids, stop, prefill_only):
            del ids, stop, prefill_only
            raise RuntimeError("gpu oom")
            yield 0  # pragma: no cover

        svc = self._make_service(
            engine=FakeEngine(on_generate=failing_prefill),
            enabled=True,
            debounce_ms=0.0,
        )
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="hello")
        self.assertTrue(
            _wait_until(lambda: svc._turn_warm.stats()["errors"] == 1, timeout=1.5)
        )
        self.assertTrue(svc.fifo.acquire(blocking=False))
        svc.fifo.release()

    def test_unload_cancel_and_wait_remains_reusable_and_shutdown_cleans_threads(self) -> None:
        entered = threading.Event()

        def slow_prefill(ids, stop: threading.Event, prefill_only: bool):
            del ids, prefill_only
            if not entered.is_set():
                entered.set()
                while not stop.is_set():
                    yield 0
                    stop.wait(0.005)
            else:
                yield 0

        engine = FakeEngine(on_generate=slow_prefill)
        svc = self._make_service(engine=engine, enabled=True, debounce_ms=0.0)
        prompt_ids = svc.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")

        svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="before_unload")
        self.assertTrue(entered.wait(timeout=1.5))
        self.assertTrue(svc.unload())
        self.assertEqual(engine.active_calls, 0)

        svc._loaded = True
        svc._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="after_reload")
        self.assertTrue(
            _wait_until(lambda: svc._turn_warm.stats()["completed"] == 1, timeout=1.5)
        )

        svc2 = self._make_service(enabled=True, debounce_ms=5000.0)
        svc2._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="pending_at_close")
        self.assertTrue(svc2.close())
        self.assertTrue(svc2.close())
        self.assertFalse(
            svc2._turn_warm.schedule(prompt_ids=prompt_ids, assistant_text="after_close")
        )
        self.assertEqual(_warm_threads(), [])
        self.assertEqual(svc2._turn_warm.stats()["errors"], 0)


if __name__ == "__main__":
    unittest.main()
