"""Proactive end-of-turn KV cache warm-up scheduler for PolyStrata (Fixes #706).

Pure-Python stdlib module (zero third-party dependencies, 0-byte diff on Strata C++).
When explicitly opted in (``proactive_turn_warm=True``), cleanly completed text
assistant turns schedule a debounced, single-flight, immediately preemptible
``prefill_only=True`` warm-up of the canonical post-turn KV prefix while the GPU
would otherwise sit idle between turns.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
import contextlib
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
import math
import threading
import time
from typing import Any, Protocol, runtime_checkable

DEFAULT_DEBOUNCE_MS: float = 150.0
DEFAULT_CTX_SLACK: int = 64
DEFAULT_SHUTDOWN_TIMEOUT_S: float = 2.0

DEFAULT_TURN_CLOSE: str = "<|im_end|>\n"
DEFAULT_THINK_OPEN: str = "<think>\n"
DEFAULT_THINK_CLOSE: str = "\n</think>\n\n"

_VISION_ID_ATTRS: tuple[str, ...] = (
    "image_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "video_token_id",
    "image_pad_id",
)
_VISION_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|vision_start|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


@dataclass(frozen=True, slots=True)
class TurnWarmConfig:
    """Configuration for proactive end-of-turn KV warm-up."""

    enabled: bool = False
    debounce_ms: float = DEFAULT_DEBOUNCE_MS
    ctx_slack: int = DEFAULT_CTX_SLACK
    turn_close: str | None = None
    think_open: str | None = None
    think_close: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(
                f"proactive_turn_warm enabled must be a bool, got {type(self.enabled).__name__}"
            )
        if (
            isinstance(self.debounce_ms, bool)
            or not isinstance(self.debounce_ms, (int, float))
            or not math.isfinite(self.debounce_ms)
            or self.debounce_ms < 0
        ):
            raise ValueError(
                f"debounce_ms must be a finite non-negative number, got {self.debounce_ms!r}"
            )
        if (
            isinstance(self.ctx_slack, bool)
            or not isinstance(self.ctx_slack, int)
            or self.ctx_slack < 0
        ):
            raise ValueError(
                f"ctx_slack must be a non-negative int, got {self.ctx_slack!r}"
            )
        for field_name in ("turn_close", "think_open", "think_close"):
            val = getattr(self, field_name)
            if val is not None and not isinstance(val, str):
                raise ValueError(
                    f"{field_name} must be a str or None, got {type(val).__name__}"
                )


def parse_proactive_turn_warm(
    cfg: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None = None,
) -> bool:
    """Parse and strictly validate the opt-in ``proactive_turn_warm`` setting.

    Precedence:
      1. CLI override (``overrides["proactive_turn_warm"]`` when not ``None``)
      2. Model config JSON (``cfg["proactive_turn_warm"]``)
      3. Default ``False``

    Raises ``ValueError`` if a provided config or override value is not a ``bool``.
    """
    cfg_val = False
    if cfg is not None and "proactive_turn_warm" in cfg:
        raw = cfg["proactive_turn_warm"]
        if not isinstance(raw, bool):
            raise ValueError(
                f"proactive_turn_warm must be a bool in config, "
                f"got {type(raw).__name__} ({raw!r})"
            )
        cfg_val = raw

    if overrides is not None and "proactive_turn_warm" in overrides:
        over_raw = overrides["proactive_turn_warm"]
        if over_raw is not None:
            if not isinstance(over_raw, bool):
                raise ValueError(
                    f"proactive_turn_warm override must be a bool or None, "
                    f"got {type(over_raw).__name__} ({over_raw!r})"
                )
            return over_raw

    return cfg_val


def add_proactive_turn_warm_arg(parser: argparse.ArgumentParser) -> None:
    """Register ``--proactive-turn-warm`` / ``--no-proactive-turn-warm`` CLI flags."""
    parser.add_argument(
        "--proactive-turn-warm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "opt-in: proactively prefill the canonical post-turn KV prefix while "
            "the engine is idle between turns (also \"proactive_turn_warm\" in the config; "
            "default: off)"
        ),
    )


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val) > 0


def resolve_turn_markers(
    template: Any,
    tokenizer: Any,
    *,
    turn_close: str | None = None,
    think_open: str | None = None,
    think_close: str | None = None,
) -> tuple[str, str, str]:
    """Resolve deterministic ``(turn_close, think_open, think_close)`` markers."""
    resolved_close: str | None = turn_close
    if resolved_close is None and template is not None:
        for attr in ("turn_close", "assistant_turn_close", "eot_suffix"):
            val = getattr(template, attr, None)
            if _is_non_empty_str(val):
                resolved_close = val
                break
        if resolved_close is None:
            im_end = getattr(template, "im_end", None)
            if _is_non_empty_str(im_end):
                resolved_close = im_end if im_end.endswith("\n") else f"{im_end}\n"

    if resolved_close is None and tokenizer is not None:
        eos = getattr(tokenizer, "eos_token", None)
        if _is_non_empty_str(eos):
            if eos == "<|im_end|>":
                resolved_close = "<|im_end|>\n"
            elif eos in ("<|eot_id|>", "<|endoftext|>"):
                resolved_close = eos
            else:
                resolved_close = f"{eos}\n"

    if resolved_close is None:
        resolved_close = DEFAULT_TURN_CLOSE

    resolved_think_open: str | None = think_open
    if resolved_think_open is None and template is not None:
        val = getattr(template, "think_open", None)
        if _is_non_empty_str(val):
            resolved_think_open = val
        else:
            start = getattr(template, "think_start", None)
            if _is_non_empty_str(start):
                resolved_think_open = start if start.endswith("\n") else f"{start}\n"
    if resolved_think_open is None:
        resolved_think_open = DEFAULT_THINK_OPEN

    resolved_think_close: str | None = think_close
    if resolved_think_close is None and template is not None:
        val = getattr(template, "think_close", None)
        if _is_non_empty_str(val):
            resolved_think_close = val
        else:
            end = getattr(template, "think_end", None)
            if _is_non_empty_str(end):
                resolved_think_close = (
                    end
                    if (end.startswith("\n") or end.endswith("\n"))
                    else f"\n{end}\n\n"
                )
    if resolved_think_close is None:
        resolved_think_close = DEFAULT_THINK_CLOSE

    return resolved_close, resolved_think_open, resolved_think_close


def extract_vision_token_ids(vision: Any, tokenizer: Any) -> frozenset[int]:
    """Collect known multimodal/vision special token IDs if configured."""
    ids: set[int] = set()
    for obj in (vision, tokenizer):
        if obj is None:
            continue
        for attr in _VISION_ID_ATTRS:
            val = getattr(obj, attr, None)
            if type(val) is int and val >= 0:
                ids.add(val)

    if vision is not None and tokenizer is not None and not ids:
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if callable(convert):
            for tok_str in _VISION_SPECIAL_TOKENS:
                try:
                    tid = convert(tok_str)
                except Exception:
                    continue
                if type(tid) is int and tid >= 0 and tid != unk_id:
                    ids.add(tid)

    return frozenset(ids)


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return list(encoded)


@dataclass(frozen=True, slots=True)
class WarmBuildResult:
    """Outcome of building a canonical post-turn warm-up token sequence."""

    token_ids: list[int] | None
    skip_reason: str | None = None
    added_tokens: int = 0


def build_warm_token_ids(
    *,
    prompt_ids: Sequence[int],
    assistant_text: str,
    assistant_reasoning: str,
    include_reasoning: bool,
    tokenizer: Any,
    template: Any = None,
    max_context: int | None = None,
    ctx_slack: int = DEFAULT_CTX_SLACK,
    turn_close: str | None = None,
    think_open: str | None = None,
    think_close: str | None = None,
    vision_token_ids: frozenset[int] = frozenset(),
) -> WarmBuildResult:
    """Build the canonical post-turn KV prefix token IDs.

    Canonical form:
      ``base_prompt_ids + assistant_canonical_tokens + turn_close_tokens``

    Boundary rules:
      - If ``include_reasoning`` is True and ``assistant_reasoning`` has non-empty
        content, the assistant span carries ``<think>\\n{reasoning}\\n</think>\\n\\n{text}``
        (avoiding duplicate ``<think>\\n`` if ``prompt_ids`` already ended with it).
      - If ``include_reasoning`` is False (or reasoning is empty), the assistant span
        carries only ``assistant_text`` and strips a trailing generation-only
        ``<think>\\n`` prefix from ``prompt_ids`` if present, matching the canonical
        stripped-thinking conversation history sent on the next user turn.
      - Always appends deterministic ``turn_close_tokens`` (default ``<|im_end|>\\n``)
        unless already present at the end of the formatted assistant span.
    """
    if not prompt_ids:
        return WarmBuildResult(token_ids=None, skip_reason="empty")

    if vision_token_ids and any(tid in vision_token_ids for tid in prompt_ids):
        return WarmBuildResult(token_ids=None, skip_reason="ambiguous")

    text = assistant_text or ""
    raw_reasoning = assistant_reasoning or ""
    cleaned_reasoning = raw_reasoning.strip("\n")
    keep_reasoning = bool(include_reasoning and cleaned_reasoning)

    if not text and not keep_reasoning:
        return WarmBuildResult(token_ids=None, skip_reason="empty")

    if (
        max_context is None
        or isinstance(max_context, bool)
        or not isinstance(max_context, int)
        or max_context <= ctx_slack
    ):
        return WarmBuildResult(token_ids=None, skip_reason="context_limit")

    limit = max_context - ctx_slack
    if len(prompt_ids) >= limit:
        return WarmBuildResult(token_ids=None, skip_reason="context_limit")

    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        return WarmBuildResult(token_ids=None, skip_reason="unsupported")

    close_str, t_open_str, t_close_str = resolve_turn_markers(
        template,
        tokenizer,
        turn_close=turn_close,
        think_open=think_open,
        think_close=think_close,
    )

    think_open_ids = _encode_no_special(tokenizer, t_open_str) if t_open_str else []
    prompt_ends_with_think_open = (
        bool(think_open_ids)
        and len(prompt_ids) >= len(think_open_ids)
        and list(prompt_ids[-len(think_open_ids) :]) == think_open_ids
    )

    custom_formatter = getattr(template, "format_assistant_turn", None)
    if callable(custom_formatter):
        base_ids = (
            list(prompt_ids[: -len(think_open_ids)])
            if prompt_ends_with_think_open
            else list(prompt_ids)
        )
        canonical_assistant = str(
            custom_formatter(
                text=text,
                reasoning=cleaned_reasoning if keep_reasoning else "",
                include_reasoning=keep_reasoning,
            )
        )
    elif keep_reasoning:
        base_ids = list(prompt_ids)
        body_text = text.lstrip("\n") if t_close_str.endswith("\n\n") else text
        if prompt_ends_with_think_open:
            canonical_assistant = f"{cleaned_reasoning}{t_close_str}{body_text}"
        else:
            canonical_assistant = (
                f"{t_open_str}{cleaned_reasoning}{t_close_str}{body_text}"
            )
    else:
        base_ids = (
            list(prompt_ids[: -len(think_open_ids)])
            if prompt_ends_with_think_open
            else list(prompt_ids)
        )
        canonical_assistant = text

    assistant_tokens = _encode_no_special(tokenizer, canonical_assistant)
    if close_str and not canonical_assistant.endswith(close_str):
        close_tokens = _encode_no_special(tokenizer, close_str)
    else:
        close_tokens = []

    warm_ids = base_ids + assistant_tokens + close_tokens
    if len(warm_ids) <= len(prompt_ids):
        return WarmBuildResult(token_ids=None, skip_reason="no_new_tokens")

    if len(warm_ids) >= limit:
        return WarmBuildResult(token_ids=None, skip_reason="context_limit")

    return WarmBuildResult(
        token_ids=warm_ids,
        skip_reason=None,
        added_tokens=len(warm_ids) - len(base_ids),
    )


@runtime_checkable
class TurnWarmBackend(Protocol):
    """Minimal backend interface separating scheduler logic from ``Service``."""

    @property
    def tokenizer(self) -> Any: ...

    @property
    def template(self) -> Any: ...

    def is_loaded(self) -> bool: ...

    def supports_prefill_only(self) -> bool: ...

    def max_context(self) -> int | None: ...

    def is_idle(self) -> bool: ...

    def batch_slots_busy(self) -> bool: ...

    def can_batch_pin_start(self) -> bool: ...

    def hold_batch_ctl(self) -> AbstractContextManager[bool]: ...

    def try_acquire_fifo(self) -> bool: ...

    def release_fifo(self) -> None: ...

    def prefill_only(
        self, ids: list[int], stop: threading.Event
    ) -> Iterator[Any]: ...

    def vision_token_ids(self) -> frozenset[int]: ...


class ServiceTurnWarmBackend:
    """Adapter binding ``TurnWarmScheduler`` to ``terminal.serve.server.Service``."""

    __slots__ = ("_svc",)

    def __init__(self, service: Any) -> None:
        self._svc = service

    @property
    def tokenizer(self) -> Any:
        return self._svc.tok

    @property
    def template(self) -> Any:
        return self._svc.template

    def is_loaded(self) -> bool:
        loaded_fn = getattr(self._svc, "loaded", None)
        if callable(loaded_fn):
            return bool(loaded_fn())
        return self._svc.engine is not None

    def supports_prefill_only(self) -> bool:
        engine = getattr(self._svc, "engine", None)
        if engine is None:
            return False
        info = getattr(engine, "info", None)
        if isinstance(info, Mapping) and "prefill_only" in info:
            cap = info.get("prefill_only")
            if cap is False or (type(cap) is int and cap == 0) or cap is None:
                return False
            if cap is True or (type(cap) is int and cap == 1):
                accepts_fn = getattr(self._svc, "_engine_generate_accepts", None)
                return bool(accepts_fn("prefill_only")) if callable(accepts_fn) else True
            return False
        # Real StrataEngine does not advertise info["prefill_only"]; Service checks
        # generate(..., prefill_only=True) signature via _engine_generate_accepts().
        accepts_fn = getattr(self._svc, "_engine_generate_accepts", None)
        if callable(accepts_fn):
            return bool(accepts_fn("prefill_only"))
        return False

    def max_context(self) -> int | None:
        engine = getattr(self._svc, "engine", None)
        if engine is None:
            return None
        val = getattr(engine, "max_context", None)
        return val if (type(val) is int and val > 0) else None

    def is_idle(self) -> bool:
        with self._svc.status_lock:
            st = self._svc.status
            if st.get("busy") or (st.get("queued", 0) > 0):
                return False
        live = getattr(self._svc, "live_reqs", None)
        if live:
            return False
        return True

    def batch_slots_busy(self) -> bool:
        fn = getattr(self._svc, "_batch_slots_busy", None)
        return bool(fn()) if callable(fn) else False

    def can_batch_pin_start(self) -> bool:
        fn = getattr(self._svc, "_can_batch_pin_start", None)
        return bool(fn()) if callable(fn) else False

    def hold_batch_ctl(self) -> AbstractContextManager[bool]:
        fn = getattr(self._svc, "_hold_batch_ctl", None)
        if callable(fn):
            return fn()
        return contextlib.nullcontext(False)

    def try_acquire_fifo(self) -> bool:
        # Strict non-blocking acquisition: warm-up NEVER queues behind real requests.
        return bool(self._svc.fifo.acquire(blocking=False))

    def release_fifo(self) -> None:
        self._svc.fifo.release()

    def prefill_only(self, ids: list[int], stop: threading.Event) -> Iterator[Any]:
        return self._svc.engine.generate(ids, 0, {}, stop, prefill_only=True)

    def vision_token_ids(self) -> frozenset[int]:
        return extract_vision_token_ids(
            getattr(self._svc, "vision", None),
            getattr(self._svc, "tok", None),
        )


@dataclass(slots=True)
class _WarmJob:
    generation: int
    deadline: float
    prompt_ids: list[int]
    assistant_text: str
    assistant_reasoning: str
    include_reasoning: bool
    cancel_event: threading.Event
    cancel_reason: str | None = None
    outcome_recorded: bool = False


class TurnWarmScheduler:
    """Single-flight, debounced, preemptible end-of-turn KV warm-up scheduler.

    Concurrency invariants:
      - Zero background threads when disabled or idle.
      - At most one warm-up worker executes engine prefill at any instant.
      - ``_cond`` is a strict leaf lock (never held while calling backend/engine/
        tokenizer methods), guaranteeing deadlock freedom.
      - ``cancel_active()`` is non-blocking and immediately cancels pending
        debounce waits or signals in-flight ``prefill_only`` cancellation.
      - ``cancel_and_wait()`` cancels and waits for any in-flight engine call to
        exit while keeping the scheduler reusable (for ``Service.unload()``).
      - ``shutdown()`` permanently closes the scheduler and joins all worker
        threads within a bounded timeout (for ``Service.close()``).
    """

    def __init__(
        self,
        backend: TurnWarmBackend,
        config: TurnWarmConfig | None = None,
    ) -> None:
        self._backend = backend
        self._config = config if config is not None else TurnWarmConfig()
        self._enabled: bool = self._config.enabled

        self._cond = threading.Condition(threading.Lock())
        self._closed: bool = False
        self._generation: int = 0
        self._pending_job: _WarmJob | None = None
        self._active_job: _WarmJob | None = None
        self._worker: threading.Thread | None = None
        self._threads: set[threading.Thread] = set()

        # Thread-safe telemetry counters (never store prompt text or PII).
        self._stats: dict[str, int | float] = {
            "scheduled": 0,
            "completed": 0,
            "preempted": 0,
            "skipped_busy": 0,
            "skipped_unsupported": 0,
            "skipped_context": 0,
            "skipped_ambiguous": 0,
            "skipped_empty": 0,
            "coalesced": 0,
            "errors": 0,
            "last_warm_tokens": 0,
            "last_warm_ms": 0.0,
        }

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def config(self) -> TurnWarmConfig:
        return self._config

    def set_enabled(self, enabled: bool) -> None:
        """Toggle proactive warm-up safely at runtime."""
        if not isinstance(enabled, bool):
            raise ValueError(
                f"proactive_turn_warm must be a bool, got {type(enabled).__name__}"
            )
        with self._cond:
            self._enabled = enabled
            self._config = replace(self._config, enabled=enabled)
            if not enabled:
                self._cancel_locked(reason="preempted")
                self._cond.notify_all()

    def stats(self) -> dict[str, Any]:
        """Return a thread-safe, PII-free snapshot of telemetry counters."""
        with self._cond:
            return {
                "enabled": self._enabled,
                "debounce_ms": self._config.debounce_ms,
                **self._stats,
            }

    def schedule(
        self,
        *,
        prompt_ids: Sequence[int],
        assistant_text: str,
        assistant_reasoning: str = "",
        include_reasoning: bool = False,
        has_tool_calls: bool = False,
        has_images: bool = False,
    ) -> bool:
        """Schedule a debounced, single-flight warm-up after a clean turn.

        Returns ``True`` if a warm-up job was queued, ``False`` if disabled,
        closed, or skipped by a fast eligibility guard. Never raises.
        """
        if not self._enabled:
            return False

        try:
            with self._cond:
                if not self._enabled or self._closed:
                    return False

            if has_tool_calls or has_images:
                self._inc_stat("skipped_ambiguous")
                return False

            if not self._backend.is_loaded() or not self._backend.supports_prefill_only():
                self._inc_stat("skipped_unsupported")
                return False

            cleaned_reasoning = (assistant_reasoning or "").strip("\n")
            if not prompt_ids or (
                not assistant_text and not (include_reasoning and cleaned_reasoning)
            ):
                self._inc_stat("skipped_empty")
                return False

            prompt_copy = list(prompt_ids)
            debounce_s = self._config.debounce_ms / 1000.0

            with self._cond:
                if not self._enabled or self._closed:
                    return False

                # Single-flight coalescing: supersede any older pending or active job.
                self._cancel_locked(reason="coalesced")

                self._generation += 1
                job = _WarmJob(
                    generation=self._generation,
                    deadline=time.monotonic() + debounce_s,
                    prompt_ids=prompt_copy,
                    assistant_text=assistant_text or "",
                    assistant_reasoning=assistant_reasoning or "",
                    include_reasoning=bool(include_reasoning),
                    cancel_event=threading.Event(),
                )
                self._pending_job = job
                self._stats["scheduled"] += 1

                if self._worker is None:
                    worker = threading.Thread(
                        target=self._worker_loop,
                        name="polystrata-turn-warm",
                        daemon=True,
                    )
                    self._worker = worker
                    self._threads.add(worker)
                    try:
                        worker.start()
                    except BaseException:
                        self._worker = None
                        self._threads.discard(worker)
                        self._pending_job = None
                        self._stats["errors"] += 1
                        return False

                self._cond.notify_all()
                return True
        except Exception:
            self._inc_stat("errors")
            return False

    def cancel_active(self) -> bool:
        """Immediately preempt any pending or in-flight warm-up job.

        Called at entry of ``Service._run()`` on every real user request.
        Non-blocking and O(1); returns ``True`` if a job was preempted.
        """
        if not self._enabled and self._pending_job is None and self._active_job is None:
            return False
        with self._cond:
            cancelled = self._cancel_locked(reason="preempted")
            if cancelled:
                self._cond.notify_all()
            return cancelled

    def cancel_and_wait(
        self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_S
    ) -> bool:
        """Cancel any pending/active warm-up and wait until no engine call is active.

        Keeps the scheduler reusable afterwards (safe for ``Service.unload()``).
        Returns ``True`` if idle within ``timeout`` seconds.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            self._cancel_locked(reason="preempted")
            self._cond.notify_all()
            if self._worker is threading.current_thread():
                return False
            while self._active_job is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def shutdown(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_S) -> bool:
        """Permanently stop the scheduler, cancel work, and join all worker threads.

        Idempotent. Returns ``True`` if all worker threads exited within ``timeout``.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            self._closed = True
            self._cancel_locked(reason="shutdown")
            self._cond.notify_all()
            threads = [
                t for t in self._threads if t is not threading.current_thread()
            ]

        all_joined = True
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                if thread.is_alive():
                    all_joined = False
                continue
            thread.join(timeout=remaining)
            if thread.is_alive():
                all_joined = False
        return all_joined

    def _inc_stat(self, key: str) -> None:
        with self._cond:
            self._stats[key] += 1

    def _cancel_locked(self, *, reason: str) -> bool:
        """Cancel pending and/or active jobs while holding ``self._cond``."""
        cancelled = False

        if self._pending_job is not None:
            pending = self._pending_job
            self._pending_job = None
            pending.cancel_event.set()
            if pending.cancel_reason is None:
                pending.cancel_reason = reason
            if not pending.outcome_recorded:
                pending.outcome_recorded = True
                if reason in ("preempted", "coalesced"):
                    self._stats[reason] += 1
            cancelled = True

        if self._active_job is not None:
            active = self._active_job
            if not active.cancel_event.is_set():
                active.cancel_event.set()
            if active.cancel_reason is None:
                active.cancel_reason = reason
            if not active.outcome_recorded:
                active.outcome_recorded = True
                if reason in ("preempted", "coalesced"):
                    self._stats[reason] += 1
            cancelled = True

        return cancelled

    def _finish_job(
        self,
        job: _WarmJob,
        outcome: str,
        *,
        warm_tokens: int = 0,
        warm_ms: float = 0.0,
    ) -> None:
        with self._cond:
            if not job.outcome_recorded:
                job.outcome_recorded = True
                if outcome == "completed":
                    self._stats["completed"] += 1
                    self._stats["last_warm_tokens"] = warm_tokens
                    self._stats["last_warm_ms"] = round(warm_ms, 3)
                elif outcome in self._stats:
                    self._stats[outcome] += 1
            if self._active_job is job:
                self._active_job = None
                self._cond.notify_all()

    def _worker_loop(self) -> None:
        me = threading.current_thread()
        try:
            while True:
                with self._cond:
                    if self._closed:
                        if self._worker is me:
                            self._worker = None
                        return

                    job = self._pending_job
                    if job is None:
                        # Exit cleanly when idle: zero lingering background threads.
                        if self._worker is me:
                            self._worker = None
                        return

                    remaining = job.deadline - time.monotonic()
                    if remaining > 0.0:
                        self._cond.wait(timeout=remaining)
                        continue

                    self._pending_job = None
                    self._active_job = job

                try:
                    self._execute_job(job)
                finally:
                    with self._cond:
                        if self._active_job is job:
                            self._active_job = None
                            self._cond.notify_all()
        finally:
            with self._cond:
                if self._worker is me:
                    self._worker = None
                self._threads.discard(me)
                self._cond.notify_all()

    def _is_closed(self) -> bool:
        with self._cond:
            return self._closed

    def _cancel_outcome(self, job: _WarmJob) -> str:
        if job.cancel_reason in ("preempted", "coalesced"):
            return job.cancel_reason
        if job.cancel_reason == "shutdown":
            return "shutdown"
        return "preempted"

    def _execute_job(self, job: _WarmJob) -> None:
        backend = self._backend
        stop = job.cancel_event

        try:
            # 1. Pre-lock fast checks (never acquire fifo if cancelled/busy/unsupported).
            if stop.is_set() or self._is_closed():
                self._finish_job(job, self._cancel_outcome(job))
                return

            if not backend.is_loaded() or not backend.supports_prefill_only():
                self._finish_job(job, "skipped_unsupported")
                return

            if not backend.is_idle() or backend.batch_slots_busy():
                self._finish_job(job, "skipped_busy")
                return

            # 2. Build canonical post-turn token sequence off the request thread.
            build = build_warm_token_ids(
                prompt_ids=job.prompt_ids,
                assistant_text=job.assistant_text,
                assistant_reasoning=job.assistant_reasoning,
                include_reasoning=job.include_reasoning,
                tokenizer=backend.tokenizer,
                template=backend.template,
                max_context=backend.max_context(),
                ctx_slack=self._config.ctx_slack,
                turn_close=self._config.turn_close,
                think_open=self._config.think_open,
                think_close=self._config.think_close,
                vision_token_ids=backend.vision_token_ids(),
            )
            if build.skip_reason is not None or build.token_ids is None:
                reason_map = {
                    "context_limit": "skipped_context",
                    "ambiguous": "skipped_ambiguous",
                    "unsupported": "skipped_unsupported",
                    "empty": "skipped_empty",
                    "no_new_tokens": "skipped_empty",
                }
                self._finish_job(
                    job, reason_map.get(build.skip_reason or "", "skipped_unsupported")
                )
                return

            warm_ids = build.token_ids

            # 3. Re-check preemption and idleness immediately before trying fifo.
            if stop.is_set() or self._is_closed():
                self._finish_job(job, self._cancel_outcome(job))
                return

            if not backend.is_idle() or backend.batch_slots_busy():
                self._finish_job(job, "skipped_busy")
                return

            # 4. Non-blocking fifo acquire: never queue behind or block real requests.
            if not backend.try_acquire_fifo():
                self._finish_job(job, "skipped_busy")
                return

            try:
                # 5. Double-check all safety invariants under fifo.
                if stop.is_set() or self._is_closed():
                    self._finish_job(job, self._cancel_outcome(job))
                    return

                if not backend.is_loaded() or not backend.supports_prefill_only():
                    self._finish_job(job, "skipped_unsupported")
                    return

                if not backend.is_idle() or backend.batch_slots_busy():
                    self._finish_job(job, "skipped_busy")
                    return

                # 6. Execute cancellable prefill_only=True pass (batch or non-batch).
                t0 = time.monotonic()
                if backend.can_batch_pin_start():
                    with backend.hold_batch_ctl() as got_ctl:
                        if not got_ctl:
                            self._finish_job(job, "skipped_busy")
                            return
                        if stop.is_set() or self._is_closed():
                            self._finish_job(job, self._cancel_outcome(job))
                            return
                        if not backend.is_idle() or backend.batch_slots_busy():
                            self._finish_job(job, "skipped_busy")
                            return
                        completed = self._drain_prefill(backend, warm_ids, stop)
                else:
                    completed = self._drain_prefill(backend, warm_ids, stop)

                elapsed_ms = (time.monotonic() - t0) * 1000.0
                if completed and not stop.is_set() and not self._is_closed():
                    self._finish_job(
                        job,
                        "completed",
                        warm_tokens=len(warm_ids),
                        warm_ms=elapsed_ms,
                    )
                else:
                    self._finish_job(job, self._cancel_outcome(job))
            finally:
                backend.release_fifo()
        except Exception:
            self._finish_job(job, "errors")

    @staticmethod
    def _drain_prefill(
        backend: TurnWarmBackend,
        warm_ids: list[int],
        stop: threading.Event,
    ) -> bool:
        gen = backend.prefill_only(warm_ids, stop)
        if gen is None:
            return False
        try:
            for _ in gen:
                if stop.is_set():
                    return False
        finally:
            close_fn = getattr(gen, "close", None)
            if callable(close_fn):
                close_fn()
        return not stop.is_set()
