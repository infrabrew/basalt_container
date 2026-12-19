"""Token counting, idempotent prompt pruning, and tiered watermark compaction.

Designed for KV-cache-friendly operation in front of a Basalt inference server:
- Loads an optional HuggingFace ``tokenizer.json`` once into RAM at startup,
  falling back to a fast ``len(text) // 4`` character heuristic.
- Runs deterministic, strictly idempotent pruning with a pluggable hook for
  heuristic or semantic pruners (e.g., LLMLingua).
- Applies high/low watermark hysteresis so requests below ``SOFT_TRIGGER_RATIO``
  preserve Basalt's prefix KV cache.
- Executes CPU-bound tokenization/pruning/compaction via ``asyncio.to_thread``
  so FastAPI's event loop remains non-blocking for concurrent SSE streams.
- Fails open on any optimizer error, returning the original unmodified payload.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import re
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Protocol, runtime_checkable

from config import CompactionMode, ProxySettings

logger = logging.getLogger("basalt_proxy.optimizer")

CompactionTier = Literal["none", "soft", "hard"]

_PRUNED_DUMP_MARKER = "\n[... pruned oversized output ...]\n"
_REPEATED_LINE_RE = re.compile(r"^\[\.\.\. repeated \d+ times \.\.\.\]$")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Per-message framing overhead for chat completions (role tags, separators)
_CHAT_MESSAGE_OVERHEAD_TOKENS = 4
_CHAT_REPLY_PRIMING_TOKENS = 3
_IMAGE_PART_ESTIMATE_TOKENS = 256


@runtime_checkable
class TextPruner(Protocol):
    """Pluggable interface for heuristic or semantic text pruners (e.g., LLMLingua)."""

    def prune(self, text: str, *, role: str = "user") -> str:
        """Return a cleaned/pruned version of ``text``."""
        ...


AsyncPrunerHook = Callable[[str, str], Awaitable[str] | str]
SummarizerHook = Callable[[list[dict[str, Any]], int], Awaitable[str] | str]


class DefaultDeterministicPruner:
    """Fast, strictly idempotent prompt pruner.

    Guarantees ``prune(prune(x)) == prune(x)`` for all inputs ``x`` while
    preserving fenced code block indentation and linear O(N) runtime.
    """

    def __init__(self, max_dump_chars: int = 12000) -> None:
        self.max_dump_chars = max(512, max_dump_chars)

    def prune(self, text: str, *, role: str = "user") -> str:
        if not text:
            return text

        # 1. Normalize line endings
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Line-level cleanup (preserving fenced code blocks)
        raw_lines = normalized.split("\n")
        cleaned_lines: list[str] = []
        in_fence = False

        for line in raw_lines:
            stripped_right = line.rstrip(" \t")
            l_stripped = stripped_right.lstrip(" \t")
            if l_stripped.startswith("```"):
                in_fence = not in_fence
                cleaned_lines.append(stripped_right)
                continue

            if in_fence:
                cleaned_lines.append(stripped_right)
            else:
                indent_len = len(stripped_right) - len(l_stripped)
                indent = stripped_right[:indent_len]
                collapsed = _MULTI_SPACE_RE.sub(" ", l_stripped)
                cleaned_lines.append(indent + collapsed)

        # 3. Collapse 4+ consecutive identical non-empty lines (log spam / repeated traces)
        deduped_lines: list[str] = []
        idx = 0
        total_lines = len(cleaned_lines)
        while idx < total_lines:
            current = cleaned_lines[idx]
            if not current or _REPEATED_LINE_RE.match(current):
                deduped_lines.append(current)
                idx += 1
                continue

            run_end = idx + 1
            while run_end < total_lines and cleaned_lines[run_end] == current:
                run_end += 1

            run_len = run_end - idx
            if run_len >= 4:
                deduped_lines.append(current)
                deduped_lines.append(f"[... repeated {run_len} times ...]")
            else:
                deduped_lines.extend(cleaned_lines[idx:run_end])
            idx = run_end

        result = "\n".join(deduped_lines)

        # 4. Collapse excessive blank lines
        result = _MULTI_NEWLINE_RE.sub("\n\n", result)

        # 5. Deduplicate verbatim repeated boilerplate paragraphs (>= 120 chars, outside code blocks)
        result = self._deduplicate_paragraphs(result)

        # 6. Truncate oversized raw dumps (tool outputs or huge log blobs)
        # Head + marker + tail is strictly <= limit, guaranteeing idempotency.
        limit = self.max_dump_chars if role == "tool" else self.max_dump_chars * 2
        if len(result) > limit:
            available = limit - len(_PRUNED_DUMP_MARKER)
            head_len = int(available * 0.65)
            tail_len = available - head_len
            head = result[:head_len].rstrip()
            tail = result[-tail_len:].lstrip() if tail_len > 0 else ""
            result = f"{head}{_PRUNED_DUMP_MARKER}{tail}"

        return result.strip()

    @staticmethod
    def _deduplicate_paragraphs(text: str) -> str:
        paragraphs = text.split("\n\n")
        if len(paragraphs) < 2:
            return text

        seen: set[str] = set()
        kept: list[str] = []
        in_fence = False

        for para in paragraphs:
            fence_count = sum(
                1 for line in para.split("\n") if line.lstrip(" \t").startswith("```")
            )
            starts_in_fence = in_fence
            if fence_count % 2 == 1:
                in_fence = not in_fence

            if starts_in_fence or fence_count > 0 or len(para) < 120:
                kept.append(para)
                continue

            if para in seen:
                continue
            seen.add(para)
            kept.append(para)

        return "\n\n".join(kept)


class TokenCounter:
    """Dual-backend token counter: local HuggingFace ``tokenizer.json`` or ``len // 4``."""

    def __init__(self, tokenizer_path: str = "") -> None:
        self._tokenizer: Any | None = None
        self.backend_name: str = "char_heuristic"
        self.tokenizer_path: str = tokenizer_path

        if tokenizer_path:
            self._load_hf_tokenizer(tokenizer_path)

    def _load_hf_tokenizer(self, tokenizer_path: str) -> None:
        path = Path(tokenizer_path)
        if not path.is_file():
            logger.warning(
                "TOKENIZER_PATH=%r does not exist or is not a file; "
                "falling back to len(text) // 4 heuristic.",
                tokenizer_path,
            )
            return

        try:
            from tokenizers import Tokenizer  # type: ignore[import-untyped]

            self._tokenizer = Tokenizer.from_file(str(path))
            self.backend_name = f"hf_tokenizer:{path.name}"
            logger.info("Loaded HuggingFace tokenizer into RAM from %s", path)
        except Exception:
            logger.exception(
                "Failed to load HuggingFace tokenizer from %s; "
                "falling back to len(text) // 4 heuristic.",
                path,
            )
            self._tokenizer = None
            self.backend_name = "char_heuristic"

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
        return len(text) // 4

    def count_message(self, message: Any) -> int:
        if not isinstance(message, dict):
            return _CHAT_MESSAGE_OVERHEAD_TOKENS + self.count_text(str(message))
        tokens = _CHAT_MESSAGE_OVERHEAD_TOKENS
        if role := message.get("role"):
            tokens += self.count_text(str(role))
        if name := message.get("name"):
            tokens += self.count_text(str(name))

        content = message.get("content")
        if isinstance(content, str):
            tokens += self.count_text(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    tokens += self.count_text(str(part))
                    continue
                part_type = part.get("type", "")
                if part_type == "text" and isinstance(part.get("text"), str):
                    tokens += self.count_text(part["text"])
                elif part_type in {"image_url", "input_audio", "video_url"}:
                    tokens += _IMAGE_PART_ESTIMATE_TOKENS
                else:
                    tokens += self.count_text(json.dumps(part, ensure_ascii=False))

        if reasoning := message.get("reasoning_content"):
            if isinstance(reasoning, str):
                tokens += self.count_text(reasoning)

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            tokens += self.count_text(json.dumps(tool_calls, ensure_ascii=False))

        return tokens

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        if not messages:
            return 0
        return sum(self.count_message(m) for m in messages) + _CHAT_REPLY_PRIMING_TOKENS

    def count_payload(self, payload: dict[str, Any]) -> int:
        total = 0
        if isinstance(payload.get("messages"), list):
            total += self.count_messages(payload["messages"])
        if "prompt" in payload:
            prompt = payload["prompt"]
            if isinstance(prompt, str):
                total += self.count_text(prompt)
            elif isinstance(prompt, list):
                for item in prompt:
                    if isinstance(item, str):
                        total += self.count_text(item)
                    elif isinstance(item, list):
                        # Pre-tokenized integer list
                        total += len(item)
        if isinstance(payload.get("tools"), list) and payload["tools"]:
            total += self.count_text(json.dumps(payload["tools"], ensure_ascii=False))
        return total


@dataclass(frozen=True)
class OptimizationMetrics:
    """Structured per-request optimization metrics."""

    original_tokens: int
    compacted_tokens: int
    max_context_tokens: int
    fill_ratio_before: float
    fill_ratio_after: float
    compaction_tier: CompactionTier
    tokens_saved: int
    pct_saved: float
    pruned: bool
    modified: bool
    fail_open: bool
    overhead_ms: float
    error: str | None = None


@dataclass(frozen=True)
class OptimizationResult:
    """Output of ``ContextOptimizer.optimize``."""

    payload: dict[str, Any]
    metrics: OptimizationMetrics


class ContextOptimizer:
    """Idempotent prompt pruner + KV-cache-friendly watermark context compactor."""

    def __init__(
        self,
        settings: ProxySettings,
        *,
        token_counter: TokenCounter | None = None,
        pruner: TextPruner | None = None,
        custom_pruner_hook: AsyncPrunerHook | None = None,
        custom_summarizer_hook: SummarizerHook | None = None,
    ) -> None:
        self.settings = settings
        self.max_context_tokens: int = settings.max_context_tokens
        self.token_counter = token_counter or TokenCounter(settings.tokenizer_path)
        self.pruner: TextPruner = pruner or DefaultDeterministicPruner(
            max_dump_chars=settings.max_tool_dump_chars
        )
        self.custom_pruner_hook = custom_pruner_hook
        self.custom_summarizer_hook = custom_summarizer_hook

    def update_max_context_tokens(self, detected_tokens: int) -> None:
        """Update active context window (e.g., from Basalt's ``/v1/models`` probe)."""
        if detected_tokens > 0:
            self.max_context_tokens = detected_tokens

    async def optimize(self, payload: dict[str, Any]) -> OptimizationResult:
        """Optimize a chat or text completion payload without blocking the event loop.

        Fails open: if any unexpected error occurs during pruning or compaction,
        logs the full traceback and returns the original unmodified ``payload``.
        """
        started = time.perf_counter()
        original_tokens = 0

        try:
            original_tokens = await asyncio.to_thread(self.token_counter.count_payload, payload)
        except Exception as exc:
            logger.error(
                "Token counting failed; failing open with original payload: %s\n%s",
                exc,
                traceback.format_exc(),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return OptimizationResult(
                payload=payload,
                metrics=OptimizationMetrics(
                    original_tokens=0,
                    compacted_tokens=0,
                    max_context_tokens=self.max_context_tokens,
                    fill_ratio_before=0.0,
                    fill_ratio_after=0.0,
                    compaction_tier="none",
                    tokens_saved=0,
                    pct_saved=0.0,
                    pruned=False,
                    modified=False,
                    fail_open=True,
                    overhead_ms=round(elapsed_ms, 3),
                    error=str(exc),
                ),
            )

        fill_ratio_before = original_tokens / self.max_context_tokens

        # Fast-path: below soft trigger with pruning disabled -> zero copy, leave untouched
        if not self.settings.enable_pruning and fill_ratio_before < self.settings.soft_trigger_ratio:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return OptimizationResult(
                payload=payload,
                metrics=OptimizationMetrics(
                    original_tokens=original_tokens,
                    compacted_tokens=original_tokens,
                    max_context_tokens=self.max_context_tokens,
                    fill_ratio_before=round(fill_ratio_before, 4),
                    fill_ratio_after=round(fill_ratio_before, 4),
                    compaction_tier="none",
                    tokens_saved=0,
                    pct_saved=0.0,
                    pruned=False,
                    modified=False,
                    fail_open=False,
                    overhead_ms=round(elapsed_ms, 3),
                ),
            )

        working: dict[str, Any] | None = None
        pruned_flag = False
        modified = False

        # --- Stage 1: Idempotent Pruning (isolated try/except, off event loop) ---
        if self.settings.enable_pruning:
            try:
                working = await asyncio.to_thread(copy.deepcopy, payload)
                pruned_changed = await self._run_pruning(working)
                pruned_flag = True
                if pruned_changed:
                    modified = True
            except Exception as exc:
                logger.error(
                    "Pruning stage failed; restoring unpruned payload before compaction: %s\n%s",
                    exc,
                    traceback.format_exc(),
                )
                working = None
                pruned_flag = False
                modified = False

        # --- Stage 2: Watermark Hysteresis & Compaction (isolated try/except) ---
        try:
            current_tokens = (
                await asyncio.to_thread(self.token_counter.count_payload, working)
                if (modified and working is not None)
                else original_tokens
            )
            current_ratio = current_tokens / self.max_context_tokens

            if current_ratio < self.settings.soft_trigger_ratio:
                tier: CompactionTier = "none"
            elif current_ratio < self.settings.hard_trigger_ratio:
                tier = "soft"
            else:
                tier = "hard"

            if tier != "none":
                if working is None:
                    working = await asyncio.to_thread(copy.deepcopy, payload)
                target_tokens = self._compute_target_tokens(working, tier)
                compacted_changed = await self._run_compaction(working, tier, target_tokens)
                if compacted_changed:
                    modified = True
                compacted_tokens = await asyncio.to_thread(
                    self.token_counter.count_payload, working
                )
            else:
                compacted_tokens = current_tokens

            fill_ratio_after = compacted_tokens / self.max_context_tokens
            tokens_saved = max(0, original_tokens - compacted_tokens)
            pct_saved = (tokens_saved / original_tokens * 100.0) if original_tokens > 0 else 0.0
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            final_payload = working if (modified and working is not None) else payload
            return OptimizationResult(
                payload=final_payload,
                metrics=OptimizationMetrics(
                    original_tokens=original_tokens,
                    compacted_tokens=compacted_tokens,
                    max_context_tokens=self.max_context_tokens,
                    fill_ratio_before=round(fill_ratio_before, 4),
                    fill_ratio_after=round(fill_ratio_after, 4),
                    compaction_tier=tier,
                    tokens_saved=tokens_saved,
                    pct_saved=round(pct_saved, 2),
                    pruned=pruned_flag,
                    modified=modified,
                    fail_open=False,
                    overhead_ms=round(elapsed_ms, 3),
                ),
            )
        except Exception as exc:
            # Fail-open guarantee: return original unmodified payload
            logger.error(
                "Compaction stage failed; failing open with original unmodified payload: %s\n%s",
                exc,
                traceback.format_exc(),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return OptimizationResult(
                payload=payload,
                metrics=OptimizationMetrics(
                    original_tokens=original_tokens,
                    compacted_tokens=original_tokens,
                    max_context_tokens=self.max_context_tokens,
                    fill_ratio_before=round(fill_ratio_before, 4),
                    fill_ratio_after=round(fill_ratio_before, 4),
                    compaction_tier="none",
                    tokens_saved=0,
                    pct_saved=0.0,
                    pruned=False,
                    modified=False,
                    fail_open=True,
                    overhead_ms=round(elapsed_ms, 3),
                    error=str(exc),
                ),
            )

    def _compute_target_tokens(self, payload: dict[str, Any], tier: CompactionTier) -> int:
        base_target = max(1, int(self.max_context_tokens * self.settings.target_ratio))
        if tier != "hard":
            return base_target

        # On hard trigger, also account for requested generation headroom if provided
        requested_max = payload.get("max_completion_tokens") or payload.get("max_tokens")
        if isinstance(requested_max, int) and requested_max > 0:
            ceiling_with_headroom = self.max_context_tokens - requested_max
            if ceiling_with_headroom > 256:
                return min(base_target, ceiling_with_headroom)
        return base_target

    # ------------------------------------------------------------------
    # Stage 1: Pruning helpers
    # ------------------------------------------------------------------
    async def _run_pruning(self, payload: dict[str, Any]) -> bool:
        """Apply built-in deterministic pruner + optional pluggable hook."""
        changed = await asyncio.to_thread(self._prune_payload_sync, payload)
        if self.custom_pruner_hook is not None:
            hook_changed = await self._apply_custom_pruner_hook(payload)
            changed = changed or hook_changed
        return changed

    def _prune_payload_sync(self, payload: dict[str, Any]) -> bool:
        changed = False
        messages = payload.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "user"))
                # Always preserve system / developer prompts verbatim for KV-cache stability
                if role in {"system", "developer"}:
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    pruned = self.pruner.prune(content, role=role)
                    if pruned != content:
                        msg["content"] = pruned
                        changed = True
                elif isinstance(content, list):
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "text"
                            and isinstance(part.get("text"), str)
                        ):
                            orig_text = part["text"]
                            pruned = self.pruner.prune(orig_text, role=role)
                            if pruned != orig_text:
                                part["text"] = pruned
                                changed = True

        prompt = payload.get("prompt")
        if isinstance(prompt, str):
            pruned = self.pruner.prune(prompt, role="user")
            if pruned != prompt:
                payload["prompt"] = pruned
                changed = True
        elif isinstance(prompt, list):
            for idx, item in enumerate(prompt):
                if isinstance(item, str):
                    pruned = self.pruner.prune(item, role="user")
                    if pruned != item:
                        prompt[idx] = pruned
                        changed = True
        return changed

    async def _apply_custom_pruner_hook(self, payload: dict[str, Any]) -> bool:
        assert self.custom_pruner_hook is not None
        hook = self.custom_pruner_hook
        changed = False

        async def _invoke(text: str, role: str) -> str:
            res = hook(text, role)
            if inspect.isawaitable(res):
                return await res
            return res

        messages = payload.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "user"))
                if role in {"system", "developer"}:
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    pruned = await _invoke(content, role)
                    if pruned != content:
                        msg["content"] = pruned
                        changed = True
                elif isinstance(content, list):
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "text"
                            and isinstance(part.get("text"), str)
                        ):
                            orig_text = part["text"]
                            pruned = await _invoke(orig_text, role)
                            if pruned != orig_text:
                                part["text"] = pruned
                                changed = True

        prompt = payload.get("prompt")
        if isinstance(prompt, str):
            pruned = await _invoke(prompt, "user")
            if pruned != prompt:
                payload["prompt"] = pruned
                changed = True
        elif isinstance(prompt, list):
            for idx, item in enumerate(prompt):
                if isinstance(item, str):
                    pruned = await _invoke(item, "user")
                    if pruned != item:
                        prompt[idx] = pruned
                        changed = True
        return changed

    # ------------------------------------------------------------------
    # Stage 2: Tiered Watermark Compaction
    # ------------------------------------------------------------------
    async def _run_compaction(
        self,
        payload: dict[str, Any],
        tier: CompactionTier,
        target_tokens: int,
    ) -> bool:
        if isinstance(payload.get("messages"), list):
            return await self._compact_chat_payload(payload, tier, target_tokens)
        if "prompt" in payload:
            return await asyncio.to_thread(
                self._compact_completions_payload, payload, target_tokens
            )
        return False

    async def _compact_chat_payload(
        self,
        payload: dict[str, Any],
        tier: CompactionTier,
        target_tokens: int,
    ) -> bool:
        messages: list[dict[str, Any]] = payload["messages"]
        if not messages:
            return False

        # Separate protected leading system/developer messages from conversational turns
        system_prefix, conversation = self._split_system_prefix(messages)
        turns = self._group_into_turns(conversation)

        keep_n = self.settings.keep_recent_turns
        if keep_n <= 0:
            middle_turns = turns
            recent_turns: list[list[dict[str, Any]]] = []
        elif len(turns) <= keep_n:
            # Everything is protected (system + recent turns); nothing eligible to compact
            logger.warning(
                "Compaction tier=%s triggered, but all %d turns are protected by "
                "KEEP_RECENT_TURNS=%d; leaving protected turns intact.",
                tier,
                len(turns),
                keep_n,
            )
            return False
        else:
            middle_turns = turns[:-keep_n]
            recent_turns = turns[-keep_n:]

        if not middle_turns:
            return False

        # Calculate fixed overhead from tools definition + protected system/recent turns
        tools_tokens = 0
        if isinstance(payload.get("tools"), list) and payload["tools"]:
            tools_tokens = await asyncio.to_thread(
                self.token_counter.count_text,
                json.dumps(payload["tools"], ensure_ascii=False),
            )

        protected_tokens = (
            await asyncio.to_thread(
                self.token_counter.count_messages,
                system_prefix + [m for turn in recent_turns for m in turn],
            )
            + tools_tokens
        )
        middle_budget = max(0, target_tokens - protected_tokens)

        if tier == "hard":
            compacted_middle = await asyncio.to_thread(
                self._sliding_window_drop, middle_turns, middle_budget
            )
        else:
            compacted_middle = await self._soft_compact_middle(middle_turns, middle_budget)

        new_messages = system_prefix + compacted_middle + [m for turn in recent_turns for m in turn]
        if new_messages == messages:
            return False

        payload["messages"] = new_messages
        return True

    async def _soft_compact_middle(
        self,
        middle_turns: list[list[dict[str, Any]]],
        middle_budget: int,
    ) -> list[dict[str, Any]]:
        mode = self.settings.compaction_mode

        if mode == CompactionMode.SLIDING_WINDOW:
            return await asyncio.to_thread(
                self._sliding_window_drop, middle_turns, middle_budget
            )

        working_turns = await asyncio.to_thread(copy.deepcopy, middle_turns)

        # Phase 1: Trim stale tool outputs & large verbose dumps in middle turns (oldest first)
        if mode in {CompactionMode.HYBRID, CompactionMode.TRIM_TOOLS}:
            working_turns = await asyncio.to_thread(
                self._trim_stale_tool_outputs, working_turns, middle_budget
            )
            flat = [m for t in working_turns for m in t]
            if await asyncio.to_thread(self._count_raw_messages, flat) <= middle_budget:
                return flat

        # Phase 2: Summarize older middle turns into a compact digest
        if mode in {CompactionMode.HYBRID, CompactionMode.SUMMARIZE}:
            summarized = await self._summarize_older_turns(working_turns, middle_budget)
            if await asyncio.to_thread(self._count_raw_messages, summarized) <= middle_budget:
                return summarized
            # If summary + kept middle still exceeds budget, fall back to sliding window
            return await asyncio.to_thread(
                self._sliding_window_drop, working_turns, middle_budget
            )

        # Phase 3 (TRIM_TOOLS fallback if still over budget): drop oldest middle turns
        return await asyncio.to_thread(
            self._sliding_window_drop, working_turns, middle_budget
        )

    def _trim_stale_tool_outputs(
        self,
        turns: list[list[dict[str, Any]]],
        middle_budget: int,
    ) -> list[list[dict[str, Any]]]:
        current_tokens = self._count_raw_messages([m for t in turns for m in t])
        if current_tokens <= middle_budget:
            return turns

        for turn in turns:
            for msg in turn:
                if current_tokens <= middle_budget:
                    return turns
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", ""))
                content = msg.get("content")
                if role == "tool" and isinstance(content, str) and len(content) > 200:
                    old_tok = self.token_counter.count_message(msg)
                    tool_name = msg.get("name") or msg.get("tool_call_id") or "tool"
                    preview = content[:160].replace("\n", " ").strip()
                    msg["content"] = (
                        f"[Compacted stale tool output ({tool_name}, ~{old_tok} tokens omitted): "
                        f"{preview}...]"
                    )
                    new_tok = self.token_counter.count_message(msg)
                    current_tokens -= max(0, old_tok - new_tok)
                elif role in {"user", "assistant"} and isinstance(content, str) and len(content) > 1500:
                    old_tok = self.token_counter.count_message(msg)
                    head = content[:400].rstrip()
                    tail = content[-200:].lstrip()
                    msg["content"] = (
                        f"{head}\n[... compacted verbose middle turn (~{old_tok} tokens) ...]\n{tail}"
                    )
                    new_tok = self.token_counter.count_message(msg)
                    current_tokens -= max(0, old_tok - new_tok)
        return turns

    async def _summarize_older_turns(
        self,
        turns: list[list[dict[str, Any]]],
        middle_budget: int,
    ) -> list[dict[str, Any]]:
        """Summarize oldest middle turns while keeping newer middle turns intact."""
        if middle_budget <= 32:
            return []

        turn_costs = await asyncio.to_thread(
            lambda: [self._count_raw_messages(t) for t in turns]
        )

        # Keep as many of the *newest* middle turns as fit with room for a summary block
        summary_reserve = min(max(64, middle_budget // 3), 512)
        keep_budget = max(0, middle_budget - summary_reserve)

        kept_suffix: list[list[dict[str, Any]]] = []
        used = 0
        split_idx = len(turns)
        for idx in range(len(turns) - 1, -1, -1):
            cost = turn_costs[idx]
            if used + cost <= keep_budget:
                kept_suffix.append(turns[idx])
                used += cost
                split_idx = idx
            else:
                break
        kept_suffix.reverse()

        to_summarize = turns[:split_idx]
        if not to_summarize:
            return [m for t in kept_suffix for m in t]

        remaining_for_summary = max(32, middle_budget - used)
        flat_to_summarize = [m for t in to_summarize for m in t]

        if self.custom_summarizer_hook is not None:
            raw_summary = self.custom_summarizer_hook(flat_to_summarize, remaining_for_summary)
            summary_text = (
                await raw_summary if inspect.isawaitable(raw_summary) else raw_summary
            )
        else:
            summary_text = await asyncio.to_thread(
                self._extractive_summarize, to_summarize, remaining_for_summary
            )

        summary_msg: dict[str, Any] = {
            "role": "user",
            "content": summary_text,
        }
        # Ensure summary message strictly respects the remaining budget
        if (
            await asyncio.to_thread(self.token_counter.count_message, summary_msg)
            > remaining_for_summary
        ):
            char_cap = max(64, (remaining_for_summary - _CHAT_MESSAGE_OVERHEAD_TOKENS) * 3)
            summary_msg["content"] = summary_text[:char_cap].rstrip() + "..."

        return [summary_msg] + [m for t in kept_suffix for m in t]

    def _extractive_summarize(
        self,
        turns: list[list[dict[str, Any]]],
        token_budget: int,
    ) -> str:
        """Fast, local deterministic extractive digest (zero upstream LLM slot contention)."""
        header = f"[Compacted summary of {len(turns)} earlier conversation turns]"
        lines = [header]
        budget_chars = max(120, (token_budget - _CHAT_MESSAGE_OVERHEAD_TOKENS) * 3)
        current_chars = len(header)

        for turn_idx, turn in enumerate(turns, start=1):
            snippets: list[str] = []
            for msg in turn:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "msg"))
                text = self._extract_plain_text(msg).strip()
                if not text:
                    raw_tool_calls = msg.get("tool_calls")
                    if isinstance(raw_tool_calls, list) and raw_tool_calls:
                        names: list[str] = []
                        for tc in raw_tool_calls:
                            if not isinstance(tc, dict):
                                continue
                            fn = tc.get("function")
                            fn_name = fn.get("name") if isinstance(fn, dict) else None
                            names.append(str(fn_name) if fn_name else "tool")
                        if names:
                            snippets.append(f"{role}: called {', '.join(names)}")
                    continue
                bounded = text[:1024]
                first_sentence = _SENTENCE_SPLIT_RE.split(bounded, maxsplit=1)[0]
                compact_piece = " ".join(first_sentence.split())[:140]
                snippets.append(f"{role}: {compact_piece}")

            if not snippets:
                continue
            bullet = f"- Turn {turn_idx}: " + " | ".join(snippets[:2])
            if current_chars + len(bullet) + 1 > budget_chars:
                omitted = len(turns) - turn_idx + 1
                lines.append(f"- [... {omitted} additional earlier turns omitted ...]")
                break
            lines.append(bullet)
            current_chars += len(bullet) + 1

        return "\n".join(lines)

    def _sliding_window_drop(
        self,
        middle_turns: list[list[dict[str, Any]]],
        middle_budget: int,
    ) -> list[dict[str, Any]]:
        """Drop oldest middle turns until remaining middle turns fit ``middle_budget``."""
        if middle_budget <= 0:
            return []

        kept_reversed: list[list[dict[str, Any]]] = []
        used = 0
        for turn in reversed(middle_turns):
            cost = self._count_raw_messages(turn)
            if used + cost <= middle_budget:
                kept_reversed.append(turn)
                used += cost
            else:
                break

        kept = list(reversed(kept_reversed))
        dropped_count = len(middle_turns) - len(kept)
        result = [m for t in kept for m in t]

        if dropped_count > 0:
            notice = {
                "role": "user",
                "content": f"[... {dropped_count} older conversation turns dropped to fit context budget ...]",
            }
            notice_cost = self.token_counter.count_message(notice)
            if used + notice_cost <= middle_budget:
                result.insert(0, notice)

        return result

    def _compact_completions_payload(self, payload: dict[str, Any], target_tokens: int) -> bool:
        """Compact raw ``/v1/completions`` string or string-list prompt down to ``target_tokens``."""
        prompt = payload.get("prompt")
        marker = "\n[... middle context compacted ...]\n"
        changed = False

        def _shrink_str(text: str, budget_tokens: int) -> str:
            if self.token_counter.count_text(text) <= budget_tokens:
                return text
            # Estimate chars-per-token from actual ratio on this text
            actual_tokens = max(1, self.token_counter.count_text(text))
            chars_per_token = max(1.0, len(text) / actual_tokens)
            target_chars = max(len(marker) + 32, int(budget_tokens * chars_per_token * 0.95))
            if target_chars >= len(text):
                return text
            available = max(32, target_chars - len(marker))
            head_len = int(available * 0.25)
            tail_len = available - head_len
            candidate = text[:head_len].rstrip() + marker + text[-tail_len:].lstrip()
            # Guard loop in case exact HF tokenizer density differs from average
            while self.token_counter.count_text(candidate) > budget_tokens and available > 64:
                available = int(available * 0.85)
                head_len = int(available * 0.25)
                tail_len = available - head_len
                candidate = text[:head_len].rstrip() + marker + text[-tail_len:].lstrip()
            return candidate

        if isinstance(prompt, str):
            shrunk = _shrink_str(prompt, target_tokens)
            if shrunk != prompt:
                payload["prompt"] = shrunk
                changed = True
        elif isinstance(prompt, list):
            str_indices = [i for i, item in enumerate(prompt) if isinstance(item, str)]
            if str_indices:
                per_item_budget = max(32, target_tokens // len(str_indices))
                for idx in str_indices:
                    orig = prompt[idx]
                    shrunk = _shrink_str(orig, per_item_budget)
                    if shrunk != orig:
                        prompt[idx] = shrunk
                        changed = True
        return changed

    # ------------------------------------------------------------------
    # Message / Turn structural utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _split_system_prefix(
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract leading system/developer messages so they are always preserved."""
        prefix: list[dict[str, Any]] = []
        idx = 0
        while idx < len(messages):
            msg = messages[idx]
            if isinstance(msg, dict) and msg.get("role") in {"system", "developer"}:
                prefix.append(msg)
                idx += 1
            else:
                break
        return prefix, messages[idx:]

    @staticmethod
    def _group_into_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group non-system messages into atomic turns without splitting tool-call pairs.

        - Pairs ``user`` + plain ``assistant`` replies as a conversational turn.
        - Keeps ``assistant(tool_calls)`` + all immediately following ``role == "tool"``
          messages together as an atomic turn so chat templates never see orphaned
          tool results.
        """
        turns: list[list[dict[str, Any]]] = []
        idx = 0
        n = len(messages)

        while idx < n:
            msg = messages[idx]
            role = msg.get("role") if isinstance(msg, dict) else None

            if role == "user":
                # Pair user with an immediately following plain assistant reply (no tool_calls)
                if (
                    idx + 1 < n
                    and isinstance(messages[idx + 1], dict)
                    and messages[idx + 1].get("role") == "assistant"
                    and not messages[idx + 1].get("tool_calls")
                ):
                    turns.append([msg, messages[idx + 1]])
                    idx += 2
                else:
                    turns.append([msg])
                    idx += 1
            elif role == "assistant" and isinstance(msg, dict) and msg.get("tool_calls"):
                bundle = [msg]
                idx += 1
                while (
                    idx < n
                    and isinstance(messages[idx], dict)
                    and messages[idx].get("role") == "tool"
                ):
                    bundle.append(messages[idx])
                    idx += 1
                turns.append(bundle)
            else:
                turns.append([msg])
                idx += 1

        return turns

    def _count_raw_messages(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.token_counter.count_message(m) for m in messages)

    @staticmethod
    def _extract_plain_text(message: dict[str, Any]) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                p["text"]
                for p in content
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
            ]
            return " ".join(parts)
        return ""
