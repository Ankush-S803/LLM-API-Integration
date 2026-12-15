"""Conversation storage and context window management.

Strategy (configurable with CONTEXT_STRATEGY):

* ``truncate``  - keep only the last ``max_history_messages`` messages.
* ``summarize`` - when the history grows past ``max_history_messages``, the oldest
  messages are folded into a running summary by the LLM. The summary is prepended
  to the system prompt on every request, so the bot still "remembers" early facts
  while each request stays small. If summarisation fails, we fall back to
  truncation so the chat keeps working.

On top of either strategy a token budget (``max_context_tokens``) is enforced as a
safety net, so a few very long messages can't blow past the model's window.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from .llm import LLMClient, LLMError, Message
from .prompts import SUMMARIZE_PROMPT, SUMMARY_SECTION_HEADER

logger = logging.getLogger(__name__)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def estimate_tokens(text: str) -> int:
    """Cheap, provider-neutral estimate (~4 characters per token for English)."""
    return len(text) // 4 + 1


@dataclass
class Conversation:
    id: str
    messages: list[Message] = field(default_factory=list)  # recent messages, sent verbatim
    transcript: list[Message] = field(default_factory=list)  # full history, for display only
    summary: str = ""  # running summary of everything older than `messages`
    summarized_count: int = 0  # how many messages have been folded into the summary
    dropped_count: int = 0  # how many were discarded by plain truncation
    updated_at: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_messages(self) -> int:
        return len(self.messages) + self.summarized_count + self.dropped_count


class ConversationStore:
    """Thread-safe in-memory store. Evicts the least recently used conversation."""

    def __init__(self, max_conversations: int = 1000):
        self._items: OrderedDict[str, Conversation] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_conversations

    @staticmethod
    def is_valid_id(conversation_id: str) -> bool:
        return bool(_ID_PATTERN.match(conversation_id))

    def get(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            conv = self._items.get(conversation_id)
            if conv:
                self._items.move_to_end(conversation_id)
            return conv

    def get_or_create(self, conversation_id: str | None) -> Conversation:
        with self._lock:
            if conversation_id and conversation_id in self._items:
                self._items.move_to_end(conversation_id)
                return self._items[conversation_id]
            if not conversation_id or not self.is_valid_id(conversation_id):
                conversation_id = uuid.uuid4().hex
            conv = Conversation(id=conversation_id)
            self._items[conversation_id] = conv
            while len(self._items) > self._max:
                self._items.popitem(last=False)
            return conv

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            return self._items.pop(conversation_id, None) is not None


class ContextManager:
    def __init__(
        self,
        llm: LLMClient,
        base_system_prompt: str,
        strategy: str = "summarize",
        max_history_messages: int = 10,
        max_context_tokens: int = 6000,
    ):
        self.llm = llm
        self.base_system_prompt = base_system_prompt
        self.strategy = strategy
        self.max_history_messages = max_history_messages
        self.max_context_tokens = max_context_tokens

    # -- public API ---------------------------------------------------------

    def compact(self, conv: Conversation) -> None:
        """Shrink `conv.messages` to the window size, summarising or dropping the overflow."""
        if len(conv.messages) <= self.max_history_messages:
            return

        split = len(conv.messages) - self.max_history_messages
        # Keep the window starting on a user turn so roles stay well-formed.
        while split < len(conv.messages) - 1 and conv.messages[split].role != "user":
            split += 1
        overflow, recent = conv.messages[:split], conv.messages[split:]

        if self.strategy == "summarize":
            try:
                conv.summary = self._summarize(conv.summary, overflow)
                conv.summarized_count += len(overflow)
                conv.messages = recent
                logger.info("Conversation %s: summarised %d messages", conv.id, len(overflow))
                return
            except LLMError as exc:
                logger.warning(
                    "Conversation %s: summarisation failed (%s); falling back to truncation",
                    conv.id,
                    exc,
                )

        conv.dropped_count += len(overflow)
        conv.messages = recent
        logger.info("Conversation %s: truncated %d old messages", conv.id, len(overflow))

    def system_prompt_for(self, conv: Conversation) -> str:
        if not conv.summary:
            return self.base_system_prompt
        return f"{self.base_system_prompt}\n\n{SUMMARY_SECTION_HEADER}\n{conv.summary}"

    def window_for(self, system_prompt: str, messages: list[Message]) -> list[Message]:
        """Return the newest messages that fit the token budget (always keeps the last one)."""
        budget = self.max_context_tokens - estimate_tokens(system_prompt)
        window = list(messages)
        while len(window) > 1 and sum(estimate_tokens(m.content) for m in window) > budget:
            window.pop(0)
            while len(window) > 1 and window[0].role != "user":
                window.pop(0)
        return window

    # -- internals ----------------------------------------------------------

    def _summarize(self, existing_summary: str, messages: list[Message]) -> str:
        transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
        prompt = SUMMARIZE_PROMPT.format(
            existing_summary=existing_summary or "(none yet)", transcript=transcript
        )
        return self.llm.generate(
            "You write accurate, compact conversation summaries.",
            [Message("user", prompt)],
        )
