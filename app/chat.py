"""Chat service: ties together history, context management, retries and the LLM."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

from .llm import LLMClient, LLMError, Message
from .memory import ContextManager, Conversation, ConversationStore

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    conversation: Conversation
    reply: str


class ChatService:
    def __init__(
        self,
        llm: LLMClient,
        store: ConversationStore,
        context: ContextManager,
        max_retries: int = 2,
        retry_base_delay: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.llm = llm
        self.store = store
        self.context = context
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._sleep = sleep

    def send(self, conversation_id: str | None, text: str) -> ChatResult:
        conv = self.store.get_or_create(conversation_id)
        with conv.lock:  # one request at a time per conversation keeps history ordered
            conv.messages.append(Message("user", text))
            try:
                self.context.compact(conv)
                system_prompt = self.context.system_prompt_for(conv)
                window = self.context.window_for(system_prompt, conv.messages)
                reply = self._generate_with_retry(system_prompt, window)
            except LLMError:
                # Roll back so a failed turn doesn't leave an unanswered message in history
                # (and a retry from the UI doesn't send the same text twice).
                if conv.messages and conv.messages[-1].role == "user" and conv.messages[-1].content == text:
                    conv.messages.pop()
                raise
            conv.messages.append(Message("assistant", reply))
            conv.transcript += [Message("user", text), Message("assistant", reply)]
            conv.updated_at = time.time()
            return ChatResult(conversation=conv, reply=reply)

    def _generate_with_retry(self, system_prompt: str, messages: list[Message]) -> str:
        attempt = 0
        while True:
            try:
                return self.llm.generate(system_prompt, messages)
            except LLMError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    logger.error("LLM call failed after %d attempt(s): %s", attempt + 1, exc)
                    raise
                delay = self.retry_base_delay * (2**attempt)
                logger.warning("LLM call failed (%s); retrying in %.1fs", exc.kind, delay)
                self._sleep(delay)
                attempt += 1
