from __future__ import annotations

from app.llm import LLMError, Message


class FakeLLM:
    """Records every call and replies from a script (strings or LLMError instances)."""

    def __init__(self, replies=None, summary_reply="SUMMARY"):
        self.replies = list(replies or [])
        self.summary_reply = summary_reply
        self.calls: list[tuple[str, list[Message]]] = []
        self.summary_calls: list[str] = []

    def generate(self, system_prompt: str, messages: list[Message]) -> str:
        if system_prompt.startswith("You write accurate, compact conversation summaries"):
            self.summary_calls.append(messages[0].content)
            if isinstance(self.summary_reply, Exception):
                raise self.summary_reply
            return self.summary_reply
        self.calls.append((system_prompt, [Message(m.role, m.content) for m in messages]))
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return f"echo: {messages[-1].content}"


def timeout_error() -> LLMError:
    return LLMError("timeout", "simulated")
