"""Terminal chat with Byte. Uses the same ChatService as the web backend.

    python cli.py

Commands: /memory (show what the bot remembers), /reset (new conversation), /quit
"""

from __future__ import annotations

import logging
import sys

from app.config import ConfigError, Settings
from app.llm import LLMError
from app.main import build_service


def main() -> int:
    logging.getLogger().setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1

    service = build_service(settings)
    conversation_id: str | None = None
    print(f"Byte (provider: {settings.provider}, context: {settings.context_strategy})")
    print("Type /memory, /reset or /quit.\n")

    while True:
        try:
            text = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text in {"/quit", "/exit"}:
            return 0
        if text == "/reset":
            if conversation_id:
                service.store.delete(conversation_id)
            conversation_id = None
            print("(started a new conversation)\n")
            continue
        if text == "/memory":
            conv = service.store.get(conversation_id) if conversation_id else None
            if not conv:
                print("(nothing yet)\n")
                continue
            print(
                f"(window: {len(conv.messages)}/{service.context.max_history_messages} messages, "
                f"summarised: {conv.summarized_count}, dropped: {conv.dropped_count})"
            )
            print(f"summary: {conv.summary or '(none yet)'}\n")
            continue
        if len(text) > 4000:
            print("(message too long — please keep it under 4000 characters)\n")
            continue

        try:
            result = service.send(conversation_id, text)
        except LLMError as exc:
            print(f"[error] {exc.user_message}\n")
            continue
        conversation_id = result.conversation.id
        print(f"byte > {result.reply}\n")


if __name__ == "__main__":
    sys.exit(main())
