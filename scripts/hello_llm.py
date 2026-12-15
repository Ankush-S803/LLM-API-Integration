"""Step 2 of the guide: send one message and print the reply to confirm the API key works.

    python scripts/hello_llm.py "Say hello in one sentence."
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError, Settings  # noqa: E402
from app.llm import LLMError, Message, build_client  # noqa: E402


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 1
    client = build_client(settings)
    try:
        reply = client.generate("You are a helpful assistant.", [Message("user", prompt)])
    except LLMError as exc:
        print(f"API call failed ({exc.kind}): {exc.user_message}\nDetails: {exc.detail}")
        return 1
    print(f"[{settings.provider}] {reply}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
