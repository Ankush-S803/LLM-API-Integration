# Byte: an LLM chatbot with real conversation memory

Byte is a programming-tutor chatbot backed by a real LLM API. **Google Gemini** is the default (it has a free tier). **OpenAI** works too: change one setting.
It holds real multi-turn conversations, and its context window management keeps every request small no matter how long the chat gets.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)

## Features

| Requirement | How it's met |
|---|---|
| Backend endpoint that calls an LLM | `POST /api/chat` (FastAPI). Uses the official `google-genai` or `openai` SDK |
| Multi-turn history per conversation | Each conversation has its own ID and message history. The history is sent with every request |
| Context window management | **Running summary**: older messages are summarised by the LLM and the summary is put in front of each request. Also supports **truncation** to the last N messages, plus a **token budget** as a safety net |
| System prompt with a defined role | "Byte", a patient programming tutor, with a defined style and constraints. See [`app/prompts.py`](app/prompts.py) |
| Error handling | Timeouts, network failures, rate limits, auth errors, blocked or empty replies → automatic retries with backoff → a clear message in the UI with a **Retry** button |
| API keys in env vars | Keys are read from the environment or a git-ignored `.env`. Only `.env.example` (with no values) is committed |
| Usable interface | Web chat UI at `http://localhost:8000` and a terminal CLI (`python cli.py`) |

## Quick start

### 1. Get an API key

* **Gemini (recommended, free):** https://aistudio.google.com/apikey
* or **OpenAI:** https://platform.openai.com/api-keys

### 2. Install

```bash
git clone https://github.com/Ankush-S803/LLM-API-Integration.git
cd LLM-API-Integration
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure the key (never hard-code it)

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and set `GEMINI_API_KEY=...`. To use OpenAI instead, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`.
`.env` is listed in `.gitignore`, so git never commits it.

### 4. Check the API connection (one message)

```bash
python scripts/hello_llm.py "Say hello in one sentence."
```

### 5. Run the chatbot

Web UI:

```bash
uvicorn app.main:app --reload
```

Then open http://localhost:8000.

Or in the terminal:

```bash
python cli.py
```

CLI commands: `/memory` shows what the bot currently remembers, `/reset` starts a new conversation, and `/quit` exits.

## How the context window management works

```
            ┌──────────────── sent to the LLM on every request ────────────────┐
            │                                                                  │
 history:   [ m1 m2 m3 m4 m5 m6 ]  [ m7 m8 m9 m10 m11 m12 m13 m14 m15 m16 + new ]
              └──── folded into ───┘   └─── last MAX_HISTORY_MESSAGES, verbatim ───┘
              running summary  ──────►  appended to the system prompt
```

1. Each conversation keeps a list of its **recent messages** and a **running summary**.
2. When the list grows past `MAX_HISTORY_MESSAGES` (default 10), the oldest messages are sent to the LLM with a summarisation prompt. The LLM merges them into the existing summary, keeping durable facts such as the user's name, language, project and decisions. Those messages are then removed from the window.
3. Every request sends: **system prompt + "Summary of the earlier part of this conversation" + the recent messages**. The bot can still recall something from 30 messages ago, while each request stays small.
4. **Fallback:** if the summarisation call fails, the app falls back to plain **truncation**, so the chat never breaks because of memory management.
5. **Token budget:** `MAX_CONTEXT_TOKENS` is a final guard. If a few huge messages would exceed it, the oldest messages in the window are trimmed (the estimate is about 4 characters per token).
6. The window always starts on a user turn, so the user/assistant roles stay well-formed for the API.

Set `CONTEXT_STRATEGY=truncate` to use only the simpler "last N messages" strategy.

In the web UI, open the **Memory** panel under the chat to watch this happen. It shows how many messages are kept verbatim, how many were summarised, and the current summary text.

## Error handling

| Failure | What the user sees | HTTP | Retried? |
|---|---|---|---|
| API timeout | "The AI took too long to respond. Please try again." | 504 | yes |
| Network down | "Couldn't reach the AI service…" | 503 | yes |
| Rate limit (429) | "…too many requests right now. Please wait a moment…" | 429 | yes |
| Provider 5xx | "The AI service had a temporary problem…" | 502 | yes |
| Empty / invalid response | "The AI returned an empty response…" | 502 | yes |
| Model name not found (404) | "The AI model configured on the server doesn't exist…" | 500 | no |
| Bad / missing API key | "The server's AI API key is missing or invalid…" | 500 | no |
| Safety-blocked prompt | "The AI declined to answer that message…" | 422 | no |
| Empty or >4000-char message | "Invalid message: …" | 422 | no |
| Any other server bug | Generic message (internal details are logged, not leaked) | 500 | no |

Transient errors are retried with exponential backoff (`MAX_RETRIES`, default 2). If a turn still fails, the user's message is **rolled back** from history, so retrying doesn't duplicate it. The frontend also handles the server being unreachable, a browser-side timeout, and non-JSON responses. Each of these shows an error bubble with a Retry button instead of a broken page.

## API

**`POST /api/chat`**

```json
// request
{ "message": "What's my name?", "conversation_id": "optional-id-from-previous-reply" }

// response
{
  "conversation_id": "3f2a…",
  "reply": "You told me your name is Sam!",
  "context": {
    "strategy": "summarize", "window_size": 10, "messages_in_window": 6,
    "total_messages": 18, "summarized_messages": 12, "dropped_messages": 0,
    "summary": "- The user is Sam, learning Python…"
  }
}

// error
{ "error": { "code": "timeout", "message": "The AI took too long to respond. Please try again." } }
```

Other endpoints:

* `GET /api/conversations/{id}` returns the full transcript and the memory state.
* `DELETE /api/conversations/{id}` deletes a conversation.
* `GET /api/health` reports whether the server is configured.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | none / `gemini-3.5-flash-lite` | Gemini settings |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | none / `gpt-4o-mini` | OpenAI settings |
| `CONTEXT_STRATEGY` | `summarize` | `summarize` or `truncate` |
| `MAX_HISTORY_MESSAGES` | `10` | Recent messages sent verbatim |
| `MAX_CONTEXT_TOKENS` | `6000` | Estimated token budget per request |
| `REQUEST_TIMEOUT_SECONDS` | `30` | Per-call timeout |
| `MAX_RETRIES` | `2` | Retries for transient failures |

## Project structure

```
app/
  config.py    settings from environment variables, with clear errors for missing keys
  prompts.py   Byte's system prompt + the summarisation prompt
  llm.py       Gemini & OpenAI clients behind one interface; maps SDK errors to friendly LLMErrors
  memory.py    conversation store + ContextManager (summarise / truncate / token budget)
  chat.py      ChatService: history, compaction, retries with backoff, rollback on failure
  main.py      FastAPI app: /api/chat, conversation endpoints, error handlers, serves the UI
static/        web UI (plain HTML/CSS/JS, no build step)
cli.py         terminal chat
scripts/hello_llm.py   one-message connection check
tests/         pytest suite (uses a fake LLM, so no key or network needed)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake LLM, so they need no API key and no network. They cover:

* multi-turn history and per-conversation isolation
* truncation, running summaries and the summary → truncation fallback
* the token budget
* retries, rollback on failure, and mapping of real SDK errors (Gemini & OpenAI)
* API error responses and input validation

## Try it: a conversation to verify memory

1. "Hi! My name is Sam and I'm building a to-do app in Python."
2. "What data structure should I use to store the tasks?"
3. "How would I save them to a file?"
4. "Can you show me how to mark a task as done?"
5. "Remind me: what's my name, and what am I building?" → Byte should say Sam and the Python to-do app.

To see summarisation kick in quickly, set `MAX_HISTORY_MESSAGES=4`, chat for 5+ turns, then ask about something from the first message. The **Memory** panel shows the summary that carried it.

## Troubleshooting

**"model … is no longer available" / 404 NOT_FOUND:** Google and OpenAI retire model names over time. Set `GEMINI_MODEL` (or `OPENAI_MODEL`) in `.env` to a current model, such as the one the error message suggests, and restart the server.

## Security notes

* API keys come only from environment variables or `.env`. `.env` is git-ignored and `.env.example` holds no values.
* If a key is ever committed by mistake, **revoke it immediately** in the provider's dashboard. Deleting the commit is not enough.
* Conversations are kept in memory and cleared when the server restarts. This is fine for a demo; a real deployment would use a database.
