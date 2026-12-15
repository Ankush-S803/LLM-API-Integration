"""FastAPI backend: POST /api/chat plus a small web UI served from /static."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .chat import ChatService
from .config import ConfigError, Settings
from .llm import LLMError, build_client
from .memory import ContextManager, Conversation, ConversationStore
from .prompts import SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("chatbot")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_MESSAGE_CHARS = 4000


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    conversation_id: str | None = Field(default=None, max_length=64)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be empty")
        return value.strip()


def build_service(settings: Settings) -> ChatService:
    llm = build_client(settings)
    context = ContextManager(
        llm,
        SYSTEM_PROMPT,
        strategy=settings.context_strategy,
        max_history_messages=settings.max_history_messages,
        max_context_tokens=settings.max_context_tokens,
    )
    return ChatService(llm, ConversationStore(), context, max_retries=settings.max_retries)


def context_info(service: ChatService, conv: Conversation) -> dict:
    return {
        "strategy": service.context.strategy,
        "window_size": service.context.max_history_messages,
        "messages_in_window": len(conv.messages),
        "total_messages": conv.total_messages,
        "summarized_messages": conv.summarized_count,
        "dropped_messages": conv.dropped_count,
        "summary": conv.summary,
    }


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(service: ChatService | None = None) -> FastAPI:
    app = FastAPI(title="Byte — LLM chatbot")
    config_error: str | None = None

    if service is None:
        try:
            settings = Settings.from_env()
            service = build_service(settings)
            logger.info(
                "Provider=%s, strategy=%s, window=%d messages",
                settings.provider,
                settings.context_strategy,
                settings.max_history_messages,
            )
        except ConfigError as exc:
            config_error = str(exc)
            logger.error("Configuration error: %s", exc)

    app.state.service = service

    def get_service() -> ChatService:
        if app.state.service is None:
            raise HTTPException(status_code=500, detail=f"Server is not configured: {config_error}")
        return app.state.service

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return error_response(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        field = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"Invalid {field}: {first.get('msg', 'bad input')}" if field else "Invalid request"
        return error_response(422, "validation_error", message)

    @app.exception_handler(LLMError)
    async def llm_error(_: Request, exc: LLMError):
        return error_response(exc.status_code, exc.kind, exc.user_message)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return error_response(500, "internal_error", "Something went wrong on the server. Please try again.")

    @app.get("/api/health")
    def health():
        return {"status": "ok" if app.state.service else "misconfigured", "detail": config_error}

    @app.post("/api/chat")
    def chat(body: ChatRequest):
        svc = get_service()
        result = svc.send(body.conversation_id, body.message)
        return {
            "conversation_id": result.conversation.id,
            "reply": result.reply,
            "context": context_info(svc, result.conversation),
        }

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: str):
        svc = get_service()
        conv = svc.store.get(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {
            "conversation_id": conv.id,
            "messages": [{"role": m.role, "content": m.content} for m in conv.transcript],
            "context": context_info(svc, conv),
        }

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str):
        get_service().store.delete(conversation_id)
        return {"deleted": True}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
