from fastapi.testclient import TestClient

from app.chat import ChatService
from app.llm import LLMError
from app.main import create_app
from app.memory import ContextManager, ConversationStore
from app.prompts import SYSTEM_PROMPT

from .fakes import FakeLLM


def client_with(llm, window=10):
    context = ContextManager(llm, SYSTEM_PROMPT, "summarize", window, 6000)
    service = ChatService(llm, ConversationStore(), context, max_retries=1, sleep=lambda _: None)
    return TestClient(create_app(service), raise_server_exceptions=False)


def test_chat_round_trip_and_history():
    client = client_with(FakeLLM(["Hi Sam!", "You said your name is Sam."]))
    first = client.post("/api/chat", json={"message": "I'm Sam"}).json()
    cid = first["conversation_id"]
    assert first["reply"] == "Hi Sam!"

    second = client.post("/api/chat", json={"message": "Who am I?", "conversation_id": cid}).json()
    assert second["conversation_id"] == cid
    assert second["context"]["messages_in_window"] == 4

    history = client.get(f"/api/conversations/{cid}").json()
    assert [m["content"] for m in history["messages"]] == [
        "I'm Sam",
        "Hi Sam!",
        "Who am I?",
        "You said your name is Sam.",
    ]


def test_llm_failure_returns_clear_json_error():
    client = client_with(FakeLLM([LLMError("timeout")] * 2))
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 504
    body = res.json()
    assert body["error"]["code"] == "timeout"
    assert "try again" in body["error"]["message"].lower()


def test_unexpected_exception_returns_generic_error():
    class Broken:
        def generate(self, *_):
            raise ZeroDivisionError("boom")

    client = client_with(Broken())
    res = client.post("/api/chat", json={"message": "hello"})
    assert res.status_code == 500
    assert res.json()["error"]["code"] == "internal_error"
    assert "boom" not in res.text  # internals are not leaked


def test_validation_errors():
    client = client_with(FakeLLM())
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 5000}).status_code == 422
    assert client.post("/api/chat", json={}).json()["error"]["code"] == "validation_error"


def test_unknown_conversation_404_and_delete():
    client = client_with(FakeLLM())
    assert client.get("/api/conversations/doesnotexist").status_code == 404
    cid = client.post("/api/chat", json={"message": "hi"}).json()["conversation_id"]
    assert client.delete(f"/api/conversations/{cid}").status_code == 200
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_frontend_is_served():
    client = client_with(FakeLLM())
    assert "Byte" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_full_transcript_survives_context_compaction():
    client = client_with(FakeLLM(), window=2)
    cid = None
    for i in range(4):
        cid = client.post("/api/chat", json={"message": f"m{i}", "conversation_id": cid}).json()["conversation_id"]
    data = client.get(f"/api/conversations/{cid}").json()
    assert len(data["messages"]) == 8  # UI shows everything...
    assert data["context"]["messages_in_window"] <= 2 + 1  # ...while the model only gets the window
