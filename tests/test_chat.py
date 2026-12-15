from app.chat import ChatService
from app.llm import LLMError
from app.memory import ContextManager, ConversationStore
from app.prompts import SUMMARY_SECTION_HEADER, SYSTEM_PROMPT

import pytest

from .fakes import FakeLLM, timeout_error


def make_service(llm, strategy="summarize", window=6, max_tokens=6000, retries=2):
    context = ContextManager(llm, SYSTEM_PROMPT, strategy, window, max_tokens)
    return ChatService(llm, ConversationStore(), context, max_retries=retries, sleep=lambda _: None)


def test_system_prompt_defines_persona():
    llm = FakeLLM()
    make_service(llm).send(None, "hi")
    system_prompt, _ = llm.calls[0]
    assert "You are Byte" in system_prompt


def test_multi_turn_history_is_sent_with_each_request():
    llm = FakeLLM(["Nice to meet you, Sam!", "Python is great.", "Your name is Sam."])
    service = make_service(llm)
    cid = service.send(None, "My name is Sam.").conversation.id
    service.send(cid, "I'm learning Python.")
    service.send(cid, "What's my name?")

    _, sent = llm.calls[-1]
    assert [m.role for m in sent] == ["user", "assistant", "user", "assistant", "user"]
    assert sent[0].content == "My name is Sam."
    assert sent[-1].content == "What's my name?"


def test_conversations_are_isolated():
    llm = FakeLLM()
    service = make_service(llm)
    a = service.send(None, "I am Alice").conversation.id
    b = service.send(None, "I am Bob").conversation.id
    service.send(a, "who am I?")
    _, sent = llm.calls[-1]
    assert a != b
    assert all("Bob" not in m.content for m in sent)


def test_truncate_strategy_keeps_last_n_messages():
    llm = FakeLLM()
    service = make_service(llm, strategy="truncate", window=4)
    cid = None
    for i in range(6):
        cid = service.send(cid, f"msg {i}").conversation.id

    _, sent = llm.calls[-1]
    assert len(sent) <= 4
    assert sent[0].role == "user"
    assert sent[-1].content == "msg 5"
    assert llm.summary_calls == []
    conv = service.store.get(cid)
    assert conv.dropped_count > 0
    assert conv.total_messages == 12


def test_summarize_strategy_folds_old_messages_into_running_summary():
    llm = FakeLLM(summary_reply="- User's name is Sam\n- Learning Python")
    service = make_service(llm, strategy="summarize", window=4)
    cid = service.send(None, "My name is Sam").conversation.id
    for i in range(4):
        service.send(cid, f"question {i}")

    conv = service.store.get(cid)
    assert conv.summarized_count > 0
    assert len(conv.messages) <= 5  # window + the new reply
    assert "My name is Sam" in llm.summary_calls[0]  # oldest message went into the summary

    system_prompt, sent = llm.calls[-1]
    assert SUMMARY_SECTION_HEADER in system_prompt
    assert "User's name is Sam" in system_prompt
    assert len(sent) <= 4
    assert sent[0].role == "user"


def test_running_summary_includes_previous_summary():
    llm = FakeLLM(summary_reply="SUMMARY-V1")
    service = make_service(llm, window=2)
    cid = service.send(None, "one").conversation.id
    service.send(cid, "two")
    llm.summary_reply = "SUMMARY-V2"
    service.send(cid, "three")
    assert "SUMMARY-V1" in llm.summary_calls[-1]
    assert service.store.get(cid).summary == "SUMMARY-V2"


def test_summary_failure_falls_back_to_truncation():
    llm = FakeLLM(summary_reply=LLMError("server", "down"))
    service = make_service(llm, window=2)
    cid = service.send(None, "one").conversation.id
    result = service.send(cid, "two")  # must still succeed
    assert result.reply == "echo: two"
    conv = service.store.get(cid)
    assert conv.dropped_count > 0 and conv.summary == ""


def test_token_budget_trims_oldest_messages():
    llm = FakeLLM()
    big = "x" * 2000  # ~500 tokens each
    service = make_service(llm, window=20, max_tokens=len(SYSTEM_PROMPT) // 4 + 1200)
    cid = None
    for _ in range(4):
        cid = service.send(cid, big).conversation.id
    _, sent = llm.calls[-1]
    assert len(sent) < 7
    assert sent[0].role == "user"


def test_retries_transient_errors_then_succeeds():
    llm = FakeLLM([timeout_error(), LLMError("rate_limit"), "finally"])
    result = make_service(llm, retries=2).send(None, "hi")
    assert result.reply == "finally"
    assert len(llm.calls) == 3


def test_failure_raises_friendly_error_and_rolls_back_history():
    llm = FakeLLM([timeout_error()] * 3)
    service = make_service(llm, retries=2)
    conv = service.store.get_or_create(None)
    with pytest.raises(LLMError) as info:
        service.send(conv.id, "hello?")
    assert "took too long" in info.value.user_message
    assert conv.messages == []  # unanswered message not left behind


def test_non_retryable_errors_are_not_retried():
    llm = FakeLLM([LLMError("auth")])
    with pytest.raises(LLMError):
        make_service(llm).send(None, "hi")
    assert len(llm.calls) == 1
