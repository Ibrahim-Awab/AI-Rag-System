"""Phases 11–12 — chat endpoints, conversations, citations, isolation, retry."""

import pytest

from app.core.exceptions import LLMRateLimitError, VectorStoreError
from app.services import vector_store_service
from app.services.generation_service import NOT_FOUND_ANSWER
from tests.sample_files import make_txt

HR = """Annual Leave

Employees are entitled to 25 days of paid annual leave per calendar year. Unused days, up to five, may be carried over.

Sick Leave

A doctor's note is required after three consecutive days of sick leave."""

IT = """Passwords

Passwords must be at least 14 characters long. Reset a forgotten password on the IT self-service portal."""


def upload(client, name: str, text: str) -> str:
    return client.post("/api/documents/upload", files={"file": (name, make_txt(text))}).json()["id"]


def ask(client, question: str, **kwargs):
    return client.post("/api/chat", json={"question": question, **kwargs})


@pytest.fixture
def docs(client):
    return {"hr": upload(client, "hr_policy.txt", HR), "it": upload(client, "it_guide.txt", IT)}


# --- Asking ---------------------------------------------------------------------------------

def test_first_question_creates_a_conversation_with_sources(client, docs, fake_llm):
    fake_llm.answer = "You get 25 days of annual leave [Source 1]."
    response = ask(client, "How many days of annual leave do employees get?")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["conversation_title"] == "How many days of annual leave do employees get?"
    assert body["user_message"]["role"] == "user"

    answer = body["message"]
    assert answer["role"] == "assistant"
    assert answer["content"] == "You get 25 days of annual leave [Source 1]."
    assert answer["usage"] == {"model": "fake-model", "prompt_tokens": 123, "completion_tokens": 45, "latency_ms": 12.5}

    first = answer["sources"][0]
    assert (first["source_number"], first["cited"], first["filename"]) == (1, True, "hr_policy.txt")
    assert "25 days" in first["excerpt"]
    assert first["document_deleted"] is False

    retrieval = answer["retrieval"]
    assert retrieval["llm_called"] is True
    assert retrieval["retrieval_query"] == "How many days of annual leave do employees get?"
    assert retrieval["candidates_found"] >= retrieval["candidates_above_threshold"] >= 1
    assert len(retrieval["candidates"]) == retrieval["candidates_found"]


def test_prompt_sent_to_llm_contains_context_and_question(client, docs, fake_llm):
    ask(client, "How many days of annual leave do employees get?")
    system, user = fake_llm.calls[0]
    assert system["role"] == "system" and "ONLY using the information" in system["content"]
    assert '[Source 1] hr_policy.txt\nAnnual Leave' in user["content"]
    assert user["content"].endswith("Question: How many days of annual leave do employees get?")


def test_unrelated_question_gets_not_found_without_llm_call(client, docs, fake_llm):
    body = ask(client, "quantum chromodynamics lattice gauge").json()
    assert body["message"]["content"] == NOT_FOUND_ANSWER
    assert body["message"]["sources"] == []
    assert body["message"]["retrieval"]["llm_called"] is False
    assert body["message"]["retrieval"]["candidates_found"] > 0     # top-K still returned candidates...
    assert body["message"]["retrieval"]["candidates_above_threshold"] == 0  # ...none relevant enough
    assert body["message"]["usage"] is None
    assert fake_llm.calls == []


def test_uncited_sources_are_flagged(client, docs, fake_llm):
    fake_llm.answer = "No citation in this answer."
    sources = ask(client, "annual leave days sick leave note").json()["message"]["sources"]
    assert sources and not any(s["cited"] for s in sources)


def test_document_filter(client, docs, fake_llm):
    body = ask(client, "leave password portal", document_ids=[docs["it"]]).json()
    assert {c["filename"] for c in body["message"]["retrieval"]["candidates"]} == {"it_guide.txt"}
    assert body["user_message"]["document_filter"] == [docs["it"]]


def test_no_documents(client):
    response = ask(client, "Anything?")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "NO_DOCUMENTS"
    assert client.get("/api/chat/history").json() == []  # nothing was created


def test_filter_with_no_ready_documents(client, docs):
    response = ask(client, "Anything?", document_ids=["does-not-exist"])
    assert response.status_code == 400
    assert "selected documents" in response.json()["error"]["message"]


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {}])
def test_question_validation(client, docs, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


def test_unknown_conversation(client, docs):
    assert ask(client, "Hi", conversation_id="nope").status_code == 404


# --- Follow-ups & isolation -------------------------------------------------------------------------

def test_follow_up_uses_history_and_expanded_retrieval_query(client, docs, fake_llm):
    fake_llm.answer = "25 days [Source 1]."
    first = ask(client, "How many days of annual leave do employees get?").json()
    fake_llm.answer = "A doctor's note after 3 days [Source 1]."
    second = ask(client, "And for sick leave?", conversation_id=first["conversation_id"]).json()

    assert second["message"]["retrieval"]["retrieval_query"] == (
        "How many days of annual leave do employees get? And for sick leave?"
    )
    messages = fake_llm.calls[1]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "How many days of annual leave do employees get?"  # history = text only,
    assert messages[2]["content"] == "25 days [Source 1]."                              # no old context


def test_conversations_are_isolated(client, docs, fake_llm):
    fake_llm.answer = "SECRET-ANSWER-A [Source 1]."
    a = ask(client, "How many days of annual leave do employees get?").json()["conversation_id"]
    fake_llm.answer = "Answer B [Source 1]."
    b = ask(client, "How do I reset my password?").json()["conversation_id"]
    ask(client, "And how long must it be?", conversation_id=b)

    sent_to_llm = str(fake_llm.calls[-1])
    assert "SECRET-ANSWER-A" not in sent_to_llm
    assert "annual leave do employees" not in sent_to_llm
    assert len(client.get(f"/api/chat/{a}").json()["messages"]) == 2
    assert len(client.get(f"/api/chat/{b}").json()["messages"]) == 4


def test_history_respects_chat_history_turns_setting(client, docs, fake_llm):
    client.put("/api/settings", json={"chat_history_turns": 1})
    conversation = ask(client, "annual leave days?").json()["conversation_id"]
    ask(client, "sick leave note?", conversation_id=conversation)
    ask(client, "password length?", conversation_id=conversation)
    roles = [m["role"] for m in fake_llm.calls[-1]]
    assert roles == ["system", "user", "assistant", "user"]  # only the last turn


# --- Conversations --------------------------------------------------------------------------------

def test_history_list_and_detail(client, docs):
    first = ask(client, "annual leave days?").json()["conversation_id"]
    second = ask(client, "password rules?").json()["conversation_id"]
    history = client.get("/api/chat/history").json()
    assert [c["id"] for c in history] == [second, first]  # most recently active first
    assert history[0]["message_count"] == 2

    detail = client.get(f"/api/chat/{first}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["sources"][0]["filename"] == "hr_policy.txt"


def test_long_question_title_is_shortened():
    from app.services.chat_service import make_title
    title = make_title("Could you please tell me exactly how many days of paid annual leave every employee gets per year?")
    assert len(title) <= 60 and title.endswith("…") and " " not in title[-2:]


def test_delete_conversation(client, docs):
    conversation = ask(client, "annual leave days?").json()["conversation_id"]
    assert client.delete(f"/api/chat/{conversation}").status_code == 204
    assert client.get(f"/api/chat/{conversation}").status_code == 404
    assert client.delete(f"/api/chat/{conversation}").status_code == 404


def test_citation_marked_when_document_deleted(client, docs):
    conversation = ask(client, "annual leave days?").json()["conversation_id"]
    client.delete(f"/api/documents/{docs['hr']}")
    source = client.get(f"/api/chat/{conversation}").json()["messages"][1]["sources"][0]
    assert source["document_deleted"] is True
    assert "25 days" in source["excerpt"]  # the evidence is still shown


# --- Failures & retry -------------------------------------------------------------------------------

def test_llm_failure_keeps_question_and_allows_retry(client, docs, fake_llm):
    fake_llm.error = LLMRateLimitError()
    response = ask(client, "How many days of annual leave do employees get?")
    assert response.status_code == 429
    details = response.json()["error"]["details"]

    detail = client.get(f"/api/chat/{details['conversation_id']}").json()
    assert len(detail["messages"]) == 1
    assert detail["messages"][0]["id"] == details["message_id"]
    assert "rate limit" in detail["messages"][0]["error"]

    fake_llm.error = None
    retried = client.post(f"/api/chat/{details['conversation_id']}/messages/{details['message_id']}/retry")
    assert retried.status_code == 200
    assert retried.json()["user_message"]["error"] is None
    messages = client.get(f"/api/chat/{details['conversation_id']}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]  # no duplicated question


def test_failed_question_is_not_sent_as_history(client, docs, fake_llm):
    conversation = ask(client, "annual leave days?").json()["conversation_id"]
    fake_llm.error = LLMRateLimitError()
    ask(client, "FAILED QUESTION about sick leave", conversation_id=conversation)
    fake_llm.error = None
    # The failed question is the last message; asking something new instead of retrying:
    ask(client, "password rules?", conversation_id=conversation)
    assert "FAILED QUESTION" not in str(fake_llm.calls[-1])


def test_retrieval_failure_is_also_retryable(client, docs, fake_llm, monkeypatch):
    def broken(*args, **kwargs):
        raise VectorStoreError()
    monkeypatch.setattr(vector_store_service, "query", broken)
    response = ask(client, "annual leave days?")
    assert response.status_code == 503
    assert response.json()["error"]["details"]["message_id"]


def test_llm_not_configured(client, docs, fake_llm):
    fake_llm.configured = False
    response = ask(client, "How many days of annual leave do employees get?")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "LLM_NOT_CONFIGURED"
    # ...but an off-topic question still gets the not-found answer without any LLM:
    assert ask(client, "quantum chromodynamics lattice gauge").json()["message"]["content"] == NOT_FOUND_ANSWER


def test_only_the_last_failed_question_can_be_retried(client, docs, fake_llm):
    body = ask(client, "annual leave days?").json()
    url = f"/api/chat/{body['conversation_id']}/messages/{body['user_message']['id']}/retry"
    assert client.post(url).json()["error"]["code"] == "NOT_RETRYABLE"   # it was answered
    assert client.post(f"/api/chat/{body['conversation_id']}/messages/nope/retry").status_code == 404
    assert client.post("/api/chat/nope/messages/x/retry").status_code == 404


# --- Suggestions ----------------------------------------------------------------------------------------

def test_suggestions_from_headings_without_llm(client, docs):
    suggestions = client.get("/api/chat/suggestions").json()["suggestions"]
    assert "What does hr_policy.txt say about Annual Leave?" in suggestions
    assert "What does it_guide.txt say about Passwords?" in suggestions   # one from each document first

    only_it = client.get("/api/chat/suggestions", params={"document_ids": [docs["it"]]}).json()["suggestions"]
    assert only_it == ["What does it_guide.txt say about Passwords?"]


def test_suggestions_empty_without_documents(client):
    assert client.get("/api/chat/suggestions").json() == {"suggestions": []}
