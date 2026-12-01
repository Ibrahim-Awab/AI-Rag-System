"""
Phases 11–12 — Chat: answering one question inside a conversation.

    answer_question()
      1. find or create the conversation
      2. load THIS conversation's recent turns (never another conversation's)
      3. retrieval query = previous question + current question (follow-ups)
      4. retrieve (Phase 8) with the current runtime settings and document filter
      5. save the user's message                      <- kept even if the LLM fails
      6. generate the answer (Phases 9–10)
      7. save the assistant message with sources, retrieval details and usage

Two kinds of context — don't mix them up:
  - conversational context (previous turns): only helps understand references
    like "what about sick leave?"; never used as evidence.
  - retrieved document context: fresh for every question; the only evidence.
"""

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass

from app.core.config import Settings
from app.core.exceptions import (
    AppError,
    ConversationNotFoundError,
    MessageNotFoundError,
    NoDocumentsError,
    NotRetryableError,
)
from app.db.repositories import (
    ConversationRecord,
    ConversationRepository,
    DocumentRepository,
    MessageRecord,
    MessageRepository,
)
from app.services import retrieval_service, settings_service
from app.services.context_service import count_tokens
from app.services.generation_service import GeneratedAnswer, generate_answer
from app.services.llm_service import ChatMessage, LLMProvider

logger = logging.getLogger(__name__)

TITLE_MAX_CHARS = 60
# Upper bound for the conversation history sent to the LLM (separate from the
# document-context budget). Oldest turns are dropped first.
HISTORY_TOKEN_BUDGET = 1500


@dataclass
class ChatTurn:
    conversation: ConversationRecord
    user_message: MessageRecord
    assistant_message: MessageRecord


# --- Helpers ------------------------------------------------------------------------------

def make_title(question: str) -> str:
    question = " ".join(question.split())
    if len(question) <= TITLE_MAX_CHARS:
        return question
    return question[: TITLE_MAX_CHARS - 1].rsplit(" ", 1)[0] + "…"


def build_history(
    messages: list[MessageRecord], max_turns: int, model: str, token_budget: int = HISTORY_TOKEN_BUDGET
) -> list[ChatMessage]:
    """
    The last `max_turns` complete question/answer pairs of ONE conversation, as
    plain text. Questions whose answer failed are skipped (there's no answer to
    pair them with). Old retrieved contexts and sources are never included.
    """
    pairs: list[tuple[MessageRecord, MessageRecord]] = []
    for question, answer in zip(messages, messages[1:]):
        if question.role == "user" and answer.role == "assistant" and not question.error:
            pairs.append((question, answer))
    pairs = pairs[-max_turns:] if max_turns > 0 else []

    # Drop the oldest pairs until the history fits its token budget.
    while pairs and sum(count_tokens(q.content + a.content, model) for q, a in pairs) > token_budget:
        pairs.pop(0)

    history: list[ChatMessage] = []
    for question, answer in pairs:
        history.append({"role": "user", "content": question.content})
        history.append({"role": "assistant", "content": answer.content})
    return history


def build_retrieval_query(question: str, history: list[ChatMessage]) -> str:
    """
    Follow-ups like "What about sick leave?" contain too little meaning to
    retrieve well on their own, so we prepend the previous question:

        "How many vacation days do I get? What about sick leave?"

    Simple and transparent. Trade-off: if the user switches topic, the old
    question adds some noise to the query. A future improvement is "query
    condensation": asking the LLM to rewrite the follow-up as a standalone question.
    """
    previous_questions = [m["content"] for m in history if m["role"] == "user"]
    if not previous_questions:
        return question
    return f"{previous_questions[-1]} {question}"


def _serialize_answer(generated: GeneratedAnswer, retrieval_query: str, result) -> tuple[list, dict, dict | None]:
    """Turn the generation result into the JSON stored on the assistant message."""
    sources = [
        {
            "source_number": source.number,
            "cited": source.number in generated.cited_sources,
            "label": source.label,
            "chunk_id": source.chunk.chunk_id,
            "document_id": source.chunk.document_id,
            "filename": source.chunk.filename,
            "page_number": source.chunk.page_number,
            "section_title": source.chunk.section_title,
            "similarity": round(source.chunk.similarity, 4),
            "excerpt": source.text,
        }
        for source in generated.context.sources
    ]
    retrieval = {
        "retrieval_query": retrieval_query,
        "top_k": result.top_k,
        "similarity_threshold": result.similarity_threshold,
        "candidates_found": len(result.candidates),
        "candidates_above_threshold": len(result.chunks),
        "context_tokens": generated.context.token_count,
        "dropped_duplicates": generated.context.dropped_duplicates,
        "llm_called": generated.llm_called,
        "candidates": [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "filename": c.filename,
                "page_number": c.page_number,
                "section_title": c.section_title,
                "similarity": round(c.similarity, 4),
                "above_threshold": c.above_threshold,
                "text": c.text,
            }
            for c in result.candidates
        ],
    }
    usage = None
    if generated.llm_result:
        r = generated.llm_result
        usage = {"model": r.model, "prompt_tokens": r.prompt_tokens,
                 "completion_tokens": r.completion_tokens, "latency_ms": r.latency_ms}
    return sources, retrieval, usage


# --- Answering ------------------------------------------------------------------------------

def _answer(
    connection: sqlite3.Connection,
    settings: Settings,
    provider: LLMProvider,
    conversation: ConversationRecord,
    user_message: MessageRecord,
    history: list[ChatMessage],
    document_ids: list[str] | None,
) -> MessageRecord:
    """Retrieve + generate for an already-saved user message; save and return the answer."""
    runtime = settings_service.get_retrieval_settings(connection, settings)
    retrieval_query = build_retrieval_query(user_message.content, history)
    messages = MessageRepository(connection)
    try:
        result = retrieval_service.retrieve(
            retrieval_query,
            settings,
            top_k=runtime.top_k,
            similarity_threshold=runtime.similarity_threshold,
            document_ids=retrieval_service.resolve_document_filter(connection, document_ids),
        )
        generated = generate_answer(
            user_message.content,
            result.chunks,
            provider,
            settings,
            max_context_tokens=runtime.max_context_tokens,
            history=history,
        )
    except AppError as exc:
        # Retrieval or generation failed (vector store, embedding model, LLM).
        # Keep the question, mark it failed, and tell the client which
        # conversation/message to retry (a new conversation has no ID yet on the client).
        messages.set_error(user_message.id, exc.message)
        ConversationRepository(connection).touch(conversation.id)
        exc.details = {"conversation_id": conversation.id, "message_id": user_message.id}
        raise

    sources, retrieval, usage = _serialize_answer(generated, retrieval_query, result)
    answer = messages.add(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.id,
        role="assistant",
        content=generated.answer,
        sources=sources,
        retrieval=retrieval,
        usage=usage,
    )
    ConversationRepository(connection).touch(conversation.id)
    logger.info(
        "chat_answered",
        extra={
            "conversation_id": conversation.id,
            "found": generated.found,
            "llm_called": generated.llm_called,
            "sources": len(sources),
            "cited": generated.cited_sources,
            "history_messages": len(history),
        },
    )
    return answer


def _ensure_searchable(connection: sqlite3.Connection, document_ids: list[str] | None) -> None:
    """Fail fast — before creating anything — if there is nothing to search."""
    if not any(d.status == "ready" for d in DocumentRepository(connection).list_all()):
        raise NoDocumentsError()
    if document_ids and not retrieval_service.resolve_document_filter(connection, document_ids):
        raise NoDocumentsError("None of the selected documents are ready to be searched.")


def answer_question(
    connection: sqlite3.Connection,
    settings: Settings,
    provider: LLMProvider,
    *,
    question: str,
    conversation_id: str | None = None,
    document_ids: list[str] | None = None,
) -> ChatTurn:
    conversations = ConversationRepository(connection)
    messages = MessageRepository(connection)

    if conversation_id is not None and conversations.get(conversation_id) is None:
        raise ConversationNotFoundError()
    _ensure_searchable(connection, document_ids)

    if conversation_id is None:
        conversation = conversations.create(str(uuid.uuid4()), make_title(question))
        history: list[ChatMessage] = []
    else:
        conversation = conversations.get(conversation_id)
        runtime = settings_service.get_retrieval_settings(connection, settings)
        history = build_history(
            messages.list_for_conversation(conversation.id), runtime.chat_history_turns, settings.openai_model
        )

    user_message = messages.add(
        message_id=str(uuid.uuid4()),
        conversation_id=conversation.id,
        role="user",
        content=question,
        document_filter=document_ids or None,
    )
    answer = _answer(connection, settings, provider, conversation, user_message, history, document_ids)
    return ChatTurn(conversations.get(conversation.id), messages.get(user_message.id), answer)


def retry_message(
    connection: sqlite3.Connection,
    settings: Settings,
    provider: LLMProvider,
    *,
    conversation_id: str,
    message_id: str,
) -> ChatTurn:
    """Answer a question whose generation failed earlier (e.g. rate limit, missing key)."""
    conversations = ConversationRepository(connection)
    messages = MessageRepository(connection)
    conversation = conversations.get(conversation_id)
    if conversation is None:
        raise ConversationNotFoundError()
    all_messages = messages.list_for_conversation(conversation_id)
    target = next((m for m in all_messages if m.id == message_id), None)
    if target is None:
        raise MessageNotFoundError()
    # Only the last message, a question, that failed: anything else would put
    # the answer out of order in the conversation.
    if target.role != "user" or not target.error or all_messages[-1].id != message_id:
        raise NotRetryableError()
    _ensure_searchable(connection, target.document_filter)

    runtime = settings_service.get_retrieval_settings(connection, settings)
    history = build_history(all_messages[:-1], runtime.chat_history_turns, settings.openai_model)
    messages.set_error(message_id, None)
    answer = _answer(connection, settings, provider, conversation, target, history, target.document_filter)
    return ChatTurn(conversations.get(conversation_id), messages.get(message_id), answer)


# --- Conversations ----------------------------------------------------------------------------

def list_conversations(connection: sqlite3.Connection) -> list[ConversationRecord]:
    return ConversationRepository(connection).list_all()


def get_conversation(connection: sqlite3.Connection, conversation_id: str) -> tuple[ConversationRecord, list[MessageRecord]]:
    conversation = ConversationRepository(connection).get(conversation_id)
    if conversation is None:
        raise ConversationNotFoundError()
    return conversation, MessageRepository(connection).list_for_conversation(conversation_id)


def delete_conversation(connection: sqlite3.Connection, conversation_id: str) -> None:
    if not ConversationRepository(connection).delete(conversation_id):
        raise ConversationNotFoundError()
    logger.info("conversation_deleted", extra={"conversation_id": conversation_id})


def existing_document_ids(connection: sqlite3.Connection) -> set[str]:
    """Used to mark citations whose document was deleted after the answer was given."""
    return {d.id for d in DocumentRepository(connection).list_all()}


# --- Suggestions ---------------------------------------------------------------------------------

def get_suggestions(connection: sqlite3.Connection, document_ids: list[str] | None, limit: int = 4) -> list[str]:
    """
    Stored suggestions of the selected (or all) ready documents, taking one
    from each document in turn so a single document doesn't dominate.
    """
    documents = [d for d in DocumentRepository(connection).list_all() if d.status == "ready"]
    if document_ids:
        documents = [d for d in documents if d.id in set(document_ids)]
    per_document = [json.loads(d.suggested_questions) for d in documents if d.suggested_questions]

    suggestions: list[str] = []
    for round_index in range(max((len(q) for q in per_document), default=0)):
        for questions in per_document:
            if round_index < len(questions) and questions[round_index] not in suggestions:
                suggestions.append(questions[round_index])
    return suggestions[:limit]
