"""
Chat endpoints (Phases 11–12). Thin handlers: logic lives in services/chat_service.py.

Plain `def` handlers: retrieval, SQLite and the OpenAI SDK call are all
blocking, so FastAPI runs them in its thread pool.
"""

from fastapi import APIRouter, Query, status

from app.api.dependencies import DbDep, LLMDep, SettingsDep
from app.db.repositories import MessageRecord
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    ErrorResponse,
    MessageResponse,
    SourceCitation,
    SuggestionsResponse,
)
from app.services import chat_service

router = APIRouter(prefix="/chat", tags=["chat"])

_ERRORS = {
    400: {"model": ErrorResponse, "description": "No documents to search"},
    404: {"model": ErrorResponse, "description": "Conversation not found"},
    429: {"model": ErrorResponse, "description": "LLM rate limit"},
    502: {"model": ErrorResponse, "description": "LLM error"},
    503: {"model": ErrorResponse, "description": "LLM not configured / vector store unavailable"},
    504: {"model": ErrorResponse, "description": "LLM timeout"},
}


def to_message_response(message: MessageRecord, existing_documents: set[str]) -> MessageResponse:
    sources = [
        SourceCitation(**source, document_deleted=source["document_id"] not in existing_documents)
        for source in message.sources or []
    ]
    return MessageResponse(
        id=message.id,
        role=message.role,
        content=message.content,
        created_at=message.created_at,
        sources=sources,
        retrieval=message.retrieval,
        usage=message.usage,
        document_filter=message.document_filter,
        error=message.error,
    )


def to_chat_response(turn: chat_service.ChatTurn, existing_documents: set[str]) -> ChatResponse:
    return ChatResponse(
        conversation_id=turn.conversation.id,
        conversation_title=turn.conversation.title,
        user_message=to_message_response(turn.user_message, existing_documents),
        message=to_message_response(turn.assistant_message, existing_documents),
    )


@router.post("", response_model=ChatResponse, responses=_ERRORS)
def ask_question(request: ChatRequest, db: DbDep, settings: SettingsDep, llm: LLMDep) -> ChatResponse:
    """
    Ask a question. Omit `conversation_id` to start a new conversation.
    If answering fails, the error's `details` contain `conversation_id` and
    `message_id` so the client can show the question and offer a retry.
    """
    turn = chat_service.answer_question(
        db, settings, llm,
        question=request.question,
        conversation_id=request.conversation_id,
        document_ids=request.document_ids,
    )
    return to_chat_response(turn, chat_service.existing_document_ids(db))


@router.get("/history", response_model=list[ConversationSummary])
def list_conversations(db: DbDep) -> list[ConversationSummary]:
    return [ConversationSummary(**vars(c)) for c in chat_service.list_conversations(db)]


@router.get("/suggestions", response_model=SuggestionsResponse)
def get_suggestions(db: DbDep, document_ids: list[str] | None = Query(default=None)) -> SuggestionsResponse:
    """Example questions for the empty chat, from the selected (or all) ready documents."""
    return SuggestionsResponse(suggestions=chat_service.get_suggestions(db, document_ids))


@router.get("/{conversation_id}", response_model=ConversationDetail, responses={404: {"model": ErrorResponse}})
def get_conversation(conversation_id: str, db: DbDep) -> ConversationDetail:
    conversation, messages = chat_service.get_conversation(db, conversation_id)
    existing = chat_service.existing_document_ids(db)
    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[to_message_response(m, existing) for m in messages],
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, responses={404: {"model": ErrorResponse}})
def delete_conversation(conversation_id: str, db: DbDep) -> None:
    """Clear a conversation: deletes it and all its messages."""
    chat_service.delete_conversation(db, conversation_id)


@router.post(
    "/{conversation_id}/messages/{message_id}/retry",
    response_model=ChatResponse,
    responses={**_ERRORS, 409: {"model": ErrorResponse, "description": "Message is not retryable"}},
)
def retry_message(conversation_id: str, message_id: str, db: DbDep, settings: SettingsDep, llm: LLMDep) -> ChatResponse:
    """Answer the last question of a conversation again after its answer failed."""
    turn = chat_service.retry_message(db, settings, llm, conversation_id=conversation_id, message_id=message_id)
    return to_chat_response(turn, chat_service.existing_document_ids(db))
