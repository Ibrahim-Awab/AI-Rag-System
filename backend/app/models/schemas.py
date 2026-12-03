"""
Pydantic request/response schemas.

These define the JSON contract between backend and frontend. FastAPI uses them
to validate input, serialise output, and generate the OpenAPI docs at /docs.
The frontend's `types/api.ts` mirrors these definitions.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


# --- Errors (Phase 13) -------------------------------------------------------

class ErrorDetail(BaseModel):
    code: str = Field(examples=["FILE_TOO_LARGE"])
    message: str = Field(examples=["The file exceeds the 25 MB limit."])
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    """Every error returned by the API has this shape."""

    error: ErrorDetail


# --- Health -------------------------------------------------------------------

ComponentStatus = Literal["ok", "error", "configured", "not_configured", "loaded", "not_loaded"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    # One entry per dependency.
    components: dict[str, ComponentStatus]


# --- Documents (Phase 1) ------------------------------------------------------

DocumentStatus = Literal["processing", "ready", "failed"]
FileType = Literal["pdf", "docx", "pptx", "xlsx", "txt"]


class DocumentResponse(BaseModel):
    """A document as the frontend sees it. Internal fields (stored path, hash) are not exposed."""

    # from_attributes: build directly from a DocumentRecord dataclass.
    model_config = {"from_attributes": True}

    id: str
    filename: str
    file_type: FileType
    size_bytes: int
    status: DocumentStatus
    chunk_count: int
    page_count: int | None
    # Settings the document was last indexed with (None until it has been processed).
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    error_message: str | None
    created_at: str
    updated_at: str


class ChunkResponse(BaseModel):
    """One chunk as stored in ChromaDB."""

    id: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    char_count: int
    text: str
    # Only with ?include_embedding=true: the vector's size and first values, for learning.
    embedding_dimensions: int | None = None
    embedding_preview: list[float] | None = None


class ChunkListResponse(BaseModel):
    document_id: str
    total: int
    offset: int
    limit: int
    chunks: list[ChunkResponse]


# --- Settings (Phase 14 knobs, editable at runtime) --------------------------------------

class RetrievalSettings(BaseModel):
    """The runtime-tunable settings. Defaults come from .env; overrides from the database."""

    chunk_size: int = Field(ge=100, le=4000, description="Max characters per chunk (new/re-processed documents)")
    chunk_overlap: int = Field(ge=0, le=1000, description="Characters shared between neighbouring chunks")
    top_k: int = Field(ge=1, le=20, description="How many chunks to retrieve per question")
    similarity_threshold: float = Field(ge=0.0, le=1.0, description="Minimum cosine similarity to use a chunk")
    max_context_tokens: int = Field(ge=500, le=100_000, description="Token budget for retrieved context")
    chat_history_turns: int = Field(ge=0, le=20, description="Previous Q&A turns sent to the LLM")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "RetrievalSettings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class RetrievalSettingsUpdate(BaseModel):
    """PUT /api/settings body: send only the fields you want to change."""

    model_config = {"extra": "forbid"}  # a typo like "topk" is an error, not silently ignored

    chunk_size: int | None = None
    chunk_overlap: int | None = None
    top_k: int | None = None
    similarity_threshold: float | None = None
    max_context_tokens: int | None = None
    chat_history_turns: int | None = None


class EmbeddingInfo(BaseModel):
    model_name: str
    device: str
    loaded: bool
    dimensions: int | None = None      # known once the model is loaded
    max_seq_length: int | None = None  # tokens


class LLMInfo(BaseModel):
    provider: str
    model: str
    configured: bool                   # the key itself is never returned


class SettingsResponse(BaseModel):
    retrieval: RetrievalSettings
    defaults: RetrievalSettings        # the .env values that "reset" restores
    embedding: EmbeddingInfo
    llm: LLMInfo


# --- Search debug (Phase 8 inspection) ----------------------------------------------------

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50, description="Default: current setting")
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Default: current setting")
    document_ids: list[str] | None = Field(default=None, description="Restrict to these documents; omit for all")


class SearchCandidate(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    section_title: str | None
    chunk_index: int
    distance: float = Field(description="Cosine distance as returned by ChromaDB")
    similarity: float = Field(description="1 - distance")
    numpy_similarity: float = Field(description="Cosine similarity recomputed with NumPy from the stored vector")
    above_threshold: bool
    text: str


class SearchResponse(BaseModel):
    query: str
    top_k: int
    similarity_threshold: float
    searched_document_ids: list[str] | None
    query_embedding_dimensions: int
    query_embedding_preview: list[float]
    embed_ms: float
    search_ms: float
    candidates: list[SearchCandidate]


# --- Chat (Phases 11–12) ------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, description="Omit to start a new conversation")
    document_ids: list[str] | None = Field(default=None, description="Only search these documents; omit for all")

    @model_validator(mode="after")
    def _question_not_blank(self) -> "ChatRequest":
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("question must not be blank")
        return self


class SourceCitation(BaseModel):
    """One numbered source that was given to the LLM as context."""

    source_number: int = Field(description="The N in [Source N]")
    cited: bool = Field(description="True if the answer actually cites this source")
    label: str = Field(examples=["employee_handbook.pdf — page 4"])
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    similarity: float
    excerpt: str = Field(description="The chunk text exactly as included in the context")
    document_deleted: bool = Field(default=False, description="The source document has since been deleted")


class RetrievalCandidate(BaseModel):
    """Everything retrieval returned, including chunks below the threshold (for inspection)."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    similarity: float
    above_threshold: bool
    text: str


class RetrievalInfo(BaseModel):
    retrieval_query: str = Field(description="What was actually embedded (question + previous question for follow-ups)")
    top_k: int
    similarity_threshold: float
    candidates_found: int
    candidates_above_threshold: int
    context_tokens: int
    dropped_duplicates: int
    llm_called: bool = Field(description="False when nothing relevant was found (fixed not-found answer)")
    candidates: list[RetrievalCandidate]


class UsageInfo(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class MessageResponse(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieval: RetrievalInfo | None = None
    usage: UsageInfo | None = None
    document_filter: list[str] | None = None
    error: str | None = Field(default=None, description="On a user message: answering it failed; retry is possible")


class ChatResponse(BaseModel):
    conversation_id: str
    conversation_title: str
    user_message: MessageResponse
    message: MessageResponse = Field(description="The assistant's answer")


class ConversationSummary(BaseModel):
    id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class ConversationDetail(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[MessageResponse]


class SuggestionsResponse(BaseModel):
    suggestions: list[str]


# --- Dashboard ------------------------------------------------------------------------------

class ActivityItem(BaseModel):
    kind: Literal["document_ready", "document_failed", "document_processing", "conversation"]
    title: str
    detail: str | None = None
    timestamp: str
    document_id: str | None = None
    conversation_id: str | None = None


class DashboardStats(BaseModel):
    total_documents: int
    ready_documents: int
    processing_documents: int
    failed_documents: int
    total_chunks: int = Field(description="Chunks of ready documents (= records in the vector store)")
    total_conversations: int
    recent_activity: list[ActivityItem]


# --- Retrieval evaluation (Phase 14) -------------------------------------------------------

class EvidenceItem(BaseModel):
    filename: str
    contains: str = Field(description="Phrase that must appear in a retrieved chunk (case/whitespace-insensitive)")


class EvalQuestionItem(BaseModel):
    id: str
    question: str = Field(min_length=1, max_length=2000)
    evidence: list[EvidenceItem] = Field(default_factory=list, description="Empty = not answerable from the documents")


class EvaluationRunRequest(BaseModel):
    k: int | None = Field(default=None, ge=1, le=50, description="Default: current top_k setting")
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="Default: current setting")
    questions: list[EvalQuestionItem] | None = Field(
        default=None, description="Custom question set; omit to use evaluation/sample_eval_set.json"
    )


class QuestionResultResponse(BaseModel):
    id: str
    question: str
    answerable: bool
    skipped: bool
    relevant_ranks: list[int]
    precision: float
    recall: float
    reciprocal_rank: float
    top_similarity: float | None
    best_relevant_similarity: float | None
    passes_threshold: bool


class EvaluationReportResponse(BaseModel):
    k: int
    similarity_threshold: float
    num_questions: int
    num_answerable: int
    num_unanswerable: int
    num_skipped: int = Field(description="Answerable questions whose evidence documents aren't indexed")
    precision_at_k: float
    recall_at_k: float
    mrr: float
    hit_rate: float
    answerable_coverage: float
    unanswerable_rejected: float
    per_question: list[QuestionResultResponse]


# --- Demo login ---------------------------------------------------------------

class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=200)
