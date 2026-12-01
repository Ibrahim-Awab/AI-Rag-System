"""
Retrieval inspection (Phase 8 / Phase 14).

POST /api/evaluation/search runs ONLY the retrieval half of RAG — no LLM — and
shows every candidate with:
  - `distance`          what ChromaDB computed (cosine distance)
  - `similarity`        1 - distance (what the app uses)
  - `numpy_similarity`  recomputed by hand from the stored vector, proving the two agree
  - `above_threshold`   whether it would be sent to the LLM
"""

from fastapi import APIRouter

from app.api.dependencies import DbDep, SettingsDep
from app.db.repositories import DocumentRepository
from app.models.schemas import (
    ErrorResponse,
    EvaluationReportResponse,
    EvaluationRunRequest,
    SearchCandidate,
    SearchRequest,
    SearchResponse,
)
from app.services import evaluation_service, retrieval_service, settings_service

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post("/search", response_model=SearchResponse, responses={422: {"model": ErrorResponse}})
def search(request: SearchRequest, db: DbDep, settings: SettingsDep) -> SearchResponse:
    current = settings_service.get_retrieval_settings(db, settings)
    top_k = request.top_k or current.top_k
    threshold = (
        request.similarity_threshold
        if request.similarity_threshold is not None
        else current.similarity_threshold
    )
    result = retrieval_service.retrieve(
        request.query.strip(),
        settings,
        top_k=top_k,
        similarity_threshold=threshold,
        document_ids=retrieval_service.resolve_document_filter(db, request.document_ids),
        verify_with_numpy=True,
    )
    return SearchResponse(
        query=result.query,
        top_k=top_k,
        similarity_threshold=threshold,
        searched_document_ids=result.searched_document_ids,
        query_embedding_dimensions=len(result.query_embedding),
        query_embedding_preview=[round(float(x), 4) for x in result.query_embedding[:8]],
        embed_ms=result.embed_ms,
        search_ms=result.search_ms,
        candidates=[
            SearchCandidate(
                rank=rank,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_number=c.page_number,
                section_title=c.section_title,
                chunk_index=c.chunk_index,
                distance=round(c.distance, 6),
                similarity=round(c.similarity, 6),
                numpy_similarity=round(c.numpy_similarity, 6),
                above_threshold=c.above_threshold,
                text=c.text,
            )
            for rank, c in enumerate(result.candidates, start=1)
        ],
    )


@router.post("/run", response_model=EvaluationReportResponse, responses={400: {"model": ErrorResponse}})
def run_evaluation(request: EvaluationRunRequest, db: DbDep, settings: SettingsDep) -> EvaluationReportResponse:
    """
    Score retrieval on the LIVE index with a labelled question set: Precision@K,
    Recall@K, MRR, hit rate, and the threshold metrics. Retrieval only — no LLM.

    Questions whose evidence documents aren't uploaded are reported as skipped.
    For controlled experiments (several chunk sizes, isolated index) use
    `python scripts/evaluate.py` instead.
    """
    current = settings_service.get_retrieval_settings(db, settings)
    k = request.k or current.top_k
    threshold = request.similarity_threshold if request.similarity_threshold is not None else current.similarity_threshold

    if request.questions is not None:
        questions = evaluation_service.parse_eval_set({"questions": [q.model_dump() for q in request.questions]})
    else:
        questions = evaluation_service.load_eval_set()

    ready = [d for d in DocumentRepository(db).list_all() if d.status == "ready"]

    def search(question: str, top_k: int) -> list[evaluation_service.RetrievedForEval]:
        result = retrieval_service.retrieve(question, settings, top_k=top_k, similarity_threshold=0.0)
        return [evaluation_service.RetrievedForEval(c.filename, c.text, c.similarity) for c in result.candidates]

    report = evaluation_service.evaluate(
        questions, search, k=k, threshold=threshold, indexed_filenames={d.filename for d in ready}
    )
    return EvaluationReportResponse(**report.to_dict())
