"""
Phase 14 — Retrieval evaluation.

"It seems to work" is not evidence. This module measures how well retrieval
finds the passages that answer a question, using a labelled question set
(evaluation/sample_eval_set.json).

Labels are chunk-size independent: each question lists EVIDENCE — a filename
plus a phrase that must appear in a retrieved chunk. A chunk is relevant if
it matches any evidence item. That lets us compare chunk sizes fairly
(scripts/evaluate.py), because chunk IDs change when chunks change; facts don't.

Metrics, for the top-K retrieved chunks of one question:

    Precision@K  = relevant chunks in top K / K            how much of what we send is useful
    Recall@K     = evidence items found in top K / evidence items     did we find the answer at all
    RR           = 1 / rank of the first relevant chunk (0 if none)   how high is the best evidence
    MRR          = mean RR over all questions

Plus two threshold metrics, because the threshold decides what reaches the LLM:

    answerable coverage   — share of answerable questions where a RELEVANT chunk
                            passes the similarity threshold (the LLM gets the evidence)
    unanswerable rejected — share of unanswerable questions where NOTHING passes
                            (no LLM call, honest "not found")

Worked example (docs/technical-guide.md, Phase 14): top 5 = [✓, ✗, ✓, ✗, ✗] with 3 evidence items,
2 of them found → Precision@5 = 2/5 = 0.40, Recall@5 = 2/3 = 0.67, RR = 1/1 = 1.0.
"""

import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.core.exceptions import AppError

logger = logging.getLogger(__name__)

DEFAULT_EVAL_SET = Path(__file__).resolve().parents[2] / "evaluation" / "sample_eval_set.json"


class EvaluationSetError(AppError):
    code = "INVALID_EVAL_SET"
    status_code = 400
    default_message = "The evaluation set is missing or invalid."


# --- Pure metric functions -------------------------------------------------------------

def precision_at_k(relevant_flags: Sequence[bool], k: int) -> float:
    """Fraction of the top-k results that are relevant. Divides by k, the standard definition."""
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(relevant_flags[:k]) / k


def recall_at_k(found_evidence: int, total_evidence: int) -> float:
    """Fraction of the evidence items that appear in the top k. Undefined (0.0) with no evidence."""
    return found_evidence / total_evidence if total_evidence else 0.0


def reciprocal_rank(relevant_flags: Sequence[bool]) -> float:
    """1 / (1-based rank of the first relevant result); 0 if nothing relevant was retrieved."""
    for rank, relevant in enumerate(relevant_flags, start=1):
        if relevant:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# --- Evaluation set ------------------------------------------------------------------------

@dataclass
class Evidence:
    filename: str
    contains: str


@dataclass
class EvalQuestion:
    id: str
    question: str
    evidence: list[Evidence]

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def _normalise(text: str) -> str:
    """Case- and whitespace-insensitive matching (cleaning may re-join lines)."""
    return re.sub(r"\s+", " ", text).strip().lower()


def load_eval_set(path: Path = DEFAULT_EVAL_SET) -> list[EvalQuestion]:
    try:
        return parse_eval_set(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationSetError(f"Could not read the evaluation set: {exc}") from exc


def parse_eval_set(data: dict) -> list[EvalQuestion]:
    try:
        questions = [
            EvalQuestion(
                id=str(item["id"]),
                question=str(item["question"]),
                evidence=[Evidence(filename=e["filename"], contains=e["contains"]) for e in item.get("evidence", [])],
            )
            for item in data["questions"]
        ]
    except (KeyError, TypeError) as exc:
        raise EvaluationSetError(
            'Each question needs "id", "question" and an "evidence" list of {"filename", "contains"}.'
        ) from exc
    if not questions:
        raise EvaluationSetError("The evaluation set has no questions.")
    return questions


def matches(evidence: Evidence, filename: str, text: str) -> bool:
    return filename == evidence.filename and _normalise(evidence.contains) in _normalise(text)


# --- Running an evaluation ----------------------------------------------------------------------

@dataclass
class RetrievedForEval:
    """The minimum the evaluator needs from a retrieved chunk."""

    filename: str
    text: str
    similarity: float


# question text, k -> ranked results (best first)
SearchFn = Callable[[str, int], list[RetrievedForEval]]


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    skipped: bool = False                      # evidence document not indexed
    relevant_ranks: list[int] = field(default_factory=list)   # 1-based ranks of relevant chunks
    precision: float = 0.0
    recall: float = 0.0
    reciprocal_rank: float = 0.0
    top_similarity: float | None = None        # best similarity of ANY retrieved chunk
    best_relevant_similarity: float | None = None
    passes_threshold: bool = False             # answerable: a relevant chunk passed; unanswerable: anything passed


@dataclass
class EvaluationReport:
    k: int
    similarity_threshold: float
    num_questions: int
    num_answerable: int
    num_unanswerable: int
    num_skipped: int
    precision_at_k: float
    recall_at_k: float
    mrr: float
    hit_rate: float                  # share of answerable questions with ANY relevant chunk in top k
    answerable_coverage: float       # ... with a relevant chunk ABOVE the threshold
    unanswerable_rejected: float     # share of unanswerable questions where nothing passed the threshold
    per_question: list[QuestionResult]

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_question(
    question: EvalQuestion, results: list[RetrievedForEval], k: int, threshold: float
) -> QuestionResult:
    top = results[:k]
    result = QuestionResult(id=question.id, question=question.question, answerable=question.answerable)
    result.top_similarity = top[0].similarity if top else None

    if not question.answerable:
        # Ideal: nothing is similar enough to be sent to the LLM.
        result.passes_threshold = any(r.similarity >= threshold for r in top)
        return result

    relevant_flags = [any(matches(e, r.filename, r.text) for e in question.evidence) for r in top]
    found = sum(1 for e in question.evidence if any(matches(e, r.filename, r.text) for r in top))
    result.relevant_ranks = [rank for rank, flag in enumerate(relevant_flags, start=1) if flag]
    result.precision = precision_at_k(relevant_flags, k)
    result.recall = recall_at_k(found, len(question.evidence))
    result.reciprocal_rank = reciprocal_rank(relevant_flags)
    relevant_similarities = [r.similarity for r, flag in zip(top, relevant_flags) if flag]
    result.best_relevant_similarity = max(relevant_similarities) if relevant_similarities else None
    result.passes_threshold = any(s >= threshold for s in relevant_similarities)
    return result


def evaluate(
    questions: list[EvalQuestion],
    search: SearchFn,
    *,
    k: int,
    threshold: float,
    indexed_filenames: set[str] | None = None,
) -> EvaluationReport:
    """
    Run every question through `search` and aggregate the metrics.

    `indexed_filenames`: when given, answerable questions whose evidence
    documents aren't indexed are reported as skipped instead of counting as failures.
    """
    per_question: list[QuestionResult] = []
    for question in questions:
        if indexed_filenames is not None and question.answerable and not any(
            e.filename in indexed_filenames for e in question.evidence
        ):
            per_question.append(QuestionResult(id=question.id, question=question.question, answerable=True, skipped=True))
            continue
        per_question.append(evaluate_question(question, search(question.question, k), k, threshold))

    answerable = [r for r in per_question if r.answerable and not r.skipped]
    unanswerable = [r for r in per_question if not r.answerable]
    report = EvaluationReport(
        k=k,
        similarity_threshold=threshold,
        num_questions=len(questions),
        num_answerable=len(answerable),
        num_unanswerable=len(unanswerable),
        num_skipped=sum(r.skipped for r in per_question),
        precision_at_k=mean([r.precision for r in answerable]),
        recall_at_k=mean([r.recall for r in answerable]),
        mrr=mean([r.reciprocal_rank for r in answerable]),
        hit_rate=mean([1.0 if r.relevant_ranks else 0.0 for r in answerable]),
        answerable_coverage=mean([1.0 if r.passes_threshold else 0.0 for r in answerable]),
        unanswerable_rejected=mean([0.0 if r.passes_threshold else 1.0 for r in unanswerable]),
        per_question=per_question,
    )
    logger.info(
        "evaluation_completed",
        extra={
            "k": k, "threshold": threshold, "questions": len(questions),
            "precision_at_k": round(report.precision_at_k, 3), "recall_at_k": round(report.recall_at_k, 3),
            "mrr": round(report.mrr, 3), "answerable_coverage": round(report.answerable_coverage, 3),
            "unanswerable_rejected": round(report.unanswerable_rejected, 3),
        },
    )
    return report


def similarities_for_threshold_sweep(report: EvaluationReport) -> tuple[list[float], list[float]]:
    """
    Best relevant similarity of each answerable question, and top similarity of
    each unanswerable one. A good threshold sits above most of the second list
    and below most of the first.
    """
    answerable = [r.best_relevant_similarity or 0.0 for r in report.per_question if r.answerable and not r.skipped]
    unanswerable = [r.top_similarity or 0.0 for r in report.per_question if not r.answerable]
    return answerable, unanswerable
