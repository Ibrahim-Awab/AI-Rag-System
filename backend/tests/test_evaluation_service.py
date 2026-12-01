"""Phase 14 — evaluation metrics (technical-guide worked examples), matching, aggregation, and the API."""

import pytest

from app.services.evaluation_service import (
    DEFAULT_EVAL_SET,
    EvalQuestion,
    EvaluationSetError,
    Evidence,
    RetrievedForEval,
    evaluate,
    load_eval_set,
    matches,
    parse_eval_set,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from tests.sample_files import make_txt


# --- Metrics: the worked examples from the technical guide, Phase 14 ------------------------------------------

def test_readme_worked_example():
    flags = [True, False, True, False, False]          # top 5 = [✓, ✗, ✓, ✗, ✗]
    assert precision_at_k(flags, 5) == pytest.approx(0.40)
    assert recall_at_k(found_evidence=2, total_evidence=3) == pytest.approx(0.667, abs=1e-3)
    assert reciprocal_rank(flags) == 1.0


def test_mrr_example_from_readme():
    # First relevant result at rank 1, rank 3, and never -> MRR = (1 + 1/3 + 0) / 3 = 0.44
    rrs = [reciprocal_rank([True]), reciprocal_rank([False, False, True]), reciprocal_rank([False, False])]
    assert sum(rrs) / 3 == pytest.approx(0.444, abs=1e-3)


def test_precision_divides_by_k_even_with_fewer_results():
    assert precision_at_k([True], 5) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        precision_at_k([True], 0)


def test_recall_without_evidence_is_zero():
    assert recall_at_k(0, 0) == 0.0


# --- Matching -------------------------------------------------------------------------------------

def test_matching_ignores_case_and_whitespace_but_not_filename():
    evidence = Evidence("handbook.pdf", "27 days of  paid annual leave")
    assert matches(evidence, "handbook.pdf", "Employees get 27 DAYS of paid\nannual leave per year")
    assert not matches(evidence, "other.pdf", "27 days of paid annual leave")
    assert not matches(evidence, "handbook.pdf", "25 days of paid annual leave")


# --- Aggregation ------------------------------------------------------------------------------------

QUESTIONS = [
    EvalQuestion("q1", "leave?", [Evidence("h.pdf", "27 days")]),
    EvalQuestion("q2", "parking?", [Evidence("o.txt", "level -1")]),
    EvalQuestion("na", "capital of France?", []),
]

RESULTS = {
    "leave?": [RetrievedForEval("h.pdf", "We give 27 days of leave.", 0.55), RetrievedForEval("o.txt", "parking", 0.2)],
    "parking?": [RetrievedForEval("h.pdf", "leave", 0.30), RetrievedForEval("o.txt", "chargers on level -1", 0.25)],
    "capital of France?": [RetrievedForEval("h.pdf", "leave", 0.12)],
}


def fake_search(question: str, k: int):
    return RESULTS[question][:k]


def test_evaluate_aggregates_metrics():
    report = evaluate(QUESTIONS, fake_search, k=2, threshold=0.3)
    assert (report.num_answerable, report.num_unanswerable) == (2, 1)
    assert report.precision_at_k == pytest.approx((0.5 + 0.5) / 2)
    assert report.recall_at_k == 1.0
    assert report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert report.hit_rate == 1.0
    # q2's relevant chunk scored 0.25 < 0.3: retrieved, but would NOT reach the LLM.
    assert report.answerable_coverage == pytest.approx(0.5)
    assert report.unanswerable_rejected == 1.0
    q2 = next(r for r in report.per_question if r.id == "q2")
    assert (q2.relevant_ranks, q2.best_relevant_similarity, q2.passes_threshold) == ([2], 0.25, False)


def test_unanswerable_question_that_passes_threshold_is_not_rejected():
    report = evaluate([EvalQuestion("na", "capital of France?", [])], fake_search, k=1, threshold=0.1)
    assert report.unanswerable_rejected == 0.0


def test_questions_about_unindexed_documents_are_skipped():
    report = evaluate(QUESTIONS, fake_search, k=2, threshold=0.3, indexed_filenames={"h.pdf"})
    assert report.num_skipped == 1 and report.num_answerable == 1
    assert report.recall_at_k == 1.0  # skipped questions don't count as failures


# --- Evaluation set -----------------------------------------------------------------------------------

def test_bundled_eval_set_loads():
    questions = load_eval_set(DEFAULT_EVAL_SET)
    assert len(questions) >= 30
    assert sum(not q.answerable for q in questions) >= 5
    assert len({q.id for q in questions}) == len(questions)  # unique ids


@pytest.mark.parametrize("data", [{}, {"questions": []}, {"questions": [{"id": "x"}]}])
def test_invalid_eval_sets(data):
    with pytest.raises(EvaluationSetError):
        parse_eval_set(data)


def test_missing_eval_set_file(tmp_path):
    with pytest.raises(EvaluationSetError):
        load_eval_set(tmp_path / "nope.json")


# --- API ----------------------------------------------------------------------------------------------------

def test_run_endpoint_with_custom_questions(client):
    client.post("/api/documents/upload", files={"file": ("leave.txt", make_txt("Annual leave is 27 days per year."))})
    body = client.post("/api/evaluation/run", json={
        "k": 3,
        "questions": [
            {"id": "leave", "question": "annual leave days per year", "evidence": [{"filename": "leave.txt", "contains": "27 days"}]},
            {"id": "other", "question": "parking", "evidence": [{"filename": "not_uploaded.pdf", "contains": "x"}]},
            {"id": "na", "question": "quantum chromodynamics lattice", "evidence": []},
        ],
    }).json()
    assert (body["k"], body["similarity_threshold"]) == (3, 0.3)   # threshold from current settings
    assert (body["num_answerable"], body["num_skipped"], body["num_unanswerable"]) == (1, 1, 1)
    assert body["recall_at_k"] == 1.0 and body["mrr"] == 1.0
    assert body["unanswerable_rejected"] == 1.0


def test_run_endpoint_default_set_skips_unindexed_corpus(client):
    body = client.post("/api/evaluation/run", json={}).json()
    assert body["num_skipped"] == body["num_questions"] - body["num_unanswerable"]
