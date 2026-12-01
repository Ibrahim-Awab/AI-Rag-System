"""
Retrieval experiment: which chunk size / overlap / threshold works best?

For every chunk configuration, the evaluation corpus is indexed into a
TEMPORARY ChromaDB folder (your real data is never touched), then every
question of the evaluation set is retrieved and scored.

    cd backend
    python evaluation/build_corpus.py            # once
    python scripts/evaluate.py                   # default grid
    python scripts/evaluate.py --configs 300:50 800:150 --k 5 --details

Output: a table of Precision@K, Recall@K, MRR, hit rate and the threshold
metrics per configuration, then a threshold sweep for the best configuration.
"""

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

from app.core.config import get_settings  # noqa: E402
from app.services import embedding_service, retrieval_service, vector_store_service  # noqa: E402
from app.services.chunking_service import chunk_sections  # noqa: E402
from app.services.evaluation_service import (  # noqa: E402
    DEFAULT_EVAL_SET,
    RetrievedForEval,
    evaluate,
    load_eval_set,
)
from app.services.extraction_service import extract_text  # noqa: E402
from app.services.preprocessing_service import preprocess_sections  # noqa: E402
from app.utils.file_validation import get_file_type  # noqa: E402

CORPUS = Path(__file__).resolve().parents[1] / "evaluation" / "corpus"
DEFAULT_CONFIGS = ["200:30", "300:50", "500:100", "800:150", "1200:200"]


def index_corpus(settings, chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    """Run Phases 2–6 for every corpus file. Returns (chunks, chunks over the model's token limit)."""
    total, truncated = 0, 0
    for path in sorted(CORPUS.iterdir()):
        file_type = get_file_type(path.name)
        sections = preprocess_sections(extract_text(path, file_type).sections, file_type)
        chunks = chunk_sections(
            sections, document_id=path.stem, filename=path.name, file_type=file_type,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        )
        texts = [c.text for c in chunks]
        vectors = embedding_service.embed_texts(texts, model_name=settings.embedding_model_name,
                                                device=settings.embedding_device)
        vector_store_service.add_chunks(chunks, vectors, settings)
        limit = embedding_service.get_model_info(settings.embedding_model_name, settings.embedding_device)["max_seq_length"]
        truncated += sum(n > limit for n in embedding_service.count_tokens(texts, settings.embedding_model_name))
        total += len(chunks)
    return total, truncated


def make_search(settings):
    def search(question: str, k: int) -> list[RetrievedForEval]:
        # Threshold 0: get the full top k; the evaluator applies the threshold itself.
        result = retrieval_service.retrieve(question, settings, top_k=k, similarity_threshold=0.0)
        return [RetrievedForEval(c.filename, c.text, c.similarity) for c in result.candidates]
    return search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="chunk_size:overlap pairs")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None, help="default: SIMILARITY_THRESHOLD from settings")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET)
    parser.add_argument("--details", action="store_true", help="per-question results for the best configuration")
    args = parser.parse_args()

    logging.disable(logging.WARNING)  # keep the output to the tables
    if not CORPUS.is_dir() or not any(CORPUS.iterdir()):
        sys.exit("Evaluation corpus missing — run: python evaluation/build_corpus.py")

    base = get_settings()
    threshold = base.similarity_threshold if args.threshold is None else args.threshold
    questions = load_eval_set(args.eval_set)
    answerable = sum(q.answerable for q in questions)
    print(f"{len(questions)} questions ({answerable} answerable, {len(questions) - answerable} unanswerable), "
          f"k={args.k}, threshold={threshold}, model={base.embedding_model_name}\n")

    rows = []
    with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmp:
        for config in args.configs:
            chunk_size, chunk_overlap = (int(x) for x in config.split(":"))
            settings = base.model_copy(update={
                "chroma_dir": Path(tmp), "chroma_collection_name": f"eval_{chunk_size}_{chunk_overlap}",
                "chroma_persist": False,  # experiment data is thrown away anyway — in-memory is much faster
            })
            started = time.perf_counter()
            chunks, truncated = index_corpus(settings, chunk_size, chunk_overlap)
            report = evaluate(questions, make_search(settings), k=args.k, threshold=threshold)
            rows.append((config, chunks, truncated, report, time.perf_counter() - started))

    header = f"{'size:overlap':>12} {'chunks':>6} {'>256tok':>7} {'P@k':>6} {'R@k':>6} {'MRR':>6} {'hit':>6} {'covered':>8} {'rejected':>8}"
    print(header)
    print("-" * len(header))
    for config, chunks, truncated, r, _ in rows:
        print(f"{config:>12} {chunks:>6} {truncated:>7} {r.precision_at_k:>6.3f} {r.recall_at_k:>6.3f} {r.mrr:>6.3f} "
              f"{r.hit_rate:>6.3f} {r.answerable_coverage:>8.3f} {r.unanswerable_rejected:>8.3f}")
    print("\ncovered  = answerable questions whose relevant chunk passed the threshold")
    print("rejected = unanswerable questions where nothing passed the threshold (higher is better)")

    # Threshold sweep for the configuration with the best MRR (ties -> recall).
    best_config, _, _, best, _ = max(rows, key=lambda row: (row[3].mrr, row[3].recall_at_k))
    good = [q.best_relevant_similarity or 0.0 for q in best.per_question if q.answerable]
    bad = [q.top_similarity or 0.0 for q in best.per_question if not q.answerable]
    print(f"\nThreshold sweep for {best_config} (best MRR):")
    print(f"  best relevant similarity of answerable questions: min {min(good):.3f}, median {sorted(good)[len(good)//2]:.3f}")
    print(f"  top similarity of unanswerable questions:         max {max(bad):.3f}, median {sorted(bad)[len(bad)//2]:.3f}")
    print(f"  {'threshold':>9} {'covered':>8} {'rejected':>8}")
    for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
        covered = sum(s >= t for s in good) / len(good)
        rejected = sum(s < t for s in bad) / len(bad)
        print(f"  {t:>9.2f} {covered:>8.3f} {rejected:>8.3f}")

    if args.details:
        print(f"\nPer question ({best_config}):")
        for q in best.per_question:
            if q.answerable:
                status = f"ranks {q.relevant_ranks or '-'}  best sim {q.best_relevant_similarity or 0:.3f}"
            else:
                status = f"unanswerable  top sim {q.top_similarity or 0:.3f}"
            print(f"  {'✓' if q.passes_threshold != (not q.answerable) else '✗'} {q.id:18} {status}")


if __name__ == "__main__":
    main()
