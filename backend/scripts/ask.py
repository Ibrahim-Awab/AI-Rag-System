"""
Ask a question against the indexed documents and watch every RAG step:
retrieval -> context -> prompt -> LLM answer -> citations.

    cd backend
    python scripts/ask.py "How many vacation days do I get?"
    python scripts/ask.py "How many vacation days do I get?" --show-prompt
    python scripts/ask.py "Can I work from home?" --top-k 8 --threshold 0.25

Without OPENAI_API_KEY it still shows retrieval, context and the prompt that
WOULD be sent, then stops before the LLM call.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

from app.core.config import get_settings  # noqa: E402
from app.core.exceptions import AppError  # noqa: E402
from app.db.database import get_connection, init_db  # noqa: E402
from app.services import retrieval_service, settings_service  # noqa: E402
from app.services.context_service import build_context  # noqa: E402
from app.services.generation_service import build_messages, generate_answer  # noqa: E402
from app.services.llm_service import get_llm_provider  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 20} {title} {'=' * (58 - len(title))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--show-prompt", action="store_true", help="print the full messages sent to the LLM")
    args = parser.parse_args()

    settings = get_settings()
    init_db(settings.sqlite_path)
    connection = get_connection(settings.sqlite_path)
    runtime = settings_service.get_retrieval_settings(connection, settings)
    top_k = args.top_k or runtime.top_k
    threshold = runtime.similarity_threshold if args.threshold is None else args.threshold

    try:
        rule("1. RETRIEVAL")
        result = retrieval_service.retrieve(args.question, settings, top_k=top_k, similarity_threshold=threshold)
        print(f"top_k={top_k} threshold={threshold}")
        for c in result.candidates:
            verdict = "PASS" if c.above_threshold else "drop"
            print(f"  {c.similarity:.4f} {verdict} {c.filename} chunk {c.chunk_index}: {c.text[:70]!r}")
        if not result.candidates:
            print("  (no indexed documents — upload some first)")

        rule("2. CONTEXT")
        context = build_context(result.chunks, runtime.max_context_tokens, model=settings.openai_model)
        print(f"{len(context.sources)} sources, {context.token_count} tokens "
              f"(budget {runtime.max_context_tokens}), duplicates dropped: {context.dropped_duplicates}")
        for source in context.sources:
            print(f"  [Source {source.number}] {source.label}")

        provider = get_llm_provider(settings)
        if args.show_prompt or not provider.is_configured():
            rule("3. PROMPT (messages sent to the LLM)")
            if context.is_empty:
                print("(nothing passed the threshold -> the LLM is NOT called; the fixed not-found answer is returned)")
            else:
                for message in build_messages(args.question, context):
                    print(f"--- {message['role']} ---\n{message['content']}\n")

        if not provider.is_configured() and not context.is_empty:
            print("\nOPENAI_API_KEY is not set in backend/.env — stopping before the LLM call.")
            return

        rule("4. ANSWER")
        generated = generate_answer(
            args.question, result.chunks, provider, settings, max_context_tokens=runtime.max_context_tokens
        )
        print(generated.answer)
        if generated.llm_result:
            r = generated.llm_result
            print(f"\n(model={r.model} prompt_tokens={r.prompt_tokens} completion_tokens={r.completion_tokens} "
                  f"latency={r.latency_ms} ms; cited sources: {generated.cited_sources or 'none'})")
        else:
            print("\n(LLM not called — nothing relevant was retrieved)")
    except AppError as exc:
        sys.exit(f"\nError [{exc.code}]: {exc.message}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
