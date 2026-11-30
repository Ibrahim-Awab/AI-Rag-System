"""
See embeddings for real: tokenisation, the vector itself, and cosine similarity.

    cd backend
    python scripts/embedding_demo.py
    python scripts/embedding_demo.py "Your own question?" "A sentence to compare" "Another one"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable

import numpy as np  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.services import embedding_service  # noqa: E402
from app.utils.vector_math import cosine_distance, cosine_similarity, dot_product, l2_norm  # noqa: E402

DEFAULT_TEXTS = [
    "How many vacation days do I get?",                                        # the "question"
    "Employees are entitled to 25 days of paid annual leave per calendar year.",
    "Unused holiday can be carried over, up to a maximum of five days.",
    "A doctor's note is required after three consecutive days of sick leave.",
    "Parking permits are issued by the facilities team at reception.",
    "The capital of France is Paris.",
]


def main() -> None:
    texts = sys.argv[1:] or DEFAULT_TEXTS
    settings = get_settings()
    model_name = settings.embedding_model_name

    print(f"Loading {model_name} ...")
    info = embedding_service.get_model_info(model_name, settings.embedding_device)
    print(f"dimensions={info['dimensions']}  max_seq_length={info['max_seq_length']} tokens  device={info['device']}\n")

    # 1. Tokenisation
    tokenizer = embedding_service.get_embedding_model(model_name, settings.embedding_device).tokenizer
    ids = tokenizer(texts[1])["input_ids"]
    print("1. TOKENISATION of:", repr(texts[1]))
    print("   tokens:", tokenizer.convert_ids_to_tokens(ids))
    print("   ids:   ", ids, "\n")

    # 2. Embedding
    vectors = embedding_service.embed_texts(texts, model_name=model_name, device=settings.embedding_device)
    print("2. EMBEDDING  shape:", vectors.shape, "dtype:", vectors.dtype)
    print("   first 8 values of the vector for text 2:", [round(float(x), 4) for x in vectors[1][:8]])
    print(f"   L2 norm: {l2_norm(vectors[1]):.6f}  (normalised -> 1.0)\n")

    # 3. Similarity of the first text (the question) to all the others
    query = vectors[0]
    print(f"3. COSINE SIMILARITY to {texts[0]!r}")
    print(f"   {'similarity':>10} {'distance':>9}  text")
    ranked = sorted(range(1, len(texts)), key=lambda i: cosine_similarity(query, vectors[i]), reverse=True)
    for i in ranked:
        print(f"   {cosine_similarity(query, vectors[i]):>10.4f} {cosine_distance(query, vectors[i]):>9.4f}  {texts[i]}")
    print(f"\n   check: cosine == dot product for unit vectors: "
          f"{cosine_similarity(query, vectors[1]):.6f} vs {dot_product(query, vectors[1]):.6f}")


if __name__ == "__main__":
    main()
