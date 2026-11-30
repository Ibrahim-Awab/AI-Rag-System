"""Settings endpoints (runtime knobs) and the retrieval search-debug endpoint."""

from fastapi.testclient import TestClient

from app.main import create_app
from tests.sample_files import make_txt

LONG_TEXT = " ".join(f"Sentence {i} explains part of the leave policy in some detail." for i in range(40))


# --- Settings ------------------------------------------------------------------------------

def test_get_settings_defaults(client):
    body = client.get("/api/settings").json()
    assert body["retrieval"] == {
        "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "similarity_threshold": 0.3,
        "max_context_tokens": 3000, "chat_history_turns": 3,
    }
    assert body["defaults"] == body["retrieval"]
    assert body["embedding"]["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert body["embedding"]["loaded"] is False          # never loads the model just to answer
    assert body["llm"] == {"provider": "openai", "model": "gpt-4o-mini", "configured": False}
    assert "api_key" not in str(body).lower()


def test_partial_update_keeps_other_values(client):
    body = client.put("/api/settings", json={"top_k": 8, "similarity_threshold": 0.45}).json()
    assert body["retrieval"]["top_k"] == 8
    assert body["retrieval"]["similarity_threshold"] == 0.45
    assert body["retrieval"]["chunk_size"] == 800
    assert body["defaults"]["top_k"] == 5
    assert client.get("/api/settings").json()["retrieval"]["top_k"] == 8


def test_settings_survive_restart(settings):
    with TestClient(create_app(settings)) as client:
        client.put("/api/settings", json={"top_k": 9})
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/settings").json()["retrieval"]["top_k"] == 9


def test_merged_values_are_validated_together(client):
    # An overlap of 800 is in range on its own, but not smaller than the current chunk_size (800).
    # The MERGED settings are validated, so it only succeeds together with a larger chunk_size.
    response = client.put("/api/settings", json={"chunk_overlap": 800})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_SETTINGS"
    assert "chunk_overlap must be smaller than chunk_size" in response.json()["error"]["message"]
    assert client.put("/api/settings", json={"chunk_size": 1200, "chunk_overlap": 800}).status_code == 200


def test_out_of_range_and_unknown_fields(client):
    assert client.put("/api/settings", json={"top_k": 0}).json()["error"]["code"] == "INVALID_SETTINGS"
    assert client.put("/api/settings", json={"topk": 3}).json()["error"]["code"] == "VALIDATION_ERROR"
    assert client.get("/api/settings").json()["retrieval"]["top_k"] == 5  # nothing was saved


def test_reset(client):
    client.put("/api/settings", json={"top_k": 12})
    assert client.post("/api/settings/reset").json()["retrieval"]["top_k"] == 5
    assert client.get("/api/settings").json()["retrieval"]["top_k"] == 5


def test_new_chunk_size_applies_to_next_processed_document(client):
    small = client.put("/api/settings", json={"chunk_size": 200, "chunk_overlap": 20})
    assert small.status_code == 200
    doc = client.post("/api/documents/upload", files={"file": ("a.txt", make_txt(LONG_TEXT))}).json()
    doc = client.get(f"/api/documents/{doc['id']}").json()
    assert (doc["chunk_size"], doc["chunk_overlap"]) == (200, 20)
    chunks = client.get(f"/api/documents/{doc['id']}/chunks", params={"limit": 500}).json()["chunks"]
    assert max(c["char_count"] for c in chunks) <= 200


# --- Search debug --------------------------------------------------------------------------------

def upload(client, name, text):
    return client.post("/api/documents/upload", files={"file": (name, make_txt(text))}).json()["id"]


def test_search_returns_ranked_verified_candidates(client):
    upload(client, "leave.txt", "Annual leave is 25 days per year for every employee.")
    upload(client, "parking.txt", "Parking permits are issued at reception.")
    body = client.post("/api/evaluation/search", json={"query": "how many annual leave days", "top_k": 5}).json()
    assert body["top_k"] == 5 and body["similarity_threshold"] == 0.3   # threshold from current settings
    assert body["query_embedding_dimensions"] == 384
    assert len(body["query_embedding_preview"]) == 8
    first, second = body["candidates"]
    assert (first["rank"], first["filename"]) == (1, "leave.txt")
    assert first["similarity"] > second["similarity"]
    for c in body["candidates"]:
        assert abs(c["similarity"] - (1 - c["distance"])) < 1e-5
        assert abs(c["numpy_similarity"] - c["similarity"]) < 1e-4
    assert first["above_threshold"] is True and second["above_threshold"] is False


def test_search_uses_current_settings_and_overrides(client):
    upload(client, "leave.txt", "Annual leave is 25 days per year.")
    client.put("/api/settings", json={"similarity_threshold": 0.9})
    assert client.post("/api/evaluation/search", json={"query": "annual leave"}).json()["similarity_threshold"] == 0.9
    body = client.post("/api/evaluation/search", json={"query": "annual leave", "similarity_threshold": 0.1}).json()
    assert body["similarity_threshold"] == 0.1


def test_search_document_filter(client):
    leave = upload(client, "leave.txt", "Annual leave is 25 days per year.")
    upload(client, "more_leave.txt", "Leave requests go through the portal.")
    body = client.post("/api/evaluation/search", json={"query": "leave", "document_ids": [leave, "unknown-id"]}).json()
    assert body["searched_document_ids"] == [leave]
    assert {c["filename"] for c in body["candidates"]} == {"leave.txt"}


def test_search_validation(client):
    assert client.post("/api/evaluation/search", json={"query": ""}).status_code == 422
    assert client.post("/api/evaluation/search", json={"query": "x", "top_k": 0}).status_code == 422
