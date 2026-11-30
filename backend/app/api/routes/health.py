"""Health check: is the API up, and are its dependencies usable?"""

from fastapi import APIRouter

from app import __version__
from app.api.dependencies import SettingsDep
from app.db.database import check_db
from app.models.schemas import HealthResponse
from app.services.embedding_service import is_model_loaded
from app.services.vector_store_service import check_vector_store

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: SettingsDep) -> HealthResponse:
    components = {
        "database": "ok" if check_db(settings.sqlite_path) else "error",
        "vector_store": "ok" if check_vector_store(settings) else "error",
        # We only check that a key is present; calling OpenAI here would cost
        # money and add latency to a request the frontend polls.
        "llm": "configured" if settings.llm_configured else "not_configured",
        # Never triggers loading — health must stay fast. "not_loaded" right after
        # startup just means the background warm-up hasn't finished yet.
        "embedding_model": (
            "loaded"
            if is_model_loaded(settings.embedding_model_name, settings.embedding_device)
            else "not_loaded"
        ),
    }
    # A missing LLM key does not make the system unhealthy (uploads and search
    # still work), but a broken database or vector store does.
    status = "degraded" if "error" in components.values() else "ok"
    return HealthResponse(
        status=status,
        version=__version__,
        environment=settings.app_env,
        components=components,
    )
