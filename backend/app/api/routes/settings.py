"""Settings endpoints: read and change the runtime-tunable retrieval settings."""

from fastapi import APIRouter

from app.api.dependencies import DbDep, SettingsDep
from app.core.config import Settings
from app.models.schemas import (
    EmbeddingInfo,
    ErrorResponse,
    LLMInfo,
    RetrievalSettings,
    RetrievalSettingsUpdate,
    SettingsResponse,
)
from app.services import embedding_service, settings_service

router = APIRouter(prefix="/settings", tags=["settings"])


def _build_response(retrieval: RetrievalSettings, settings: Settings) -> SettingsResponse:
    loaded = embedding_service.is_model_loaded(settings.embedding_model_name, settings.embedding_device)
    # Only describe the model if it's already loaded — this endpoint must not
    # trigger a multi-second model load.
    info = (
        embedding_service.get_model_info(settings.embedding_model_name, settings.embedding_device)
        if loaded
        else {}
    )
    return SettingsResponse(
        retrieval=retrieval,
        defaults=settings_service.default_retrieval_settings(settings),
        embedding=EmbeddingInfo(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
            loaded=loaded,
            dimensions=info.get("dimensions"),
            max_seq_length=info.get("max_seq_length"),
        ),
        llm=LLMInfo(
            provider=settings.llm_provider,
            model=settings.openai_model,
            configured=settings.llm_configured,
        ),
    )


@router.get("", response_model=SettingsResponse)
def get_settings(db: DbDep, settings: SettingsDep) -> SettingsResponse:
    return _build_response(settings_service.get_retrieval_settings(db, settings), settings)


@router.put("", response_model=SettingsResponse, responses={422: {"model": ErrorResponse}})
def update_settings(update: RetrievalSettingsUpdate, db: DbDep, settings: SettingsDep) -> SettingsResponse:
    """Change some settings; omitted fields keep their current value."""
    return _build_response(settings_service.update_retrieval_settings(db, settings, update), settings)


@router.post("/reset", response_model=SettingsResponse)
def reset_settings(db: DbDep, settings: SettingsDep) -> SettingsResponse:
    """Forget all overrides and go back to the .env defaults."""
    return _build_response(settings_service.reset_retrieval_settings(db, settings), settings)
