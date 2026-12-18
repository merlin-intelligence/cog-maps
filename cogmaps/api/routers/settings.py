"""The user's settings (LLM, embedding device, Qdrant endpoint) and the services' status."""
from __future__ import annotations

from fastapi import APIRouter

from cogmaps.api.deps import CurrentSession, session_settings
from cogmaps.api.deps import is_admin as deps_is_admin
from cogmaps.api.errors import ApiError
from cogmaps.api.schemas import (
    ErrorResponse,
    ProviderInfo,
    QdrantSettings,
    ServiceStatus,
    Settings,
    SettingsUpdate,
)
from cogmaps.services import backend
from cogmaps.services.settings import (
    PROVIDERS,
    SettingsError,
    UserSettings,
    detect_devices,
    models_for,
    provider_label,
    provider_ready,
    update_user_settings,
)

router = APIRouter(tags=["settings"], responses={401: {"model": ErrorResponse}})


def _settings_view(settings: UserSettings, *, is_admin: bool) -> Settings:
    providers = [
        ProviderInfo(id=p, label=provider_label(p), models=models_for(p), ready=provider_ready(p))
        for p in PROVIDERS
    ]
    current = next(p for p in providers if p.id == settings.llm_provider)
    return Settings(
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        llm_ready=current.ready and settings.llm_model in current.models,
        providers=providers,
        device=settings.device,
        devices=detect_devices(),
        qdrant=QdrantSettings(host=settings.qdrant_host, port=settings.qdrant_port, editable=is_admin),
    )


@router.get("/settings", response_model=Settings)
def get_settings(session: CurrentSession) -> Settings:
    return _settings_view(session_settings(session), is_admin=deps_is_admin(session))


@router.patch("/settings", response_model=Settings, responses={400: {"model": ErrorResponse}})
def update_settings(body: SettingsUpdate, session: CurrentSession) -> Settings:
    is_admin = deps_is_admin(session)
    try:
        updated = update_user_settings(
            session_settings(session),
            **body.model_dump(exclude_unset=True),
            can_change_qdrant=is_admin,
        )
    except SettingsError as e:
        raise ApiError(400, "invalid_settings", str(e)) from e
    session.data["settings"] = updated
    return _settings_view(updated, is_admin=is_admin)


@router.get("/status", response_model=ServiceStatus)
def service_status(session: CurrentSession) -> ServiceStatus:
    settings = session_settings(session)
    return ServiceStatus(
        qdrant=backend.qdrant_reachable(settings.qdrant_host, settings.qdrant_port),
        oxigraph=backend.oxigraph_reachable(),
    )
