from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.api.schemas import HealthResponse

router = APIRouter()
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    return HealthResponse(
        status="ok",
        environment=settings.environment,
        index_loaded=getattr(request.app.state, "rag_pipeline", None) is not None,
        # Indique seulement si une clé est présente — jamais sa valeur.
        llm_configured=bool(settings.openai_api_key),
    )
