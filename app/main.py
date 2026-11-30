import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.chat import limiter, router as chat_router
from app.api.health import router as health_router
from app.core.config import BASE_DIR, get_settings
from app.core.logging import log_event, new_request_id, request_id_ctx, setup_logging
from app.db.session import init_db
from app.rag.pipeline import RAGPipeline

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    try:
        app.state.rag_pipeline = RAGPipeline(settings)
        logger.info("rag_pipeline_ready")
    except FileNotFoundError as exc:
        # L'app démarre quand même : /health reste consultable et le message
        # d'erreur est explicite plutôt qu'un crash silencieux au déploiement.
        app.state.rag_pipeline = None
        logger.error("rag_pipeline_unavailable", extra={"extra_fields": {"error": str(exc)}})

    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    # Autorise l'intégration du chatbot en iframe sur le portfolio uniquement.
    "Content-Security-Policy": f"frame-ancestors 'self' {settings.frame_ancestors}".strip(),
}


@app.middleware("http")
async def add_request_id_and_log(request: Request, call_next):
    rid = new_request_id()
    token = request_id_ctx.set(rid)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled_exception", extra={"extra_fields": {"path": request.url.path}})
        return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur"})
    finally:
        request_id_ctx.reset(token)

    duration_ms = round((time.perf_counter() - t0) * 1000, 1)
    response.headers["X-Request-ID"] = rid
    for header, value in SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)
    log_event(
        logger, logging.INFO, "http_request",
        method=request.method, path=request.url.path,
        status_code=response.status_code, duration_ms=duration_ms,
    )
    return response


app.include_router(health_router, prefix="/api")
app.include_router(chat_router, prefix="/api")

static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(static_dir / "index.html"))
