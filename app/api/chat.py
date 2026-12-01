import logging
import threading
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import ChatRequest, ChatResponse
from app.core.config import get_settings
from app.db.models import Conversation, Message
from app.db.session import get_db
from app.rag.generator import LLMUnavailableError

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()

# get_remote_address lit request.client.host : uvicorn est lancé avec
# --proxy-headers pour que ce soit l'IP réelle du visiteur et non celle du
# reverse proxy de l'hébergeur (sinon tous les visiteurs partageraient la même limite).
limiter = Limiter(key_func=get_remote_address)


class DailyQuota:
    """Plafond global de requêtes LLM par jour (UTC), pour borner le coût d'une démo publique."""

    def __init__(self, limit: int):
        self.limit = limit
        self._day = None
        self._count = 0
        self._lock = threading.Lock()

    def try_consume(self) -> bool:
        today = datetime.now(UTC).date()
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.limit:
                return False
            self._count += 1
            return True


daily_quota = DailyQuota(settings.daily_request_limit)


def _load_history(db: Session, conversation_id: str, turns: int) -> list[dict]:
    if turns <= 0:
        return []
    rows = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(turns * 2)
    ).all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)]


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute;{settings.rate_limit_per_day}/day")
async def chat(request: Request, payload: ChatRequest, db: Session = Depends(get_db)):
    pipeline = request.app.state.rag_pipeline
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Le pipeline RAG n'est pas initialisé (index vectoriel manquant). "
            "Lancez : python -m ingestion.build_index",
        )

    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message vide")

    if not daily_quota.try_consume():
        raise HTTPException(
            status_code=429,
            detail="La démo a atteint son quota quotidien de questions. Revenez demain !",
        )

    conversation = None
    history: list[dict] = []
    if payload.conversation_id:
        conversation = db.get(Conversation, payload.conversation_id)

    if conversation is None:
        conversation = Conversation(title=message[:60])
        db.add(conversation)
        db.flush()
    else:
        history = _load_history(db, conversation.id, settings.history_turns)

    try:
        result = await pipeline.run(message, history=history)
    except LLMUnavailableError as exc:
        logger.error("llm_unavailable", extra={"extra_fields": {"error": str(exc)}})
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Le service de génération est momentanément indisponible. Réessayez dans un instant.",
        ) from exc

    db.add(Message(conversation_id=conversation.id, role="user", content=message))
    db.add(
        Message(
            conversation_id=conversation.id,
            role="assistant",
            content=result["answer"],
            domain=result["domain"],
            sources=result["sources"],
            metrics=result["metrics"],
        )
    )
    db.commit()

    return ChatResponse(
        conversation_id=conversation.id,
        answer=result["answer"],
        domain=result["domain"],
        used_context=result["used_context"],
        sources=result["sources"],
        metrics=result["metrics"],
    )
