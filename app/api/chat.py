import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Conversation, Message
from app.db.session import get_db
from app.api.schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()
limiter = Limiter(key_func=get_remote_address)


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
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

    conversation = None
    if payload.conversation_id:
        conversation = db.get(Conversation, payload.conversation_id)

    if conversation is None:
        conversation = Conversation(title=message[:60])
        db.add(conversation)
        db.flush()

    db.add(Message(conversation_id=conversation.id, role="user", content=message))

    result = await pipeline.run(message)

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
