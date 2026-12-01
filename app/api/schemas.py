from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None


class SourceOut(BaseModel):
    source: str
    chunk_id: int | None
    domain: str
    score: float


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    domain: str
    used_context: bool
    sources: list[SourceOut]
    metrics: dict


class HealthResponse(BaseModel):
    status: str
    environment: str
    index_loaded: bool
    llm_configured: bool
