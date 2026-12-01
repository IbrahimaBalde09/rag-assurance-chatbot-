"""Orchestration du pipeline RAG : routage -> retrieval -> génération.

Un seul point de vérité pour la logique RAG (avant : dupliquée entre
`rag/` et `core/`, et court-circuitée dans les vues Django).
"""
import logging
import time

from app.core.config import Settings
from app.rag.generator import ResponseGenerator
from app.rag.retriever import Retriever
from app.rag.router import DomainRouter

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.router = DomainRouter()
        self.retriever = Retriever(
            vectorstore_dir=settings.vectorstore_dir,
            embedding_model=settings.embedding_model,
        )
        self.generator = ResponseGenerator(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    @staticmethod
    def build_retrieval_query(query: str, history: list[dict] | None) -> str:
        """Enrichit une question de suivi courte avec la question précédente.

        "Et pour un locataire ?" seul ne retrouve rien de pertinent ; combiné à
        la question précédente ("Que couvre l'assurance habitation ?"), si.
        """
        if not history or len(query.split()) >= 10:
            return query
        previous_user = [t["content"] for t in history if t["role"] == "user"]
        if not previous_user:
            return query
        return f"{previous_user[-1]} {query}"

    async def run(self, query: str, history: list[dict] | None = None) -> dict:
        t0 = time.perf_counter()

        retrieval_query = self.build_retrieval_query(query, history)
        domain = self.router.detect_domain(query)
        if domain == "general" and retrieval_query != query:
            domain = self.router.detect_domain(retrieval_query)
        retrieved_docs = self.retriever.search(
            query=retrieval_query, domain=domain, top_k=self.settings.top_k
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

        best_score = retrieved_docs[0]["score"] if retrieved_docs else 0.0
        used_context = bool(retrieved_docs) and best_score >= self.settings.min_relevance_score

        t1 = time.perf_counter()
        if used_context:
            answer, usage = await self.generator.generate_with_context(
                query=query,
                contexts=retrieved_docs,
                domain=domain,
                temperature=self.settings.llm_temperature_context,
                history=history,
            )
        else:
            answer, usage = await self.generator.generate_general(
                query=query,
                domain=domain,
                temperature=self.settings.llm_temperature_general,
                history=history,
            )
        generation_ms = round((time.perf_counter() - t1) * 1000, 1)

        result = {
            "query": query,
            "domain": domain,
            "answer": answer,
            "sources": retrieved_docs,
            "used_context": used_context,
            "best_score": best_score,
            "metrics": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_ms": retrieval_ms + generation_ms,
                **usage,
            },
        }

        logger.info(
            "rag_query_processed",
            extra={
                "extra_fields": {
                    "domain": domain,
                    "used_context": used_context,
                    "best_score": round(best_score, 3),
                    "n_sources": len(retrieved_docs),
                    "total_ms": result["metrics"]["total_ms"],
                    "total_tokens": usage.get("total_tokens"),
                }
            },
        )

        return result
