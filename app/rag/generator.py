"""Génération de réponse via l'API OpenAI, avec et sans contexte documentaire."""
from openai import AsyncOpenAI

from app.rag.prompts import CONTEXT_ANSWER_TEMPLATE, GENERAL_ANSWER_TEMPLATE, SYSTEM_PROMPT


class LLMUnavailableError(RuntimeError):
    """Le LLM n'a pas pu répondre (clé absente, quota, timeout, panne réseau)."""


class ResponseGenerator:
    def __init__(self, api_key: str, model: str, max_tokens: int = 700, timeout: float = 30.0):
        # La clé reste côté serveur : elle n'est jamais renvoyée au client ni journalisée.
        self.client = AsyncOpenAI(api_key=api_key or "missing-key", timeout=timeout, max_retries=1)
        self.has_api_key = bool(api_key)
        self.model = model
        self.max_tokens = max_tokens

    @staticmethod
    def _format_context(contexts: list[dict]) -> str:
        return "\n\n".join(
            f"Source: {doc['source']}\n"
            f"Domaine: {doc.get('domain', 'general')}\n"
            f"Pertinence: {doc.get('score', 0):.3f}\n"
            f"Contenu: {doc['text']}"
            for doc in contexts
        )

    async def generate_with_context(
        self,
        query: str,
        contexts: list[dict],
        domain: str,
        temperature: float = 0.1,
        history: list[dict] | None = None,
    ) -> tuple[str, dict]:
        user_prompt = CONTEXT_ANSWER_TEMPLATE.format(
            query=query, domain=domain, context_text=self._format_context(contexts)
        )
        return await self._call(user_prompt, temperature, history)

    async def generate_general(
        self, query: str, domain: str, temperature: float = 0.3, history: list[dict] | None = None
    ) -> tuple[str, dict]:
        user_prompt = GENERAL_ANSWER_TEMPLATE.format(query=query, domain=domain)
        return await self._call(user_prompt, temperature, history)

    async def _call(self, user_prompt: str, temperature: float, history: list[dict] | None) -> tuple[str, dict]:
        if not self.has_api_key:
            raise LLMUnavailableError("OPENAI_API_KEY non configurée")

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Mémoire conversationnelle : les derniers échanges sont réinjectés
        # pour que les questions de suivi ("et pour un locataire ?") soient comprises.
        for turn in history or []:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_prompt})

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as exc:  # APIError, timeout, réseau...
            raise LLMUnavailableError(type(exc).__name__) from exc

        answer = (response.choices[0].message.content or "").strip()
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
            "completion_tokens": response.usage.completion_tokens if response.usage else None,
            "total_tokens": response.usage.total_tokens if response.usage else None,
        }
        return answer, usage
