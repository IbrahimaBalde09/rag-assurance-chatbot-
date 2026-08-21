"""Génération de réponse via l'API OpenAI, avec et sans contexte documentaire."""
from openai import AsyncOpenAI

from app.rag.prompts import CONTEXT_ANSWER_TEMPLATE, GENERAL_ANSWER_TEMPLATE, SYSTEM_PROMPT


class ResponseGenerator:
    def __init__(self, api_key: str, model: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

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
        self, query: str, contexts: list[dict], domain: str, temperature: float = 0.1
    ) -> tuple[str, dict]:
        user_prompt = CONTEXT_ANSWER_TEMPLATE.format(
            query=query, domain=domain, context_text=self._format_context(contexts)
        )
        return await self._call(user_prompt, temperature)

    async def generate_general(self, query: str, domain: str, temperature: float = 0.3) -> tuple[str, dict]:
        user_prompt = GENERAL_ANSWER_TEMPLATE.format(query=query, domain=domain)
        return await self._call(user_prompt, temperature)

    async def _call(self, user_prompt: str, temperature: float) -> tuple[str, dict]:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )
        answer = response.choices[0].message.content.strip()
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
            "completion_tokens": response.usage.completion_tokens if response.usage else None,
            "total_tokens": response.usage.total_tokens if response.usage else None,
        }
        return answer, usage
