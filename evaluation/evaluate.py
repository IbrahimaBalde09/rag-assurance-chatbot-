"""Évaluation quantitative du pipeline RAG.

Mesure :
- précision du routeur de domaine
- recall@k du retriever (le retriever a-t-il remonté une source pertinente ?)
- (optionnel, --with-generation) qualité de la réponse générée, jugée par un
  LLM ("LLM-as-judge") sur une échelle 1-5 en fidélité au contexte.

Usage :
    python -m evaluation.evaluate
    python -m evaluation.evaluate --with-generation   # nécessite OPENAI_API_KEY, fait de vrais appels API

Produit evaluation/report.json et affiche un résumé lisible.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings  # noqa: E402
from app.rag.pipeline import RAGPipeline  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from app.rag.router import DomainRouter  # noqa: E402

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
REPORT_PATH = Path(__file__).parent / "report.json"

JUDGE_PROMPT = """Tu es un évaluateur strict. On te donne une question, un contexte documentaire, et une réponse générée par un chatbot.
Note la fidélité de la réponse au contexte sur une échelle de 1 à 5 :
5 = entièrement fondée sur le contexte, aucune invention
3 = partiellement fondée, quelques éléments non vérifiables
1 = largement inventée ou hors sujet

Réponds uniquement avec un chiffre entier de 1 à 5, sans autre texte.

Question : {query}
Contexte : {context}
Réponse générée : {answer}
"""


def load_dataset() -> list[dict]:
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def evaluate_routing(dataset: list[dict], router: DomainRouter) -> dict:
    correct = 0
    errors = []
    for item in dataset:
        predicted = router.detect_domain(item["query"])
        if predicted == item["expected_domain"]:
            correct += 1
        else:
            errors.append({"id": item["id"], "query": item["query"],
                            "expected": item["expected_domain"], "predicted": predicted})
    return {"accuracy": round(correct / len(dataset), 3), "errors": errors}


def evaluate_retrieval(dataset: list[dict], retriever: Retriever, router: DomainRouter, top_k: int = 5) -> dict:
    hits = 0
    evaluable = 0
    misses = []

    for item in dataset:
        if not item["expected_sources"]:
            continue  # questions hors périmètre : rien à retrouver
        evaluable += 1

        domain = router.detect_domain(item["query"])
        results = retriever.search(item["query"], domain=domain, top_k=top_k)
        retrieved_sources = {r["source"] for r in results}

        if retrieved_sources & set(item["expected_sources"]):
            hits += 1
        else:
            misses.append({
                "id": item["id"], "query": item["query"],
                "expected": item["expected_sources"], "retrieved": sorted(retrieved_sources),
            })

    recall_at_k = round(hits / evaluable, 3) if evaluable else None
    return {"recall_at_k": recall_at_k, "k": top_k, "n_evaluable": evaluable, "misses": misses}


async def evaluate_generation(dataset: list[dict], pipeline: RAGPipeline) -> dict:
    from openai import AsyncOpenAI

    settings = get_settings()
    judge = AsyncOpenAI(api_key=settings.openai_api_key)

    scores = []
    details = []

    for item in dataset:
        result = await pipeline.run(item["query"])
        if not result["used_context"]:
            continue  # on ne juge que les réponses fondées sur du contexte

        context = "\n".join(s["text"] for s in result["sources"])
        judge_response = await judge.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                query=item["query"], context=context, answer=result["answer"])}],
            temperature=0,
        )
        try:
            score = int(judge_response.choices[0].message.content.strip()[0])
        except (ValueError, IndexError):
            score = None

        scores.append(score)
        details.append({"id": item["id"], "query": item["query"], "faithfulness_score": score})

    valid_scores = [s for s in scores if s is not None]
    avg_score = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
    return {"average_faithfulness": avg_score, "n_judged": len(valid_scores), "details": details}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-generation", action="store_true",
                         help="Évalue aussi la qualité de génération (appels OpenAI réels)")
    args = parser.parse_args()

    settings = get_settings()
    dataset = load_dataset()
    router = DomainRouter()
    retriever = Retriever(vectorstore_dir=settings.vectorstore_dir, embedding_model=settings.embedding_model)

    report = {
        "n_questions": len(dataset),
        "routing": evaluate_routing(dataset, router),
        "retrieval": evaluate_retrieval(dataset, retriever, router, top_k=settings.top_k),
    }

    if args.with_generation:
        pipeline = RAGPipeline(settings)
        report["generation"] = asyncio.run(evaluate_generation(dataset, pipeline))

    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Routing accuracy : {report['routing']['accuracy']*100:.1f}%")
    print(f"Retrieval recall@{report['retrieval']['k']} : "
          f"{report['retrieval']['recall_at_k']*100:.1f}% "
          f"({report['retrieval']['n_evaluable']} questions évaluables)")
    if "generation" in report:
        print(f"Fidélité moyenne (LLM-as-judge, /5) : {report['generation']['average_faithfulness']}")
    print(f"\nRapport détaillé : {REPORT_PATH}")


if __name__ == "__main__":
    main()
