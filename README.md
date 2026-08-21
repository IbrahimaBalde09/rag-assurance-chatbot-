# Chatbot IA Assurance — RAG en production

Chatbot spécialisé en assurance, banque et immobilier, construit sur un pipeline **RAG (Retrieval-Augmented Generation)** : recherche vectorielle sur une base documentaire propriétaire (FAISS + sentence-transformers) combinée à un LLM (OpenAI `gpt-4o-mini`) pour générer des réponses fondées sur les documents plutôt que sur les seules connaissances générales du modèle.

Ce projet a été reconstruit à partir d'un prototype initial pour répondre à des standards d'ingénierie : architecture testée, pipeline reproductible, évaluation quantitative, déploiement containerisé et CI/CD.

## Sommaire

- [Architecture](#architecture)
- [Pourquoi ces choix techniques](#pourquoi-ces-choix-techniques)
- [Démarrage rapide](#démarrage-rapide)
- [Évaluation du RAG](#évaluation-du-rag)
- [Tests](#tests)
- [Déploiement](#déploiement)
- [Limites connues et pistes d'amélioration](#limites-connues-et-pistes-damélioration)

## Architecture

```
┌─────────────┐      ┌──────────────┐      ┌────────────────┐      ┌─────────────┐
│  Frontend   │─────▶│  FastAPI     │─────▶│  RAG Pipeline  │─────▶│   OpenAI    │
│ (HTML/JS)   │      │  /api/chat   │      │                │      │  gpt-4o-mini│
└─────────────┘      └──────┬───────┘      │ 1. DomainRouter│      └─────────────┘
                             │              │ 2. Retriever   │
                      ┌──────▼───────┐      │    (FAISS)     │
                      │  SQLAlchemy  │      │ 3. Generator   │
                      │  (historique)│      └────────────────┘
                      └──────────────┘
```

**Flux d'une requête** :
1. Le `DomainRouter` classifie la question par domaine (auto / santé / habitation / banque-immobilier / général) — heuristique par mots-clés, précision mesurée à 90% sur le jeu de test (voir [Évaluation](#évaluation-du-rag)).
2. Le `Retriever` cherche les passages les plus pertinents dans l'index FAISS, filtrés par domaine.
3. Si le meilleur score de similarité dépasse un seuil (`MIN_RELEVANCE_SCORE`), le `Generator` produit une réponse fondée sur ce contexte documentaire. Sinon, il bascule sur une réponse générale prudente, en le signalant explicitement à l'utilisateur.
4. La conversation (questions, réponses, sources, métriques de latence/coût) est persistée en base pour permettre l'historique et l'analyse a posteriori.

### Structure du dépôt

```
app/
  core/        # configuration (pydantic-settings), logging structuré
  rag/         # routeur, retriever FAISS, générateur OpenAI, orchestration
  db/          # modèles SQLAlchemy (conversations, messages)
  api/         # endpoints FastAPI (/chat, /health)
  main.py      # point d'entrée FastAPI
ingestion/     # chargement, découpage (chunking token-aware), construction de l'index
evaluation/    # jeu de données de référence + script de mesure de qualité
tests/         # tests unitaires et d'intégration (pytest)
static/        # frontend (HTML/CSS/JS vanilla)
data/raw/      # corpus documentaire source (.txt)
```

## Pourquoi ces choix techniques

| Choix | Alternative envisagée | Justification |
|---|---|---|
| FastAPI | Django (version initiale) | API asynchrone, validation Pydantic native, docs OpenAPI auto-générées ; Django apporte un ORM et un admin qui n'étaient pas utilisés ici |
| FAISS `IndexFlatIP` | Base vectorielle managée (Pinecone, Weaviate) | Corpus de taille modeste : un index en mémoire suffit et évite une dépendance externe payante. À reconsidérer si le corpus dépasse ~100k chunks |
| Chunking par phrases + tiktoken | Découpage brut par caractères (version initiale) | Évite de couper une phrase en deux ; le compte en tokens est cohérent avec la limite de contexte du LLM utilisé |
| Routeur par mots-clés | Classifieur ML | Rapide, sans dépendance, et suffisant vu la faible taille du corpus — sa précision est mesurée et documentée plutôt que supposée |
| SQLite (dev) / Postgres (prod recommandé) | — | Bascule automatique via `DATABASE_URL`, aucun changement de code nécessaire |

## Démarrage rapide

### Local (sans Docker)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
cp .env.example .env                # puis renseignez OPENAI_API_KEY

make install-dev
make build-index                    # construit l'index FAISS à partir de data/raw/
make run                            # démarre sur http://localhost:8000
```

### Avec Docker

```bash
cp .env.example .env                # puis renseignez OPENAI_API_KEY
export OPENAI_API_KEY=sk-...
docker compose up --build
```

L'API est documentée automatiquement sur `/api/docs` (Swagger UI).

## Évaluation du RAG

Un chatbot qui "a l'air de marcher" n'est pas un chatbot évalué. Le script `evaluation/evaluate.py` mesure objectivement deux axes sur un jeu de 20 questions de référence (`evaluation/golden_dataset.json`) :

```bash
make evaluate              # précision du routage + recall du retriever (rapide, gratuit)
make evaluate-full         # + qualité de génération jugée par LLM (fait des appels OpenAI réels)
```

**Résultat mesuré sur le corpus actuel** (routage, calculable sans clé API) :

| Métrique | Valeur |
|---|---|
| Précision du routeur de domaine | **90%** (18/20) |
| Recall@5 du retriever | à calculer via `make evaluate` (nécessite le téléchargement du modèle d'embeddings) |

Les 2 erreurs de routage identifiées (`"garantie catastrophes naturelles"` classé `general` au lieu de `habitation`, `"délai pour déclarer un vol"` classé `habitation` au lieu de `general`) sont documentées dans le rapport et illustrent la limite connue de l'approche par mots-clés sur des formulations indirectes.

Le rapport complet (`evaluation/report.json`) liste les questions en échec avec le domaine/les sources attendues vs obtenues, pour guider les itérations (enrichissement du corpus, ajustement des mots-clés, etc.).

## Tests

```bash
make test     # pytest — unitaires (splitter, router, retriever) + intégration (API FastAPI)
make lint     # ruff
```

Couverture : découpage de texte, routage par domaine, recherche vectorielle, orchestration du pipeline (avec mock du LLM pour ne pas dépendre du réseau/coût en CI), endpoints API (santé, chat, persistance de conversation, gestion des erreurs).

La CI GitHub Actions (`.github/workflows/ci.yml`) lance lint + tests + build Docker à chaque push/PR sur `main`.

## Déploiement

Le projet est containerisé (`Dockerfile` multi-stage, image construite avec l'index déjà bâti — le conteneur démarre prêt à l'emploi).

### Render (recommandé pour une démo)

1. Connectez le dépôt GitHub sur [render.com](https://render.com).
2. Render détecte `render.yaml` (Blueprint) automatiquement.
3. Renseignez `OPENAI_API_KEY` dans le dashboard (secret, jamais dans le fichier de config).
4. Déploiement automatique à chaque push sur `main`.

### Railway

```bash
railway login
railway init
railway up
railway variables set OPENAI_API_KEY=sk-...
```

Railway détecte le `Dockerfile` automatiquement.

### Reconstruire l'index en production

L'index est construit **au moment du build de l'image Docker** (`RUN python -m ingestion.build_index`). Pour mettre à jour le corpus documentaire :
1. Modifiez/ajoutez des fichiers dans `data/raw/`.
2. Commitez et poussez — la CI rebuild l'image, qui reconstruit l'index avec le nouveau corpus.

## Limites connues et pistes d'amélioration

Documentées explicitement plutôt que cachées — c'est ce qui distingue un projet d'ingénierie d'une démo :

- **Corpus modeste** (12 documents, ~50 chunks) : suffisant pour valider l'architecture, pas pour un usage réel à grande échelle. Prochaine étape : ingestion de vrais documents contractuels (PDF), avec OCR si nécessaire.
- **Routeur par mots-clés** : 90% de précision sur le jeu de test, mais fragile sur des formulations indirectes ou de l'ambiguïté inter-domaines. Piste : classifieur léger entraîné sur les embeddings des questions.
- **Pas de mémoire conversationnelle dans le pipeline RAG** : chaque question est traitée indépendamment (l'historique est stocké mais pas réinjecté dans le prompt). Piste : reformulation de la question à partir de l'historique avant retrieval (technique de "query rewriting").
- **Authentification absente** : l'API est protégée par rate limiting mais pas par authentification utilisateur. À ajouter avant un déploiement public à grande échelle (API key, OAuth, ou JWT selon le cas d'usage).
- **Pas de cache de réponses** : chaque requête refait un appel LLM complet. Un cache sémantique (questions similaires) réduirait la latence et le coût.
- **`IndexFlatIP` non scalable au-delà de quelques centaines de milliers de vecteurs** : migrer vers `IndexIVFFlat` ou une base vectorielle managée si le corpus grossit significativement.

## Historique

Ce projet est une refonte d'un prototype initial (Django + Streamlit + double implémentation RAG non branchée à l'UI). Voir les choix d'architecture ci-dessus pour le détail des arbitrages.
