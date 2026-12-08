# Harvest House: Menu and Allergen RAG Assistant

A retrieval-augmented chatbot that answers restaurant customers' questions about dishes, ingredients, prices and allergens. Every answer is grounded in the restaurant's own recipe data. When the data does not cover a question, the bot says so and sends the customer to staff.

Built to show a production-minded RAG pattern: safety rules first, a human review gate on the data, and a repeatable accuracy test.

> **Demo data notice:** the 109 recipes in `recipes/` are sample data. Ingredients and allergen tags were AI-generated from typical Indian-restaurant patterns and have not been chef-approved. Do not use this data for real allergy decisions. See [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## What it does

- Answers questions like "Which biryanis are nut-free?" or "Does butter chicken contain dairy?" in 2 to 4 sentences.
- Tracks the US FDA top 9 allergens and always surfaces cross-contamination notes.
- Refuses medical advice and anything outside the menu database, using fixed refusal wording.
- Cites at most one source from a small allowlist of government health sites.
- Serves a menu page and chat widget (`frontend/index.html`) through a FastAPI backend.

## Architecture

```
 Recipe JSON files (recipes/)
        |  verified == true only
        v
  ingest.py --> OpenAI text-embedding-3-small --> ChromaDB (chroma_db/)
                                                      ^
 Customer question --> server.py (FastAPI /ask)       | top-5 similarity search
        |                                             |
        v                                             |
     rag.py: embed question ---------------------------
        |
        v
  Claude (claude-haiku-4-5) + 12-rule safety system prompt + retrieved recipes
        |
        v
  Grounded answer + list of retrieved dishes
```

Design choices:

- **One document per dish.** Each recipe is turned into one text passage (name, price, description, ingredients, allergens, may-contain, diet tags, prep notes). Dishes are short and self-contained, so splitting them further would separate an allergen from its dish.
- **Verification gate.** `ingest.py` embeds only recipes with `"verified": true`. A chef review loop (`build_chef_review.py` then `apply_chef_review.py`) flips that flag.
- **Safety lives in the prompt and is tested.** `rag.py` holds the system prompt. Change it only with a re-run of the evaluation below.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # or create .env with the two keys below
# OPENAI_API_KEY=...   ANTHROPIC_API_KEY=...
python ingest.py
uvicorn server:app --reload --port 8000
```

Open http://localhost:8000. API: `POST /ask` with `{"question": "..."}`. Health check: `GET /health`.

Deploy: `Procfile` runs ingest and the server, for Railway or any similar host.

## Accuracy evaluation

`eval/test_cases.json` has 25 questions across six groups: allergen lookup, dietary filter, price, cross-contamination, medical-advice refusal, and out-of-scope refusal. Each case lists the dishes retrieval should return and phrases the answer must or must not contain.

```bash
python eval/run_eval.py            # full run, calls the OpenAI and Anthropic APIs
python eval/run_eval.py --retrieval-only   # retrieval hit rate only, embeddings only
```

It reports:

- **Retrieval hit rate:** share of cases where the expected dish is in the top 5.
- **Answer checks:** required phrases present (disclaimer, refusal wording), forbidden phrases absent (invented allergens, medical claims).
- A per-group table and the failing cases, saved to `eval/results.json`.

Results from your own run are the numbers to quote. None are claimed here until the script has been run against the data you deploy with.

## Project layout

| Path | Purpose |
|---|---|
| `rag.py` | Retrieval, prompt, and answer generation |
| `ingest.py` | Builds the vector store from verified recipes |
| `server.py` | FastAPI app: `/`, `/health`, `/recipes`, `/ask` |
| `frontend/index.html` | Menu and chat UI |
| `recipes/` | Sample recipe data (109 dishes) |
| `eval/` | Test questions and evaluation script |
| `build_chef_review.py`, `apply_chef_review.py` | Human review workflow |
| `docs/DATA_NOTES.md` | Data provenance and review notes |

## Stack

Python 3.11, FastAPI, ChromaDB, OpenAI embeddings, Anthropic Claude, vanilla JS frontend.
