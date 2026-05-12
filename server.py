"""
FastAPI server exposing the RAG system over HTTP.

Endpoints:
  GET  /          - Serve the customer-facing chat page
  GET  /health    - Health check (used by Railway, monitoring tools)
  GET  /recipes   - Return verified recipes as JSON for the menu UI
  POST /ask       - Ask a question, get a grounded answer

Run locally:
  uvicorn server:app --reload --port 8000
"""

import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import answer_question

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Harvest House RAG",
    description="Recipe and allergy Q&A for Harvest House restaurant",
    version="0.2.0",
)

# CORS: allow our frontend to call this API from a different domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: restrict to actual domain before going live
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


RECIPES_DIR = Path("recipes")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    retrieved_recipes: list[str]
    elapsed_seconds: float


@app.get("/")
def index():
    """Serve the customer-facing chat page."""
    return FileResponse("frontend/index.html")


@app.get("/health")
def health():
    """Health check used by Railway / monitoring to confirm the service is alive."""
    return {"status": "ok"}


@app.get("/recipes")
def list_recipes():
    """
    Return all verified recipes as JSON for the menu UI to render.
    Only returns recipes with verified=true — same safety mechanism as ingestion.
    Includes a 'verified_count' total for the frontend to display.
    """
    recipes = []
    skipped = 0
    for path in sorted(RECIPES_DIR.glob("*.json")):
        try:
            with open(path) as f:
                r = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Could not read {path}: {e}")
            continue

        if not r.get("verified", False):
            skipped += 1
            continue

        # Return only the fields the menu UI needs — keep payload small
        recipes.append({
            "id": r["id"],
            "name": r["name"],
            "category": r.get("category", "other"),
            "price_usd": r.get("price_usd", 0),
            "description": r.get("description", ""),
            "available_during": r.get("available_during", "all day"),
            "ingredients": [ing["name"] for ing in r.get("ingredients", [])],
            "allergens_present": r.get("allergens_present", []),
            "allergens_may_contain": r.get("allergens_may_contain", []),
            "dietary_tags": r.get("dietary_tags", []),
            "preparation_notes": r.get("preparation_notes", ""),
        })

    return {
        "recipes": recipes,
        "verified_count": len(recipes),
        "unverified_count": skipped,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Main endpoint: takes a customer question, returns a grounded answer."""
    start = time.time()
    logger.info(f"Question received: {request.question!r}")

    try:
        result = answer_question(request.question)
    except Exception as e:
        logger.exception(f"Failed to answer question: {e}")
        raise HTTPException(
            status_code=500,
            detail="Sorry, we couldn't answer that right now. Please try again or ask our staff.",
        )

    elapsed = time.time() - start
    logger.info(f"Answered in {elapsed:.2f}s, retrieved: {result['retrieved_recipes']}")

    return AskResponse(
        answer=result["answer"],
        retrieved_recipes=result["retrieved_recipes"],
        elapsed_seconds=round(elapsed, 2),
    )
