"""
FastAPI server exposing the RAG system over HTTP.

Endpoints:
  POST /ask    - Ask a question, get a grounded answer
  GET  /health - Health check (used by Railway, monitoring tools)

Run locally:
  uvicorn server:app --reload --port 8000
"""

import logging
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse

from rag import answer_question

# Set up basic logging so we can see what's happening when requests come in
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Harvest House RAG",
    description="Recipe and allergy Q&A for Harvest House restaurant",
    version="0.1.0",
)

# CORS: allow our frontend to call this API from a different domain.
# For development we allow all origins. In production we'll lock this down
# to just your restaurant's domain in Step 8.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: restrict to actual frontend domain before going live
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Request / response schemas — Pydantic validates incoming JSON automatically.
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


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Main endpoint: takes a customer question, returns a grounded answer
    plus the names of recipes that were retrieved (for transparency).
    """
    start = time.time()
    logger.info(f"Question received: {request.question!r}")

    try:
        result = answer_question(request.question)
    except Exception as e:
        # Log the full exception server-side but return a generic message to the client.
        # Never leak internal errors (which might contain API keys, paths, etc.) to users.
        logger.exception(f"Failed to answer question: {e}")
        raise HTTPException(
            status_code=500,
            detail="Sorry, we couldn't answer that right now. Please try again or ask our staff.",
        )

    elapsed = time.time() - start
    logger.info(
        f"Answered in {elapsed:.2f}s, retrieved: {result['retrieved_recipes']}"
    )

    return AskResponse(
        answer=result["answer"],
        retrieved_recipes=result["retrieved_recipes"],
        elapsed_seconds=round(elapsed, 2),
    )
