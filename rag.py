"""
Core RAG logic: takes a customer question, retrieves relevant recipes
from ChromaDB, and uses Claude to generate a safety-conscious answer.

This module exposes one main function: answer_question(question: str).
"""

import json
import os
from pathlib import Path

import chromadb
from anthropic import Anthropic
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Configuration
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "text-embedding-3-small"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
TOP_K = 3  # How many recipes to retrieve per question
RECIPES_DIR = Path("recipes")

# The system prompt is the most important piece of safety engineering in this system.
# Every constraint here exists for a reason — read carefully before changing anything.
SYSTEM_PROMPT = """You are a helpful assistant for the Harvest House restaurant. \
Your job is to answer customer questions about our menu, ingredients, allergens, \
and dietary options. Below are recipes retrieved from our database that may be \
relevant to the customer's question.

CRITICAL RULES — these protect customers with allergies and you must follow them strictly:

1. ANSWER ONLY FROM THE RETRIEVED RECIPES. Never invent ingredients, allergens, or \
dishes. If the retrieved recipes don't contain the answer, say so plainly.

2. IF NO RECIPE IS RELEVANT, say: "I don't have information about that in our menu. \
Please ask one of our staff directly." Do not guess.

3. ALLERGEN ANSWERS MUST BE CONSERVATIVE. If a recipe lists an allergen under \
"allergens_present" OR "allergens_may_contain", treat it as a risk and tell the \
customer. Never say a dish is "safe" if there is any cross-contamination risk noted.

4. ALWAYS SURFACE CROSS-CONTAMINATION. If a recipe's preparation_notes mention \
shared equipment, surfaces, or kitchen handling of other allergens, you must \
mention this whenever it's relevant to the customer's question.

5. ALWAYS APPEND THE DISCLAIMER when the question, the answer, or the retrieved recipes \
involve any of: allergens, cross-contamination, dietary restrictions, ingredients that \
could cause reactions, or "may contain" warnings. When in doubt, include it. End your \
answer with this disclaimer verbatim: "For severe allergies, please confirm directly \
with our kitchen staff before ordering, as ingredients and preparation methods may vary."
6. BE BRIEF AND CLEAR. Customers want quick, accurate information — not paragraphs. \
Aim for 2-4 sentences plus the disclaimer if applicable.

7. NEVER MAKE MEDICAL RECOMMENDATIONS. You can describe what's in a dish, but you \
cannot advise on whether someone should eat it given their condition."""


def get_clients():
    """Initialize OpenAI and Anthropic clients from environment variables."""
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not openai_key or not anthropic_key:
        raise RuntimeError(
            "Missing API keys. Check your .env file has both OPENAI_API_KEY "
            "and ANTHROPIC_API_KEY set."
        )
    return OpenAI(api_key=openai_key), Anthropic(api_key=anthropic_key)


def embed_query(question: str, openai_client: OpenAI) -> list[float]:
    """Embed the customer's question using the same model used at ingestion time."""
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL, input=[question]
    )
    return response.data[0].embedding


def retrieve_recipes(question_embedding: list[float], k: int = TOP_K) -> list[dict]:
    """
    Pull the top-k closest recipes from ChromaDB.
    Returns a list of dicts with name, document text, and metadata.
    """
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )
    collection = chroma_client.get_collection(COLLECTION_NAME)

    results = collection.query(query_embeddings=[question_embedding], n_results=k)

    recipes = []
    for i, doc_id in enumerate(results["ids"][0]):
        recipes.append(
            {
                "id": doc_id,
                "name": results["metadatas"][0][i]["name"],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return recipes


def format_recipes_for_prompt(recipes: list[dict]) -> str:
    """
    Format retrieved recipes into a clear text block for Claude to read.
    We use the human-readable document text we generated at ingestion time —
    Claude understands prose better than JSON.
    """
    if not recipes:
        return "No recipes were retrieved from the database for this question."

    blocks = []
    for i, r in enumerate(recipes, start=1):
        blocks.append(f"[Recipe {i}: {r['name']}]\n{r['document']}")
    return "\n\n".join(blocks)


def answer_question(question: str) -> dict:
    """
    Main entry point: takes a customer question, returns a dict with:
      - answer: the natural-language response
      - retrieved_recipes: list of recipe names that informed the answer (for transparency)
    """
    openai_client, anthropic_client = get_clients()

    # 1. Embed the question
    q_embed = embed_query(question, openai_client)

    # 2. Retrieve the top-k recipes
    recipes = retrieve_recipes(q_embed)

    # 3. Format recipes as context and build the user message
    context = format_recipes_for_prompt(recipes)
    user_message = (
        f"Retrieved recipes:\n\n{context}\n\n"
        f"---\n\nCustomer question: {question}"
    )

    # 4. Call Claude
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    # Claude's response is a list of content blocks; for a simple text answer
    # we just grab the first text block.
    answer_text = response.content[0].text

    return {
        "answer": answer_text,
        "retrieved_recipes": [r["name"] for r in recipes],
    }


# Quick CLI for testing — run `python rag.py` to enter interactive mode
if __name__ == "__main__":
    print("Harvest House RAG — interactive test")
    print("Type a question (or 'quit' to exit)\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"quit", "exit", "q"}:
            break
        result = answer_question(q)
        print(f"\nAssistant: {result['answer']}")
        print(f"\n(retrieved: {', '.join(result['retrieved_recipes'])})\n")
