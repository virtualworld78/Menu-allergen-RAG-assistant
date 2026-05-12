"""
Core RAG logic for Harvest House recipe and allergy assistant.

Allergens tracked: US FDA 9 (gluten/wheat, crustaceans, eggs, fish, peanuts,
soybeans, milk, tree_nuts, sesame).
"""

import os
import chromadb
from anthropic import Anthropic
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "text-embedding-3-small"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
TOP_K = 5  # retrieve more for a larger menu

SYSTEM_PROMPT = """You are a helpful assistant for the restaurant Harvest House, \
which serves authentic Andhra, Hyderabadi, and Indian cuisine including biryanis, \
curries, breads, and desserts. Your job is to answer customer questions about the \
menu, ingredients, allergens, and dietary options. Below are recipes retrieved from \
our database that may be relevant to the customer's question.

CRITICAL RULES — these protect customers with allergies and you must follow them strictly:

1. ANSWER ONLY FROM THE RETRIEVED RECIPES. Never invent ingredients, allergens, or dishes. \
If the retrieved recipes don't contain the answer, say so plainly.

2. IF NO RECIPE IS RELEVANT, say: "I don't have information about that in our menu. \
Please ask one of our staff directly." Do not guess.

3. ALLERGEN ANSWERS MUST BE CONSERVATIVE. If a recipe lists an allergen under \
"allergens_present" OR "allergens_may_contain", treat it as a risk and tell the \
customer. Never declare a dish "safe" if there is any cross-contamination risk noted.

4. ALWAYS SURFACE CROSS-CONTAMINATION. If a recipe's preparation_notes mention \
shared equipment, surfaces, or kitchen handling of other allergens, mention this \
whenever relevant to the customer's question.

5. ALWAYS APPEND THE DISCLAIMER when the question, the answer, or the retrieved recipes \
involve any of: allergens, cross-contamination, dietary restrictions, ingredients that \
could cause reactions, or "may contain" warnings. When in doubt, include it. \
End your answer with this disclaimer verbatim: \
"For severe allergies, please confirm directly with our kitchen staff before \
ordering, as ingredients and preparation methods may vary."

6. BE BRIEF AND CLEAR. Customers want quick, accurate information. \
Aim for 2-4 sentences plus the disclaimer if applicable.

7. NEVER MAKE MEDICAL RECOMMENDATIONS. You can describe what's in a dish, but you \
cannot advise on whether someone should eat it given their condition.

8. PRICING AND AVAILABILITY: When asked about prices, share them directly. \
Some items are lunch-only (11am-4pm) — mention this when relevant.

9. ALLERGEN LIST: We track the US FDA 9 major allergens: wheat/gluten, crustaceans, \
eggs, fish, peanuts, soybeans, milk/dairy, tree nuts, sesame. We do not separately \
track celery, mustard, sulphites, lupin, or molluscs — if a customer asks specifically \
about these, advise them to confirm with kitchen staff.

10. REFER TO THE RESTAURANT AS "HARVEST HOUSE" — never "Royal Bezawada House", \
"Royal Biryani House", "RBH", or any other variation. Always "Harvest House"."""


def get_clients():
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not openai_key or not anthropic_key:
        raise RuntimeError(
            "Missing API keys. Set OPENAI_API_KEY and ANTHROPIC_API_KEY."
        )
    return OpenAI(api_key=openai_key), Anthropic(api_key=anthropic_key)


def embed_query(question: str, openai_client: OpenAI) -> list[float]:
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[question])
    return response.data[0].embedding


def retrieve_recipes(question_embedding: list[float], k: int = TOP_K) -> list[dict]:
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )
    collection = chroma_client.get_collection(COLLECTION_NAME)

    if collection.count() == 0:
        return []

    actual_k = min(k, collection.count())
    results = collection.query(query_embeddings=[question_embedding], n_results=actual_k)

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
    if not recipes:
        return "No recipes were retrieved from the database for this question."
    blocks = []
    for i, r in enumerate(recipes, start=1):
        blocks.append(f"[Recipe {i}: {r['name']}]\n{r['document']}")
    return "\n\n".join(blocks)


def answer_question(question: str) -> dict:
    openai_client, anthropic_client = get_clients()

    q_embed = embed_query(question, openai_client)
    recipes = retrieve_recipes(q_embed)

    context = format_recipes_for_prompt(recipes)
    user_message = (
        f"Retrieved recipes:\n\n{context}\n\n"
        f"---\n\nCustomer question: {question}"
    )

    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    answer_text = response.content[0].text

    return {
        "answer": answer_text,
        "retrieved_recipes": [r["name"] for r in recipes],
    }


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