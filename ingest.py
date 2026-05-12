"""
Ingestion pipeline: reads recipe JSON files, generates embeddings via OpenAI,
and stores them in a local ChromaDB vector store for later retrieval.

Run this:
- Once when setting up
- Again any time a recipe file changes
"""

import json
import os
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

# Load OPENAI_API_KEY from .env into the environment
load_dotenv()

# Where things live
RECIPES_DIR = Path("recipes")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "text-embedding-3-small"


def recipe_to_text(recipe: dict) -> str:
    """
    Convert a recipe JSON object into a natural-language paragraph
    optimized for semantic search. The text we embed determines what
    queries will retrieve this recipe — so we make it dense with the
    words customers actually use.
    """
    name = recipe["name"]
    category = recipe.get("category", "dish")
    description = recipe.get("description", "")

    ingredient_names = [ing["name"] for ing in recipe.get("ingredients", [])]
    ingredients_text = ", ".join(ingredient_names) if ingredient_names else "none listed"

    allergens = recipe.get("allergens_present", [])
    # tree_nuts -> tree nuts for natural reading
    allergens_readable = [a.replace("_", " ") for a in allergens]
    allergens_text = (
        ", ".join(allergens_readable) if allergens_readable else "no major allergens"
    )

    may_contain = recipe.get("allergens_may_contain", [])
    may_contain_readable = [a.replace("_", " ") for a in may_contain]
    may_contain_text = ", ".join(may_contain_readable) if may_contain_readable else "none"

    dietary = recipe.get("dietary_tags", [])
    dietary_readable = [d.replace("_", " ") for d in dietary]
    dietary_text = ", ".join(dietary_readable) if dietary_readable else "none specified"

    prep_notes = recipe.get("preparation_notes", "")

    text = (
        f"{name} is a {category} dish. {description} "
        f"Ingredients include: {ingredients_text}. "
        f"Contains the following allergens: {allergens_text}. "
        f"May also contain traces of: {may_contain_text}. "
        f"Dietary tags: {dietary_text}. "
        f"Preparation notes: {prep_notes}"
    )
    return text


def load_recipes() -> list[dict]:
    """Load all recipe JSON files from the recipes/ directory."""
    recipes = []
    for path in sorted(RECIPES_DIR.glob("*.json")):
        with open(path) as f:
            recipes.append(json.load(f))
    print(f"Loaded {len(recipes)} recipes from {RECIPES_DIR}/")
    return recipes


def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    """
    Call OpenAI to embed a batch of texts. One API call covers all of them —
    much cheaper than one call per text.
    """
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("sk-paste"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing or not set. Edit your .env file and add the real key."
        )

    client = OpenAI(api_key=api_key)

    # Load all recipes
    recipes = load_recipes()
    if not recipes:
        print("No recipes found. Add JSON files to recipes/ and try again.")
        return

    # Build the text-to-embed for each one
    texts = [recipe_to_text(r) for r in recipes]
    ids = [r["id"] for r in recipes]

    # Metadata lets us filter and surface info without re-reading the JSON files.
    # ChromaDB requires metadata values to be strings, numbers, or bools — not lists —
    # so we join allergen lists into comma-separated strings.
    metadatas = [
        {
            "name": r["name"],
            "category": r.get("category", ""),
            "allergens_present": ",".join(r.get("allergens_present", [])),
            "allergens_may_contain": ",".join(r.get("allergens_may_contain", [])),
            "dietary_tags": ",".join(r.get("dietary_tags", [])),
        }
        for r in recipes
    ]

    # One batched API call to embed everything
    print(f"Embedding {len(texts)} recipes via OpenAI {EMBEDDING_MODEL}...")
    embeddings = embed_texts(texts, client)
    print(f"Got {len(embeddings)} embeddings, each {len(embeddings[0])}-dimensional")

    # Set up ChromaDB with on-disk persistence
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )

    # Fresh start every run — simpler than figuring out incremental updates for now.
    # For 100 recipes this takes a fraction of a second, so the cost is negligible.
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(name=COLLECTION_NAME)

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"✅ Wrote {len(ids)} recipes to ChromaDB at ./{CHROMA_DIR}/")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Total vectors: {collection.count()}")


if __name__ == "__main__":
    main()
