"""
Ingestion pipeline: reads recipe JSON files, generates embeddings via OpenAI,
and stores them in a local ChromaDB vector store for later retrieval.

IMPORTANT SAFETY MECHANISM:
  This script ONLY embeds recipes with verified=true.
  Unverified recipes are skipped — they must be reviewed by a chef before
  being added to the customer-facing knowledge base.

Run this:
- Once when setting up
- Again any time a recipe file is added or its verified flag flips to true
"""

import json
import os
from pathlib import Path

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

RECIPES_DIR = Path("recipes")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "recipes"
EMBEDDING_MODEL = "text-embedding-3-small"


def recipe_to_text(recipe: dict) -> str:
    """Convert a recipe JSON into a natural-language paragraph for embedding."""
    name = recipe["name"]
    category = recipe.get("category", "dish")
    description = recipe.get("description", "")
    price = recipe.get("price_usd")
    available = recipe.get("available_during", "all day")

    ingredient_names = [ing["name"] for ing in recipe.get("ingredients", [])]
    ingredients_text = ", ".join(ingredient_names) if ingredient_names else "none listed"

    allergens = recipe.get("allergens_present", [])
    allergens_readable = [a.replace("_", " ") for a in allergens]
    allergens_text = ", ".join(allergens_readable) if allergens_readable else "no major allergens"

    may_contain = recipe.get("allergens_may_contain", [])
    may_contain_readable = [a.replace("_", " ") for a in may_contain]
    may_contain_text = ", ".join(may_contain_readable) if may_contain_readable else "none"

    dietary = recipe.get("dietary_tags", [])
    dietary_readable = [d.replace("_", " ") for d in dietary]
    dietary_text = ", ".join(dietary_readable) if dietary_readable else "none specified"

    prep_notes = recipe.get("preparation_notes", "")
    price_text = f" Priced at ${price}." if price else ""
    available_text = f" Available {available}." if available != "all day" else ""

    text = (
        f"{name} is a {category} dish.{price_text}{available_text} {description} "
        f"Ingredients include: {ingredients_text}. "
        f"Contains the following allergens: {allergens_text}. "
        f"May also contain traces of: {may_contain_text}. "
        f"Dietary tags: {dietary_text}. "
        f"Preparation notes: {prep_notes}"
    )
    return text


def load_recipes() -> tuple[list[dict], list[dict]]:
    """
    Load all recipes from the recipes/ directory.
    Returns (verified, unverified) tuple.
    """
    verified = []
    unverified = []
    for path in sorted(RECIPES_DIR.glob("*.json")):
        with open(path) as f:
            recipe = json.load(f)
        if recipe.get("verified", False) is True:
            verified.append(recipe)
        else:
            unverified.append(recipe)
    return verified, unverified


def embed_texts(texts: list[str], client: OpenAI) -> list[list[float]]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("sk-paste"):
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Set it in your .env or Railway Variables."
        )

    client = OpenAI(api_key=api_key)

    verified, unverified = load_recipes()
    total = len(verified) + len(unverified)
    print(f"Found {total} recipe files")
    print(f"  verified (will be embedded): {len(verified)}")
    print(f"  unverified (skipped, needs chef review): {len(unverified)}")

    if unverified:
        print("\n  Unverified recipes (first 5):")
        for r in unverified[:5]:
            print(f"    - {r['name']} ({r['id']}.json)")
        if len(unverified) > 5:
            print(f"    ... and {len(unverified) - 5} more")

    if not verified:
        print("\n⚠️  No verified recipes — vector store will be empty.")
        print("  To enable a recipe, edit its JSON file and set \"verified\": true")
        print("  Then re-run this script.")
        # Still create the empty collection so the server can start
        chroma_client = chromadb.PersistentClient(
            path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
        )
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        chroma_client.create_collection(name=COLLECTION_NAME)
        return

    texts = [recipe_to_text(r) for r in verified]
    ids = [r["id"] for r in verified]
    metadatas = [
        {
            "name": r["name"],
            "category": r.get("category", ""),
            "price_usd": r.get("price_usd", 0),
            "allergens_present": ",".join(r.get("allergens_present", [])),
            "allergens_may_contain": ",".join(r.get("allergens_may_contain", [])),
            "dietary_tags": ",".join(r.get("dietary_tags", [])),
            "available_during": r.get("available_during", "all day"),
        }
        for r in verified
    ]

    print(f"\nEmbedding {len(texts)} verified recipes via {EMBEDDING_MODEL}...")
    embeddings = embed_texts(texts, client)
    print(f"Got {len(embeddings)} embeddings, each {len(embeddings[0])}-dimensional")

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(name=COLLECTION_NAME)
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)

    print(f"\n✅ Wrote {len(ids)} recipes to ChromaDB at ./{CHROMA_DIR}/")
    print(f"   Collection: {COLLECTION_NAME}, vectors: {collection.count()}")


if __name__ == "__main__":
    main()
