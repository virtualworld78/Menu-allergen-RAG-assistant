# Harvest House RAG

A retrieval-augmented generation (RAG) system for answering recipe and allergy questions for the Harvest House restaurant.

## What it does

Customers can ask questions like:
- "Does the Penne alla Vodka contain nuts?"
- "Do you have any vegan dishes?"
- "What can I eat if I'm allergic to shellfish and gluten?"

The system retrieves relevant recipes and uses Claude to generate grounded, safety-conscious answers with appropriate disclaimers.

## Architecture

- Knowledge base: JSON files in `recipes/`, one per dish
- Embeddings: OpenAI text-embedding-3-small (or alternative)
- Vector store: ChromaDB (local, file-based)
- LLM: Anthropic Claude Haiku 4.5
- API: FastAPI
- Hosting: Railway

## Safety

This system provides allergen information based on recipe data. It is not a substitute for direct communication with restaurant staff. Customers with severe allergies should always confirm with the kitchen before ordering.

## Status

Under active development. Not yet production-ready.
