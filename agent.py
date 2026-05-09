"""
Grogo - A RAG-powered grocery shopping agent
Uses LangChain + LangGraph + ChromaDB + Open Prices API
Embeddings: local sentence-transformers (no API needed)
"""

import os
import json
import requests

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langgraph.prebuilt import create_react_agent

# ── Config ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "your-api-key-here")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.berget.ai/v1")
MODEL_NAME      = os.getenv("MODEL_NAME", "gpt-4o")
MEMORY_FILE     = "user_memory.json"

# ── Fallback grocery data ─────────────────────────────────────────────────────
FALLBACK_PRODUCTS = [
    {"name": "Milk 1L",             "price": 12.90, "store": "ICA Maxi Uppsala",  "category": "dairy"},
    {"name": "Eggs 12-pack",        "price": 34.90, "store": "ICA Maxi Uppsala",  "category": "dairy"},
    {"name": "Chicken breast 500g", "price": 49.90, "store": "Willys Uppsala",    "category": "meat"},
    {"name": "Pasta 500g",          "price": 9.90,  "store": "Willys Uppsala",    "category": "dry"},
    {"name": "Tomatoes 500g",       "price": 19.90, "store": "Coop Uppsala",      "category": "produce"},
    {"name": "Onion 1kg",           "price": 14.90, "store": "Coop Uppsala",      "category": "produce"},
    {"name": "Olive oil 500ml",     "price": 59.90, "store": "ICA Maxi Uppsala",  "category": "condiments"},
    {"name": "Rice 1kg",            "price": 24.90, "store": "Willys Uppsala",    "category": "dry"},
    {"name": "Bread",               "price": 29.90, "store": "ICA Maxi Uppsala",  "category": "bakery"},
    {"name": "Butter 500g",         "price": 39.90, "store": "Coop Uppsala",      "category": "dairy"},
    {"name": "Salmon 400g",         "price": 79.90, "store": "ICA Maxi Uppsala",  "category": "fish"},
    {"name": "Lentils 500g",        "price": 19.90, "store": "Willys Uppsala",    "category": "dry"},
    {"name": "Spinach 200g",        "price": 24.90, "store": "Coop Uppsala",      "category": "produce"},
    {"name": "Greek yogurt",        "price": 22.90, "store": "ICA Maxi Uppsala",  "category": "dairy"},
    {"name": "Banana 1kg",          "price": 16.90, "store": "Willys Uppsala",    "category": "produce"},
]

# ── Vector store (local embeddings, no API needed) ────────────────────────────
_vector_store = None

def get_vector_store() -> Chroma:
    global _vector_store
    if _vector_store is None:
        docs = [
            Document(
                page_content=(
                    f"Product: {p['name']}\n"
                    f"Price: {p['price']} SEK\n"
                    f"Store: {p['store']}\n"
                    f"Category: {p['category']}"
                ),
                metadata=p,
            )
            for p in FALLBACK_PRODUCTS
        ]
        # 本地模型，不调用任何 API，第一次运行会自动下载（约90MB）
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
        _vector_store = Chroma.from_documents(docs, embeddings)
    return _vector_store


# ── Tools ─────────────────────────────────────────────────────────────────────
@tool
def search_products(query: str) -> str:
    """Search for grocery products by name, category, or description.
    Returns matching products with prices and store locations."""
    results = get_vector_store().similarity_search(query, k=4)
    if not results:
        return "No products found."
    return "\n\n".join(f"• {doc.page_content}" for doc in results)


@tool
def get_cheapest(category: str) -> str:
    """Find the cheapest product in a given category.
    Valid categories: dairy, meat, produce, dry, fish, bakery, condiments"""
    matches = [p for p in FALLBACK_PRODUCTS if p["category"] == category.lower()]
    if not matches:
        return f"No products found in category '{category}'."
    p = min(matches, key=lambda x: x["price"])
    return f"Cheapest in '{category}': {p['name']} — {p['price']} SEK at {p['store']}"


@tool
def get_nearby_stores(city: str = "Uppsala") -> str:
    """Fetch nearby supermarkets. Tries Open Prices API first, falls back to local data."""
    try:
        resp = requests.get(
            "https://prices.openfoodfacts.org/api/v1/locations",
            params={"osm_address_city": city, "count": 5},
            timeout=5,
        )
        if resp.status_code == 200:
            items = resp.json().get("items", [])
            if items:
                names = "\n".join(f"• {s.get('osm_display_name', 'Unknown')}" for s in items)
                return f"Stores near {city} (live):\n{names}"
    except Exception:
        pass
    return f"Stores near {city}:\n• ICA Maxi Uppsala\n• Willys Uppsala\n• Coop Uppsala"


@tool
def save_preference(preference: str) -> str:
    """Save a user food preference or dietary restriction.
    Examples: 'vegetarian', 'no gluten', 'budget 300 SEK/week'"""
    try:
        with open(MEMORY_FILE) as f:
            memory = json.load(f)
    except FileNotFoundError:
        memory = {"preferences": []}
    memory["preferences"].append(preference)
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)
    return f"Saved: '{preference}'"


@tool
def get_preferences() -> str:
    """Retrieve all saved user food preferences and dietary restrictions."""
    try:
        with open(MEMORY_FILE) as f:
            prefs = json.load(f).get("preferences", [])
        return ("Your preferences:\n" + "\n".join(f"• {p}" for p in prefs)) if prefs else "No preferences saved yet."
    except FileNotFoundError:
        return "No preferences saved yet."


# ── Agent ─────────────────────────────────────────────────────────────────────
def create_agent():
    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=MODEL_NAME,
        temperature=0.3,
    )
    tools = [search_products, get_cheapest, get_nearby_stores,
             save_preference, get_preferences]
    system_prompt = (
        "You are Grogo, a smart grocery shopping assistant. "
        "Help users find the best grocery deals based on their preferences and budget. "
        "Always check saved preferences before recommending. "
        "Be concise, friendly, and always mention prices."
    )
    return create_react_agent(llm, tools, prompt=system_prompt)


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    print("🛒 Initializing Grogo...")
    print("   Loading local embedding model (first run may take a moment)...")
    get_vector_store()
    agent = create_agent()
    print("✅ Ready! Type 'quit' to exit.\n")

    messages = []
    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            break
        messages.append(HumanMessage(content=user_input))
        result = agent.invoke({"messages": messages})
        messages = result["messages"]
        print(f"\nGrogo: {messages[-1].content}\n")


if __name__ == "__main__":
    main()
