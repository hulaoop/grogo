# Grogo 🛒

A RAG-powered grocery shopping agent built with LangChain + ChromaDB.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
cp .env.example .env
# Edit .env with your Berget.AI key

# 3. Run
export OPENAI_API_KEY=your-key
export OPENAI_BASE_URL=https://api.berget.ai/v1
export MODEL_NAME=gpt-4o
python agent.py
```

## Example conversations

```
You: What's cheap for dinner tonight?
You: I'm vegetarian, save that preference
You: Find me the cheapest dairy products
You: What stores are near Uppsala?
```

## Architecture

- **LangChain Agent** — orchestrates tool calls
- **ChromaDB** — vector store for RAG product search  
- **Open Prices API** — real-time store data (fallback to local data)
- **JSON memory** — persists user preferences across sessions
