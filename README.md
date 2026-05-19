# Study Assistant

A RAG (Retrieval Augmented Generation) tool I built to query my own study notes using natural language.

Built to understand how LLMs + vector search work in practice.

## How it works

1. **Ingest** — reads all `.md` notes, splits into chunks, converts to vectors, stores in FAISS
2. **Ask** — your question gets embedded, FAISS finds the most relevant chunks, DeepSeek answers using those chunks as context

```
Your question → embed → search FAISS → retrieve top 4 chunks → DeepSeek → answer
```

## Stack

- **LangChain** — orchestration
- **HuggingFace sentence-transformers** — local embeddings (no API cost)
- **FAISS** — local vector store
- **DeepSeek** — LLM for answers

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# add your DeepSeek API key to .env
```

## Usage

```bash
# build the index (run once, or when notes change)
python ingest.py

# ask a question
python ask.py "what is CRISP-DM?"
python ask.py "explain overfitting vs underfitting"

# or interactive mode
python ask.py
```

## Example

```
Q: what is the difference between a data lake and a data warehouse?

A: A data warehouse stores structured, processed data with a schema defined
before loading (schema-on-write). A data lake stores raw data in any format,
with the schema defined when reading (schema-on-read). Warehouses are used
by analysts for reporting; lakes are used by data scientists for exploration.

Sources:
  - Data-Analytics-Notes.md
  - 03-Data-Engineering-Theory.md
```
