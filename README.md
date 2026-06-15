# Study Assistant

Small CLI project for querying my own study notes with RAG.

I built it to understand how embeddings, retrieval, and prompting fit together in one simple pipeline.

## What it does

1. Read markdown notes from my study folder
2. Split them into smaller chunks
3. Turn those chunks into embeddings and store them in FAISS
4. Retrieve the most relevant chunks for a question
5. Send the question and retrieved context to DeepSeek
6. Print the answer and the source note names

```
Question -> embed -> search FAISS -> retrieve top 4 chunks -> DeepSeek -> answer
```

## Stack

- LangChain for wiring the steps together
- HuggingFace sentence-transformers for local embeddings
- FAISS for local vector search
- DeepSeek for answers

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# add your DeepSeek API key to .env
```

## Usage

```bash
# build the index
python ingest.py

# ask a question
python ask.py "what is CRISP-DM?"
python ask.py "explain overfitting vs underfitting"

# interactive mode
python ask.py
```

## Example

```text
Q: what is the difference between a data lake and a data warehouse?

A: A data warehouse stores structured, processed data with a schema defined
before loading (schema-on-write). A data lake stores raw data in any format,
with the schema defined when reading (schema-on-read). Warehouses are used
by analysts for reporting; lakes are used by data scientists for exploration.

Sources:
  - Data-Analytics-Notes.md
  - 03-Data-Engineering-Theory.md
```

## Limits

This is a local learning project, not a production app.

Right now it has no reranking, no evaluation set, no conversation memory, and no web interface.
