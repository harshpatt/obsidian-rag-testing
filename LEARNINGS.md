# What I learned building this RAG prototype

This file is just for my own understanding. I am keeping the notes simple and adding to them as I go.

---

## Embeddings

An embedding turns text into numbers so similar meaning ends up close together in vector space.

Example:

```text
"overfitting"                   -> [0.23, -0.41, 0.87, ...]
"model memorizes training data" -> [0.21, -0.38, 0.91, ...]
"banana"                        -> [-0.92, 0.14, -0.33, ...]
```

That is why semantic search works. A question can still match a note even if the exact keyword is missing.

In this project I used `all-MiniLM-L6-v2` because it is free, local, and easy to run.

---

## Why chunking matters

I cannot send my whole notes folder to the model every time.

Chunking helps for two reasons:
1. smaller context is cheaper and faster
2. retrieval is more precise when a chunk is focused on one topic

In this project:
- `chunk_size=500`
- `chunk_overlap=50`

The overlap helps when an idea sits near the boundary between two chunks.

---

## FAISS

FAISS stores embeddings and lets me search for the closest ones.

Normal keyword search asks:
- does this file contain the exact term?

FAISS search asks:
- which chunks are closest in meaning to this question?

For this project, FAISS is just a local vector index saved on disk.

---

## Full flow

```text
Ingest:
notes -> split into chunks -> embed chunks -> save in FAISS

Ask:
question -> embed question -> retrieve top 4 chunks -> send chunks + question to DeepSeek
```

RAG means retrieval augmented generation:
- retrieval gets the useful chunks
- augmented means those chunks are added to the prompt
- generation is the model writing the answer

---

## What LangChain is doing here

LangChain is mostly glue in this repo.

It connects:
- file loading
- chunking
- embeddings
- FAISS retrieval
- prompt template
- model call

I could write more of this manually, but LangChain makes the pipeline shorter and easier to swap around.

---

## The `|` operator in `ask.py`

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | llm
    | StrOutputParser()
)
```

I read that like a pipeline:
1. retrieve chunks
2. format them into text
3. fill the prompt
4. call the model
5. turn the response into a plain string

Same idea as Unix pipes, just inside LangChain.

---

## Why temperature is low

I used `temperature=0.3` because this is a study tool.

I want answers to stay close to the notes, not get creative.

---

## What this project still does badly

Right now this is a small local prototype.

It still has a lot of limits:
- no reranker
- no evaluation set
- no metadata filtering
- no conversation memory
- no UI
- no check for whether retrieval was actually good

It can also fail if the right chunk is not retrieved in the first place.

---

## Things I still want to learn

- [ ] cosine similarity in more detail
- [ ] FAISS vs Pinecone
- [ ] rerankers
- [ ] better chunking strategies
- [ ] basic RAG evaluation
- [ ] when to use memory and when not to
