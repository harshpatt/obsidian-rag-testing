# RAG Project — Learnings

Things I didn't know before building this. Adding to this as I go.

---

## What is an Embedding?

Computers can't understand words — only numbers. An embedding converts text into a list
of ~384 numbers (called a vector) that captures the *meaning* of the text.

The key insight: similar meaning = similar numbers (close vectors).

```
"overfitting"                    → [0.23, -0.41, 0.87, ...]
"model memorizes training data"  → [0.21, -0.38, 0.91, ...]  ← similar meaning, close vector
"banana"                         → [-0.92, 0.14, -0.33, ...]  ← unrelated, far away
```

This is why semantic search works — searching by meaning, not just keywords.
If you search "model too complex", it finds chunks about "overfitting" even without
the exact word.

**Model used here:** `all-MiniLM-L6-v2` from HuggingFace — free, runs locally, 
no API key needed. Outputs 384-dimensional vectors.

---

## Why Split Notes into Chunks?

Two reasons:

**1. LLMs have context limits** — you can't send 500 pages to DeepSeek at once.
Even with large context windows, it gets expensive and slow.

**2. Precision** — a 500-char chunk specifically about CRISP-DM is more useful
than a 10-page lecture file where CRISP-DM is mentioned once. Smaller = more targeted.

**chunk_size=500** means each chunk is ~500 characters
**chunk_overlap=50** means consecutive chunks share 50 characters at the edges
→ so if an answer spans a chunk boundary, it doesn't get cut in half

---

## What is FAISS?

FAISS (Facebook AI Similarity Search) is a library for searching through vectors fast.

Normal search: does this file contain the keyword "CRISP-DM"?
FAISS search: which stored vectors are closest (most similar) to this question vector?

It uses approximate nearest neighbor search — doesn't check every single vector,
uses smart data structures to find close matches in milliseconds even with millions of vectors.

We use it locally (no server, no API) — it's just a file saved to disk.

---

## The Full RAG Flow

```
INGEST (run once):
notes → split into chunks → embed each chunk → store vectors in FAISS

ASK (every question):
question → embed question → FAISS finds 4 closest chunks → 
send {question + chunks} to LLM → LLM answers using only those chunks
```

RAG = Retrieval Augmented Generation
- Retrieval = finding the relevant chunks (FAISS)
- Augmented = adding them to the prompt as context
- Generation = the LLM generating an answer from that context

---

## What is LangChain Actually Doing?

LangChain is just glue. It connects:
- Document loaders (read files)
- Text splitters (chunk them)  
- Embedding models (vectorize)
- Vector stores (FAISS)
- LLMs (DeepSeek)
- Prompt templates (structure the input)

You could build all of this without LangChain — it would just be more code.
LangChain gives you standard interfaces so these pieces swap out easily.
(e.g. swap FAISS for Pinecone, or swap DeepSeek for OpenAI — one line change)

---

## What is the Pipe Operator `|` in ask.py?

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | llm
    | StrOutputParser()
)
```

This is LangChain's LCEL (LangChain Expression Language). The `|` chains steps together
like a pipeline — output of one step becomes input of the next.

Reading it left to right:
1. retriever | format_docs → find chunks, format them as text
2. | PROMPT → inject context + question into the prompt template
3. | llm → send to DeepSeek
4. | StrOutputParser() → extract the text string from the response object

Same idea as Unix pipes: `cat file.txt | grep "CRISP" | head -5`

---

## Why temperature=0.3?

Temperature controls how "creative" (random) the LLM is.
- temperature=0 → always picks the most likely next token. Deterministic, factual.
- temperature=1 → more random, more creative, sometimes hallucinates
- temperature=0.3 → slightly creative but mostly factual

For a study assistant answering from notes, you want low temperature.
You don't want it making stuff up — you want it to stick to what's in the context.

---

## Why Does RAG Beat Just Asking DeepSeek Directly?

Without RAG:
- DeepSeek answers from training data (might be outdated or wrong for your specific notes)
- Can't reference YOUR notes specifically
- No sources shown

With RAG:
- DeepSeek only answers from YOUR notes
- Shows exactly which file it got the answer from
- If the answer isn't in your notes, it says so

---

## Things I Want to Learn Next

- [ ] How does cosine similarity actually calculate vector closeness?
- [ ] What's the difference between FAISS and Pinecone (cloud vector DB)?
- [ ] What is LangGraph and how is it different from LangChain?
- [ ] How would I add memory so it remembers previous questions in the conversation?
- [ ] What is a reranker and why does it improve RAG results?
