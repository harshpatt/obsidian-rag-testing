# ask.py
#
# Ask questions about my study notes in plain English.
# Uses the FAISS index built by ingest.py.
#
# How it works:
# 1. Load the FAISS index from disk
# 2. Convert my question into a vector (same embedding model as ingest.py)
# 3. Find the 4 note chunks whose vectors are closest to my question
# 4. Send those chunks + my question to DeepSeek
# 5. DeepSeek answers using only those chunks as context
#
# This is RAG — Retrieval Augmented Generation.
# The LLM only sees my notes, not its general training data.
#
# Usage:
#   python ask.py "what is CRISP-DM?"
#   python ask.py                      (interactive mode)

import os
import sys
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# load DEEPSEEK_API_KEY from .env file
load_dotenv()

INDEX_DIR = "index"

# the prompt tells DeepSeek to only use my notes, not make things up
# {context} = the retrieved chunks, {question} = my question
PROMPT = ChatPromptTemplate.from_template("""
You are a helpful study assistant. Answer the question using only the context below.
If the answer isn't in the context, say "I couldn't find that in your notes."
Keep answers concise and clear.

Context from notes:
{context}

Question: {question}

Answer:
""")


def format_docs(docs):
    # join all retrieved chunks into one string to pass as context
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():
    # load the same embedding model used during ingest
    # important: must be the same model, otherwise vectors aren't comparable
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # load the FAISS index from disk
    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True  # needed to load local pickle files
    )

    # retriever: given a question, find the k most similar chunks
    # k=4 felt like a good balance — more context without too much noise
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # DeepSeek via their API (OpenAI-compatible, so langchain_openai works)
    # temperature=0.3 — low randomness, stick to what's in the notes
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        temperature=0.3,
    )

    # LCEL chain — pipe operator chains steps together like a pipeline
    # question → retrieve chunks → format → fill prompt → LLM → extract string
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask(chain, retriever, question):
    answer = chain.invoke(question)

    # also retrieve docs separately so we can show which files were used
    docs = retriever.invoke(question)

    print("\n" + "=" * 60)
    print(f"Q: {question}")
    print("=" * 60)
    print(answer)

    # show source files — useful to verify the answer came from the right notes
    print("\nSources:")
    seen = set()
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        if src not in seen:
            print(f"  - {src}")
            seen.add(src)


def main():
    if not os.path.exists(INDEX_DIR):
        print("No index found. Run 'python ingest.py' first.")
        return

    print("Loading index...")
    chain, retriever = build_chain()
    print("Ready.\n")

    # if question passed as command line arg, answer and exit
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(chain, retriever, question)
        return

    # otherwise run interactive loop
    print("Type your question (or 'quit' to exit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if question:
            ask(chain, retriever, question)


if __name__ == "__main__":
    main()
