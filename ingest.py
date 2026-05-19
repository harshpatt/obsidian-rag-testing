# ingest.py
#
# This script reads all my study notes and builds a searchable index.
# Run this once before using ask.py, and re-run whenever notes change.
#
# What happens here:
# 1. Read all .md files from my notes folder
# 2. Split them into small chunks (LLMs can't read 500 pages at once)
# 3. Convert each chunk into a vector (embedding) that captures its meaning
# 4. Save all vectors into a FAISS index so ask.py can search them fast
#
# Usage: python ingest.py

import os
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# where my obsidian study notes live
NOTES_DIR = r"C:\Users\harsh\Desktop\Obsidian\OBV\03 - Study"

# where to save the FAISS index (just a local folder)
INDEX_DIR = "index"


def load_notes(notes_dir):
    """Read every .md file and return a list of documents."""
    docs = []

    for path in Path(notes_dir).rglob("*.md"):
        try:
            loader = TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()

            # tag each doc with its filename so we can show sources later
            for doc in loaded:
                doc.metadata["source"] = path.name

            docs.extend(loaded)
        except Exception:
            pass  # some files have weird encoding, just skip them

    return docs


def main():
    print("Reading notes...")
    docs = load_notes(NOTES_DIR)
    print(f"  Found {len(docs)} note files")

    # split into chunks
    # I tried chunk_size=1000 first but smaller chunks give more precise retrieval
    # overlap=50 means consecutive chunks share 50 chars at edges
    # so answers that span a boundary don't get cut in half
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")

    # convert each chunk to a vector using a local embedding model
    # all-MiniLM-L6-v2 is free and runs on my machine — no API key needed
    # it outputs 384 numbers per chunk that capture the semantic meaning
    print("Building embeddings (downloads model on first run, ~80MB)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # build the FAISS index — basically a searchable database of all those vectors
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)

    print(f"\nDone. Index saved to ./{INDEX_DIR}/")
    print("Now run: python ask.py")


if __name__ == "__main__":
    main()
