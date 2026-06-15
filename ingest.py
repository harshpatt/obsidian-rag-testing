from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

NOTES_DIR = r"C:\Users\harsh\Desktop\Obsidian\OBV\03 - Study"
INDEX_DIR = "index"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_notes(notes_dir):
    docs = []

    for path in Path(notes_dir).rglob("*.md"):
        try:
            loaded = TextLoader(str(path), encoding="utf-8").load()
            for doc in loaded:
                doc.metadata["source"] = path.name
            docs.extend(loaded)
        except Exception:
            continue

    return docs


def main():
    print("Reading notes...")
    docs = load_notes(NOTES_DIR)
    print(f"Found {len(docs)} note files")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    print("Building embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Saving FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)

    print(f"Done. Index saved to ./{INDEX_DIR}/")
    print("Run: python ask.py")


if __name__ == "__main__":
    main()
