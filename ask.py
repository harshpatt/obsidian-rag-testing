import os
import sys

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

INDEX_DIR = "index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 4

PROMPT = ChatPromptTemplate.from_template(
    """
You are a study assistant.
Answer the question using only the context below.
If the answer is not in the context, say "I couldn't find that in your notes."
Keep the answer short and clear.

Context:
{context}

Question: {question}

Answer:
"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
        temperature=0.3,
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever


def ask_question(chain, retriever, question):
    answer = chain.invoke(question)
    docs = retriever.invoke(question)

    print("\n" + "=" * 60)
    print(f"Q: {question}")
    print("=" * 60)
    print(answer)

    print("\nSources:")
    seen = set()
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        if source not in seen:
            print(f"  - {source}")
            seen.add(source)


def main():
    if not os.path.exists(INDEX_DIR):
        print("No index found. Run 'python ingest.py' first.")
        return

    print("Loading index...")
    chain, retriever = build_chain()
    print("Ready.\n")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask_question(chain, retriever, question)
        return

    print("Type your question (or 'quit' to exit)")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question:
            ask_question(chain, retriever, question)


if __name__ == "__main__":
    main()
