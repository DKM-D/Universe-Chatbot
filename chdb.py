import argparse
import csv
import os
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "llama3.2"
PERSIST_DIRECTORY = "chroma_db"


def find_pdf_files():
    candidates = []
    for directory in ("pdfs", "."):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if name.lower().endswith(".pdf"):
                path = os.path.join(directory, name)
                if path not in candidates:
                    candidates.append(path)
    return candidates


def clean_text(text):
    lines = (line.strip() for line in (text or "").splitlines())
    return "\n".join(line for line in lines if line)


def load_pdf_documents(pdf_paths):
    documents = []
    for path in pdf_paths:
        filename = os.path.basename(path)
        for page_number, page in enumerate(PdfReader(path).pages, start=1):
            text = clean_text(page.extract_text())
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_number,
                            "record_id": f"{filename}:page-{page_number}",
                        },
                    )
                )
    return documents


def load_csv_documents(csv_paths):
    documents = []
    for path in csv_paths:
        filename = os.path.basename(path)
        with open(path, "r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                question = clean_text(row.get("question", ""))
                answer = clean_text(row.get("answer", ""))
                if not question or not answer:
                    continue

                category = clean_text(row.get("category", ""))
                subcategory = clean_text(row.get("subcategory", ""))
                record_id = clean_text(row.get("id", ""))
                keywords = clean_text(row.get("keywords", ""))
                key_facts = clean_text(row.get("key_facts", ""))

                content = (
                    f"Question: {question}\n"
                    f"Answer: {answer}\n"
                    f"Category: {category}\n"
                    f"Subcategory: {subcategory}\n"
                )
                if keywords:
                    content += f"Keywords: {keywords}\n"
                if key_facts:
                    content += f"Key facts: {key_facts}\n"

                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": filename,
                            "record_id": record_id or f"{filename}:row-{reader.line_num}",
                            "category": category,
                            "subcategory": subcategory,
                        },
                    )
                )
    return documents


def build_database(args):
    started = time.time()
    pdf_paths = find_pdf_files()
    csv_paths = [
        os.path.join(directory, name)
        for directory in ("pdfs", ".")
        if os.path.isdir(directory)
        for name in sorted(os.listdir(directory))
        if name.lower().endswith(".csv")
    ]
    csv_paths = list(dict.fromkeys(csv_paths))

    if not pdf_paths and not csv_paths:
        raise FileNotFoundError(
            "No knowledge-base PDF or CSV found. Place files in the project folder "
            "or in a pdfs directory."
        )

    documents = load_pdf_documents(pdf_paths) + load_csv_documents(csv_paths)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("The knowledge base contains no usable text.")

    embeddings = OllamaEmbeddings(model=args.embedding_model)
    db = Chroma(
        persist_directory=args.persist_directory,
        embedding_function=embeddings,
    )
    if db._collection.count():
        db.delete_collection()
        db = Chroma(
            persist_directory=args.persist_directory,
            embedding_function=embeddings,
        )

    batch_size = args.batch_size
    for index in range(0, len(chunks), batch_size):
        batch = chunks[index:index + batch_size]
        db.add_documents(
            batch,
            ids=[f"chunk-{index + offset}" for offset in range(len(batch))],
        )
        print(f"Saved {min(index + batch_size, len(chunks))} / {len(chunks)} chunks")

    print(
        f"Knowledge base ready: {len(documents)} source records/pages, "
        f"{len(chunks)} chunks, {time.time() - started:.1f} seconds"
    )


def create_chat_components(
    persist_directory=PERSIST_DIRECTORY,
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    chat_model=DEFAULT_CHAT_MODEL,
    results=4,
):
    embeddings = OllamaEmbeddings(model=embedding_model)
    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    chunk_count = db._collection.count()
    if chunk_count == 0:
        raise RuntimeError(
            "The knowledge database is empty. Run: python3 chdb.py --build"
        )

    retriever = db.as_retriever(search_kwargs={"k": results})
    llm = ChatOllama(model=chat_model, temperature=0)
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful universe and space science assistant.

Answer the question using only the retrieved context below. Be clear and
educational. If the context does not contain enough information, say:
"I don't know based on the knowledge base."

Cite relevant sources using the source name and page number or record ID shown
in brackets. Do not invent facts, URLs, mission dates, or citations.

Context:
{context}

Question: {question}
"""
    )
    chain = prompt | llm | StrOutputParser()
    return retriever, chain, chunk_count


def answer_question(question, retriever, chain):
    documents = retriever.invoke(question)
    if not documents:
        return {
            "answer": "I don't know based on the knowledge base.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{document.metadata.get('record_id', document.metadata.get('source', 'unknown'))}] "
        f"{document.page_content}"
        for document in documents
    )
    answer = chain.invoke({"context": context, "question": question})

    sources = []
    seen = set()
    for document in documents:
        metadata = document.metadata
        source = metadata.get("source", "unknown")
        location = (
            f"Page {metadata['page']}"
            if "page" in metadata
            else metadata.get("record_id", "record")
        )
        key = (source, location)
        if key not in seen:
            sources.append({"source": source, "location": location})
            seen.add(key)
    return {"answer": answer, "sources": sources}


def run_chat(args):
    retriever, chain, chunk_count = create_chat_components(
        persist_directory=args.persist_directory,
        embedding_model=args.embedding_model,
        chat_model=args.chat_model,
        results=args.results,
    )

    print(f"\nUniverse & Space chatbot ready! {chunk_count} chunks indexed.")
    print("Type 'exit', 'quit', or 'bye' to stop.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break
        if question.lower() in ("exit", "quit", "bye"):
            print("Bot: Goodbye!")
            break
        if not question:
            continue

        response = answer_question(question, retriever, chain)
        print("Bot:", response["answer"])
        print(
            "Sources:",
            ", ".join(
                f"{source['source']} ({source['location']})"
                for source in response["sources"]
            ),
        )
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Build and run a RAG chatbot for universe and space knowledge."
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build or rebuild the vector database, then exit.",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    parser.add_argument(
        "--chat-model",
        default=os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL),
    )
    parser.add_argument("--persist-directory", default=PERSIST_DIRECTORY)
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--results", type=int, default=4)
    args = parser.parse_args()

    if args.build:
        build_database(args)
    else:
        run_chat(args)


if __name__ == "__main__":
    main()
