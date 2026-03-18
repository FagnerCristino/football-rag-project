import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_FILE = "regras_futebol.pdf"
CHROMA_DIR = ".chroma_futebol"
EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
EMBEDDING_BATCH_SIZE = 20


def load_documents(pdf_path: Path) -> list[Document]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    for doc in docs:
        doc.metadata["source_document"] = pdf_path.name
    return docs


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings() -> OpenAIEmbeddings:
    # Smaller embedding batches help avoid TPM spikes on free/low-tier limits.
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, chunk_size=EMBEDDING_BATCH_SIZE)


def build_or_load_vectorstore(pdf_path: Path, force_rebuild: bool = False) -> Chroma:
    persist_directory = pdf_path.parent / CHROMA_DIR
    embeddings = get_embeddings()

    if force_rebuild and persist_directory.exists():
        for child in persist_directory.glob("**/*"):
            if child.is_file():
                child.unlink()
        for child in sorted(persist_directory.glob("**/*"), reverse=True):
            if child.is_dir():
                child.rmdir()
        persist_directory.rmdir()

    if persist_directory.exists():
        return Chroma(
            persist_directory=str(persist_directory),
            embedding_function=embeddings,
        )

    documents = load_documents(pdf_path)
    chunks = split_documents(documents)
    return Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),
    )


def answer_question(question: str, vectorstore: Chroma, llm_model: str) -> tuple[str, list[Document]]:
    llm = ChatOpenAI(model=llm_model, temperature=0)
    retrieved_docs = vectorstore.similarity_search(question, k=4)

    context = "\n\n".join(
        [
            f"[Page {doc.metadata.get('page', '?')}] {doc.page_content}"
            for doc in retrieved_docs
        ]
    )

    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for football rules questions.
Answer using ONLY the context below. If the answer is not in context, say you do not know.

Question:
{question}

Context:
{context}

Final answer in Brazilian Portuguese:
"""
    )

    response = llm.invoke(prompt.format(question=question, context=context))
    return response.content, retrieved_docs


def run_chat(pdf_path: Path, force_rebuild: bool, llm_model: str) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or .env file."
        )

    vectorstore = build_or_load_vectorstore(pdf_path, force_rebuild=force_rebuild)

    print("Football Rules RAG ready. Type your question or 'sair' to quit.")
    while True:
        question = input("\nPergunta: ").strip()
        if not question:
            continue
        if question.lower() in {"sair", "exit", "quit"}:
            print("Encerrando.")
            return

        answer, sources = answer_question(question, vectorstore, llm_model)
        print("\nResposta:")
        print(answer)
        print("\nFontes:")
        for doc in sources:
            page = doc.metadata.get("page", "?")
            print(f"- {doc.metadata.get('source_document', PDF_FILE)} | pagina {page}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG de regras do futebol com LangChain")
    parser.add_argument(
        "--pdf",
        default=PDF_FILE,
        help="Path to the source PDF file.",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Single question mode. If omitted, starts interactive chat.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild Chroma vector store from PDF.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        help=f"LLM model name. Default: {DEFAULT_LLM_MODEL}",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    pdf_path = Path(args.pdf).resolve()

    if args.question:
        vectorstore = build_or_load_vectorstore(pdf_path, force_rebuild=args.rebuild)
        answer, sources = answer_question(args.question, vectorstore, args.model)
        print("\nResposta:")
        print(answer)
        print("\nFontes:")
        for doc in sources:
            page = doc.metadata.get("page", "?")
            print(f"- {doc.metadata.get('source_document', PDF_FILE)} | pagina {page}")
        return

    run_chat(pdf_path, force_rebuild=args.rebuild, llm_model=args.model)


if __name__ == "__main__":
    main()
