from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import build_source_snippets, deduplicate_sources


class RAGPipeline:
    """Coordinates PDF ingestion, FAISS persistence, retrieval, and answer generation."""

    def __init__(
        self,
        vector_store_dir: Path,
        embedding_model: str = "text-embedding-3-small",
        llm_model: str = "gpt-4o-mini",
        top_k: int = 4,
    ) -> None:
        self.vector_store_dir = Path(vector_store_dir)
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.top_k = top_k

        # Approximate 500-token chunks using character sizing to avoid tokenizer downloads at startup.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
        self.llm = ChatOpenAI(model=self.llm_model, temperature=0)
        self.prompt = ChatPromptTemplate.from_template(
            """
You are an AI knowledge assistant for uploaded PDF documents.
Answer only from the provided context. If not found, say "Not found in documents".
Do not use outside knowledge.
If the answer is partially available, clearly state only what is supported by the context.

Question:
{question}

Context:
{context}
            """.strip()
        )
        self.vector_store = self._load_vector_store()

    def _index_ready(self) -> bool:
        """Return True when both FAISS index files are available on disk."""
        return (self.vector_store_dir / "index.faiss").exists() and (self.vector_store_dir / "index.pkl").exists()

    def _load_vector_store(self) -> FAISS | None:
        """Load a previously saved FAISS index if it exists."""
        if not self._index_ready():
            return None

        return FAISS.load_local(
            folder_path=str(self.vector_store_dir),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.COSINE,
        )

    def _save_vector_store(self) -> None:
        """Persist the current FAISS index to local disk for restart safety."""
        if self.vector_store is None:
            return
        self.vector_store.save_local(str(self.vector_store_dir))

    def has_documents(self) -> bool:
        """Expose whether any indexed documents are currently available."""
        return self.vector_store is not None and self.vector_store.index.ntotal > 0

    def ingest_pdf(self, pdf_path: Path) -> int:
        """Load a PDF, split it into chunks, embed the chunks, and save them into FAISS."""
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        if not pages:
            raise ValueError("The uploaded PDF did not contain any readable pages.")

        prepared_pages = []
        for page in pages:
            text = page.page_content.strip()
            if not text:
                continue
            page.metadata["source"] = pdf_path.name
            prepared_pages.append(page)

        if not prepared_pages:
            raise ValueError("The uploaded PDF does not contain extractable text.")

        chunks = self.text_splitter.split_documents(prepared_pages)
        if not chunks:
            raise ValueError("No chunks were created from the uploaded PDF.")

        for chunk in chunks:
            chunk.metadata["source"] = pdf_path.name

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                distance_strategy=DistanceStrategy.COSINE,
                normalize_L2=True,
            )
        else:
            self.vector_store.add_documents(chunks)

        self._save_vector_store()
        return len(chunks)

    def ask(self, question: str) -> dict[str, Any]:
        """Retrieve relevant context, run the strict answer prompt, and return sources and snippets."""
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question cannot be empty.")

        if not self.has_documents():
            raise ValueError("No indexed documents are available.")

        retrieved_docs = self.vector_store.similarity_search(clean_question, k=self.top_k)
        if not retrieved_docs:
            return {"answer": "Not found in documents", "sources": [], "snippets": []}

        context = self._format_context(retrieved_docs)
        prompt_value = self.prompt.format_prompt(question=clean_question, context=context)
        response = self.llm.invoke(prompt_value.to_messages())
        answer = response.content.strip() if isinstance(response.content, str) else "Not found in documents"

        return {
            "answer": answer or "Not found in documents",
            "sources": deduplicate_sources(retrieved_docs),
            "snippets": build_source_snippets(retrieved_docs),
        }

    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        """Build a compact context block with source and page labels for the prompt."""
        context_parts = []
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            page_label = f", page {page + 1}" if isinstance(page, int) else ""
            context_parts.append(f"[Source: {source}{page_label}]\n{doc.page_content.strip()}")
        return "\n\n".join(context_parts)
