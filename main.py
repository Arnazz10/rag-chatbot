import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_pipeline import RAGPipeline
from utils import ensure_directories, is_pdf_file, save_upload_file

load_dotenv()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question about uploaded documents.")


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    snippets: list[str] = Field(default_factory=list)


app = FastAPI(
    title="AI Knowledge Assistant",
    version="1.0.0",
    description="RAG-based chatbot that answers strictly from uploaded PDF documents.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
VECTOR_DIR = BASE_DIR / "data" / "vector_store"
ensure_directories([UPLOAD_DIR, VECTOR_DIR])

rag_pipeline = RAGPipeline(
    vector_store_dir=VECTOR_DIR,
    llm_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    top_k=int(os.getenv("TOP_K", "4")),
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Basic liveness check for container and deployment probes."""
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, object]:
    """Upload a PDF, split it into chunks, embed it, and persist it in FAISS."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file name is required.")

    if not is_pdf_file(file.filename, file.content_type):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        saved_path = await save_upload_file(file, UPLOAD_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to store PDF: {exc}") from exc

    try:
        indexed_chunks = rag_pipeline.ingest_pdf(saved_path)
    except ValueError as exc:
        if saved_path.exists():
            os.remove(saved_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if saved_path.exists():
            os.remove(saved_path)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc

    return {
        "message": "PDF uploaded and indexed successfully.",
        "filename": saved_path.name,
        "chunks_indexed": indexed_chunks,
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest) -> AskResponse:
    """Retrieve relevant chunks and answer only from the indexed document context."""
    if not rag_pipeline.has_documents():
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a PDF first.")

    try:
        result = rag_pipeline.ask(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {exc}") from exc

    return AskResponse(**result)
