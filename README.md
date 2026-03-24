# AI Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) chatbot built with FastAPI, OpenAI, LangChain, and FAISS. Users upload PDF documents and ask questions. The assistant answers only from indexed document content and returns source references.

## Features

- PDF upload and indexing via `POST /upload`
- FAISS-based local vector store persistence
- OpenAI embeddings with `text-embedding-3-small`
- OpenAI chat generation with `gpt-4o-mini`
- Strict grounding prompt to reduce hallucinations
- Source file names and snippets returned with answers
- Optional Streamlit chat UI
- Dockerfile for deployment

## Project Structure

```text
.
├── main.py
├── rag_pipeline.py
├── utils.py
├── streamlit_app.py
├── requirements.txt
├── Dockerfile
├── .env
└── data/
    ├── uploads/
    └── vector_store/
```

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Update environment variables in `.env`:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
API_BASE_URL=http://localhost:8000
```

4. Start the FastAPI server:

```bash
uvicorn main:app --reload
```

5. Optional: start the Streamlit UI in a second terminal:

```bash
streamlit run streamlit_app.py
```

## API Endpoints

### `POST /upload`

Upload and index a PDF file.

Example:

```bash
curl -X POST "http://localhost:8000/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/absolute/path/to/your-document.pdf"
```

Sample response:

```json
{
  "message": "PDF uploaded and indexed successfully.",
  "filename": "your-document.pdf",
  "chunks_indexed": 12
}
```

### `POST /ask`

Ask a question about indexed documents.

Example:

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the refund policy?"
  }'
```

Sample response:

```json
{
  "answer": "The refund policy states that customers can request a refund within 30 days of purchase.",
  "sources": ["your-document.pdf"],
  "snippets": [
    "your-document.pdf (page 2): Customers may request a refund within 30 days of purchase if..."
  ]
}
```

## Docker

Build and run:

```bash
docker build -t ai-knowledge-assistant .
docker run --env-file .env -p 8000:8000 ai-knowledge-assistant
```

## Notes

- Answers are constrained by the prompt: if the answer is not supported by retrieved context, the model is instructed to return `Not found in documents`.
- FAISS data is stored locally under `data/vector_store/`.
- Uploaded PDFs are stored under `data/uploads/`.
