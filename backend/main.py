import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAIError
from pydantic import BaseModel

load_dotenv()

from services.chunking import chunk_text
from services.embeddings import embed_texts
from services.llm import answer_question
from services.pdf import extract_text
from services.vectorstore import load as load_index
from services.vectorstore import save as save_index

app = FastAPI(title="docQA", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(OpenAIError)
async def openai_exception_handler(_request: Request, exc: OpenAIError):
    return JSONResponse(
        status_code=502,
        content={"detail": f"Upstream OpenAI error: {exc}"},
    )

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    doc_id = str(uuid.uuid4())
    contents = await file.read()
    file_path = UPLOAD_DIR / f"{doc_id}.pdf"
    file_path.write_bytes(contents)

    text = extract_text(file_path)
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text extracted — PDF may be scanned/image-based",
        )

    chunks = chunk_text(text)
    embeddings = embed_texts(chunks)
    save_index(doc_id, chunks, embeddings)

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "size_bytes": len(contents),
        "text_length": len(text),
        "num_chunks": len(chunks),
    }


class AskRequest(BaseModel):
    doc_id: str
    question: str
    k: int = 4


@app.post("/ask")
def ask(request: AskRequest):
    try:
        index, chunks = load_index(request.doc_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Document {request.doc_id} not found")

    query_embedding = embed_texts([request.question])
    distances, indices = index.search(query_embedding, request.k)

    hits = [(int(i), float(d)) for i, d in zip(indices[0], distances[0]) if i != -1]
    retrieved_chunks = [chunks[i] for i, _ in hits]

    answer = answer_question(request.question, retrieved_chunks)

    return {
        "doc_id": request.doc_id,
        "question": request.question,
        "answer": answer,
        "sources": [
            {"chunk_index": i, "distance": d, "text": chunks[i]}
            for i, d in hits
        ],
    }
