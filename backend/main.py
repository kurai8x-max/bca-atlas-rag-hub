from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from backend.ask import ask_notes

app = FastAPI(
    title="BCA Atlas RAG Hub API",
    description="Multi-subject RAG study assistant backed by MongoDB Atlas Vector Search.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str
    limit: int = 3
    subject: str | None = None


@app.get("/")
def health_check():
    return {"status": "ok", "service": "BCA Atlas RAG Hub"}


@app.post("/ask")
def ask_endpoint(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, chunks = ask_notes(
        question=question,
        limit=payload.limit,
        subject=payload.subject,
    )
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {
                "source": c["source"],
                "subject": c.get("subject"),
                "chunk_index": c["chunk_index"],
                "score": round(c["score"], 4),
                "text": c["text"],
            }
            for c in chunks
        ],
    }