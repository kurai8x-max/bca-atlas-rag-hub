import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DB = os.getenv("MONGODB_DB", "bca_rag_hub")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "study_chunks")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBED_MODEL = "gemini-embedding-001"


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def embed_texts(client: genai.Client, texts: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return [emb.values for emb in response.embeddings]


def main():
    if not MONGODB_URI or not GEMINI_API_KEY:
        raise ValueError("Missing MONGODB_URI or GEMINI_API_KEY in .env")

    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    mongo_client = MongoClient(MONGODB_URI)
    collection = mongo_client[MONGODB_DB][MONGODB_COLLECTION]

    data_dir = Path("sample_data")
    files = [p for p in data_dir.iterdir() if p.suffix.lower() in {".txt", ".md", ".pdf"}]
    if not files:
        print("No .txt, .md, or .pdf files found in sample_data/")
        return

    # Clear old sample chunks so re-running doesn't duplicate data
    collection.delete_many({})

    total_docs = 0
    for file_path in files:
        raw_text = read_file(file_path)
        chunks = chunk_text(raw_text)
        vectors = embed_texts(genai_client, chunks)

        docs = []
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
            docs.append({
                "source": file_path.name,
                "subject": "C Programming",
                "chunk_index": idx,
                "text": chunk,
                "embedding": vector,
            })

        collection.insert_many(docs)
        total_docs += len(docs)
        print(f"Uploaded {len(docs)} chunks from {file_path.name} (dim={len(vectors[0])})")

    print(f"Done! Total chunks in {MONGODB_DB}.{MONGODB_COLLECTION}: {total_docs}")


if __name__ == "__main__":
    main()