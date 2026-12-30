import os
from dotenv import load_dotenv
from pymongo import MongoClient
from google import genai
from google.genai import types

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DB = os.getenv("MONGODB_DB", "bca_rag_hub")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "study_chunks")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBED_MODEL = "gemini-embedding-001"
INDEX_NAME = "vector_index"


def embed_query(client: genai.Client, query: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values


def vector_search(
    query: str,
    limit: int = 3,
    subject: str | None = None,
) -> list[dict]:
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    mongo_client = MongoClient(MONGODB_URI)
    collection = mongo_client[MONGODB_DB][MONGODB_COLLECTION]

    query_vector = embed_query(genai_client, query)

    search_stage = {
        "index": INDEX_NAME,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": max(limit * 20, 50),
        "limit": limit,
    }
    if subject:
        search_stage["filter"] = {"subject": subject}

    pipeline = [
        {"$vectorSearch": search_stage},
        {
            "$project": {
                "_id": 0,
                "source": 1,
                "subject": 1,
                "chunk_index": 1,
                "text": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    return list(collection.aggregate(pipeline))


if __name__ == "__main__":
    question = input("Ask a question about your notes: ").strip()
    results = vector_search(question, limit=3)

    if not results:
        print("\nNo matching chunks found.")
    else:
        print(f"\nTop {len(results)} retrieved chunks:\n")
        for i, doc in enumerate(results, start=1):
            print(f"[{i}] {doc['source']} (chunk {doc['chunk_index']}) | score={doc['score']:.4f}")
            print(f"    {doc['text']}\n")