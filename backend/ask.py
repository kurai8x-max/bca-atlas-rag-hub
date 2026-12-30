import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from backend.retrieval import vector_search

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = "gemini-3.5-flash-lite"


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk["source"]
        idx = chunk["chunk_index"]
        text = chunk["text"]
        context_blocks.append(f"[{i}] Source: {source} (chunk {idx})\n{text}")

    context = "\n\n".join(context_blocks)
    return (
        "Answer the user's question using ONLY the context below.\n"
        "Cite sources inline like [source, chunk X].\n"
        "If the answer is not in the context, reply exactly: "
        "'Not found in your uploaded notes.'\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}"
    )


def ask_notes(question: str, limit: int = 3, subject: str | None = None) -> tuple[str, list[dict]]:
    chunks = vector_search(question, limit=limit, subject=subject)
    if not chunks:
        return "Not found in your uploaded notes.", []

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = build_prompt(question, chunks)

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return response.text.strip(), chunks


if __name__ == "__main__":
    print("BCA Atlas RAG Hub — Type 'exit' to quit.\n")
    while True:
        question = input("Ask your notes: ").strip()
        if not question or question.lower() == "exit":
            break

        answer, chunks = ask_notes(question)
        print("\n--- ANSWER ---")
        print(answer)
        print("\n--- SOURCES USED ---")
        for c in chunks:
            print(f"- {c['source']} (chunk {c['chunk_index']}, score={c['score']:.4f})")
        print()