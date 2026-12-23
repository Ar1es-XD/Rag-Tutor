import os
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2")
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        _client = Groq(api_key=api_key)
    return _client


def extract_text(pdf_bytes):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        return " ".join(page.get_text() for page in doc)


def create_chunks(text, size=150, overlap=30):
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i : i + size]))
        if i + size >= len(words):
            break
    return chunks


def embed(text):
    return model.encode(text, normalize_embeddings=True).tolist()


def retrieve(question, chunks, embeddings, k=3):
    if not chunks:
        return []
    query = np.array(embed(question))
    scores = np.array(embeddings) @ query
    indices = scores.argsort()[-k:][::-1]
    return [chunks[i] for i in indices]


def generate_answer(question, chunks):
    context = "\n\n".join(chunks)

    response = _get_client().chat.completions.create(
        model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI tutor. "
                    "Answer using only the provided chapter context. "
                    "Explain in simple language using plain text without markdown formatting. "
                    "If the answer is not in the context, reply with: "
                    "'I could not find that in the provided chapter.'"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.2,
        max_tokens=500,
    )

    return response.choices[0].message.content
