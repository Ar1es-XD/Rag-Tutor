
import json
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import create_chunks, embed, extract_text, generate_answer, retrieve

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

TOPICS_DIR = Path("data/topics")
TOPICS_DIR.mkdir(parents=True, exist_ok=True)
NOT_FOUND_PHRASE = "could not find that in the provided chapter"


class ChatRequest(BaseModel):
    topicId: str
    question: str


def load_topic(topic_id: str):
    try:
        parsed_id = str(uuid.UUID(topic_id))
        with open(TOPICS_DIR / f"{parsed_id}.json") as f:
            return json.load(f)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Topic not found")


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload(file: UploadFile):
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(400, "Empty file")

    try:
        text = extract_text(pdf_bytes)
    except (RuntimeError, ValueError):
        raise HTTPException(400, "Invalid or unreadable PDF")

    chunks = create_chunks(text)
    if not chunks:
        raise HTTPException(400, "No readable text in PDF")

    embeddings = embed(chunks)
    topic_id = str(uuid.uuid4())

    with open(TOPICS_DIR / f"{topic_id}.json", "w") as f:
        json.dump({"chunks": chunks, "embeddings": embeddings}, f)

    return {"topicId": topic_id}


@app.post("/chat")
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Question cannot be empty")

    data = load_topic(req.topicId)
    chunks = retrieve(question, data["chunks"], data["embeddings"])
    answer = generate_answer(question, chunks)

    image = None
    if NOT_FOUND_PHRASE not in answer.lower():
        image = retrieve_image(question + " " + answer)

    return {"answer": answer, "image": image}


@app.get("/images/{topicId}")
def images(topicId: str):
    load_topic(topicId)
    return [
        {k: v for k, v in img.items() if k != "embedding"}
        for img in load_images()
    ]


def load_images():
    with open("data/images.json") as f:
        return json.load(f)


def retrieve_image(text):
    images = [img for img in load_images() if "embedding" in img]
    if not images:
        return None

    query = np.array(embed(text))
    embeddings = np.array([img["embedding"] for img in images])
    scores = embeddings @ query
    index = int(np.argmax(scores))

    if scores[index] < 0.3:
        return None

    return "/static/images/" + images[index]["filename"]

