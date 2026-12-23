
import json
import uuid
import numpy as np

from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag import extract_text , create_chunks ,embed
from rag import retrieve , generate_answer 

app = FastAPI()

app.mount("/static" , StaticFiles(directory="static"),name="static")

Path("data/topics").mkdir(parents=True,exist_ok=True)

class ChatRequest(BaseModel):
    topicId: str
    question: str
    

@app.get("/")

def home():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload(file: UploadFile):
    text = extract_text(await file.read())
    chunks = create_chunks(text)
    
    if not chunks:
        raise HTTPException(400,"No readable text in PDF")
    
    embeddings = embed(chunks)
    topic_id = str(uuid.uuid4())
    
    data = {
        "chunks" : chunks,
        "embeddings" : embeddings
    }
    with open(f"data.topics/{topic_id}.json" , "w") as f:
        json.dump(data,f)
        
    return {"topicId":topic_id}


@app.post("/chat")

def chat(req:ChatRequest):
    try:
        topic_id = str(uuid.UUID(req.topicId))
        with open(f"data/topics/{topic_id}.json") as f:
            data = json.load(f)
            
    except(ValueError,FileNotFoundError):
        raise HTTPException(404,"Topic not found")
    
    chunks = retrieve(
        req.question,
        data["chunks"],
        data["embeddings"]
    )
    
    answer = generate_answer(req.question , chunks)
    image = retrieve_image(req.question + " " + answer)
    
    return {
        "answer" : answer,
        "image" : image
    }
    
    
    
@app.get("/images/{topicId}")

def images(topicId: str):
    return load_images()

def load_images():
    with open("data/images.json") as f:
        return json.load(f)
    
def retrieve_image(text):
    images = load_images()
    
    if not images:
        return None 
    
    query = np.array(embed(text))
    embeddings = np.array([img["embedding"] for img in images])
    
    scores  = embeddings @ query 
    
    index = int(np.argmax(scores))

    if scores[index] < 0.3:
        return None 
    
    return "/static/images/" + images[index]["filename"]
