import numpy as np 
import os 

import fitz 
from sentence_transformers import SentenceTransformer
from groq import Groq 
from dotenv import load_dotenv 

load_dotenv()

model = SentenceTransformer("all-MiniLM-L6-v2")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def extract_text(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes,filetype="pdf")
    text = " ".join(page.get_text() for page in doc)
    doc.close()
    return text 


def create_chunks(text,size = 150 , overlap = 30):
    words = text.split()
    return [
        " ".join(words[i:i+size])
        for i in range(0,len(words),size-overlap)
    ]
    
def embed(text):
    return model.encode(text,
                        normalize_embeddings=True
                        ).tolist()
    
    
def retrieve(question ,chunks , embeddings,k=3):
    query = np.array(embed(question))
    scores = np.array(embeddings) @ query 
    
    indices = scores.argsort()[-k:][::-1]
    