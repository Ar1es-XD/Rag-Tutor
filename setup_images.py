import json 
from rag import embed

with open("data/images.json") as f:
    images = json.load(f)

for img in images:
    text = img["description"] + " " + " ".join(img["keywords"])
    img["embedding"] = embed(text)
    
with open("data/images.json" ,"w") as f:
    json.dump(images,f,indent = 2)
    
print("Image embeddings generated")