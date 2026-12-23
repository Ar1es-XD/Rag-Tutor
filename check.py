import os
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
topic_id = None

try:
    assert client.get("/").status_code == 200
    assert client.post("/upload", files={"file": ("empty.pdf", b"", "application/pdf")}).status_code == 400
    assert client.post("/upload", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}).status_code == 400

    with open("Sound.pdf", "rb") as f:
        res = client.post("/upload", files={"file": ("Sound.pdf", f, "application/pdf")})
    assert res.status_code == 200, res.text
    topic_id = res.json()["topicId"]

    imgs_res = client.get(f"/images/{topic_id}")
    assert imgs_res.status_code == 200
    imgs = imgs_res.json()
    assert len(imgs) == 6 and all("embedding" not in img for img in imgs)
    assert client.get("/images/invalid-id").status_code == 404

    assert client.post("/chat", json={"topicId": topic_id, "question": "   "}).status_code == 400
    assert client.post("/chat", json={"topicId": "invalid-id", "question": "hi"}).status_code == 404

    orig_generate = main.generate_answer
    try:
        main.generate_answer = lambda q, chunks: (
            "Sound is produced by vibrating vocal cords."
            if "human" in q.lower()
            else "I could not find that in the provided chapter."
        )

        hit = client.post("/chat", json={"topicId": topic_id, "question": "How is sound produced by humans?"})
        assert hit.status_code == 200, hit.text
        assert hit.json()["image"] == "/static/images/VocalCordsDiagram.png"

        miss = client.post("/chat", json={"topicId": topic_id, "question": "What is the capital of France?"})
        assert miss.status_code == 200, miss.text
        assert miss.json()["image"] is None
    finally:
        main.generate_answer = orig_generate

    print("All checks passed")
finally:
    if topic_id:
        path = main.TOPICS_DIR / f"{topic_id}.json"
        if path.exists():
            os.remove(path)
