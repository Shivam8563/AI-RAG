import re
from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer("all-MiniLM-L6-v2")

def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing spaces from each line
    text = "\n".join(line.strip() for line in text.splitlines())
    return text.strip()

def search(query, data, top_k=3):

    query_embedding = model.encode(query)

    results = []

    for item in data:

        stored_embedding = np.array(item["embedding"])

        similarity = np.dot(query_embedding, stored_embedding) / (
            np.linalg.norm(query_embedding)
            * np.linalg.norm(stored_embedding)
        )

        results.append({
            "chunk_id": item["chunk_id"],
            "text": item["text"],
            "score": float(similarity)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]