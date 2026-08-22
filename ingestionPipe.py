from pathlib import Path
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
from sentence_transformers import SentenceTransformer
from util import normalize_text

model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embeddings(chunks):
    embeddings = model.encode(chunks)

    data = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        data.append({
            "chunk_id": i,
            "text": chunk,
            "embedding": embedding.tolist()
        })

    return data

def load_text(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def split_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    return chunks

def save_embeddings(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)

def main():
    print("Hello from rag-system!")
    print(f"Starting Text loading ... \n")
    text = load_text("data/info.txt")
    print(f"Starting normalize_text ... \n")
    normalized_text = normalize_text(text)
    print(f"Starting chunks ... \n")
    chunks = split_text(normalized_text)
    print(f"Starting embeddData ... \n")
    embeddData = create_embeddings(chunks)
    print(f"Starting save_embeddings ... \n")
    save_embeddings(embeddData, "data/embedding.json")
    print(f"======= Task completed ======= \n")




if __name__ == "__main__":
    main()
