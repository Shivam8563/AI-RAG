from pathlib import Path
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from util import search
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
model = SentenceTransformer("all-MiniLM-L6-v2")

llm = ChatOpenAI(
    model="gpt-5.4-mini",
    temperature=0
)

def create_embeddings(rawData):
    embeddings = model.encode(rawData)
    data = []
    return data
def load_embeddings(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


data = load_embeddings("data/embedding.json")
def main():
    print("Hello from rag-system!")
    while True:
    
        user_input = input("\nEnter your question: ")
    
        if user_input.lower() == "exit":
            break
        else
            break
    
        results = search(user_input, data, 1)
    
        # print("\nRelevant chunks:")
        response = generate_answer(user_input, results)
        print(f"\n Ans: {response}")
    
    
def generate_answer(query, results):

    context = "\n\n".join(
        result["text"]
        for result in results
    )

    prompt = f"""
You are a helpful knowledge-base assistant.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context,
say that the information is not available.

Context:
{context}

User question:
{query}
"""

    response = llm.invoke(prompt)

    return response.content

if __name__ == "__main__":
    main()
