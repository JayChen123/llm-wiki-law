#!/usr/bin/env python3
import os
import sys
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
INDEX_DIR = BASE_DIR / "index"

client = OpenAI(
    api_key=os.getenv("API_KEY", "ollama"),
    base_url=os.getenv("API_BASE_URL", "http://localhost:11434/v1")
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1")
TOP_K = int(os.getenv("TOP_K", 5))

def load_index() -> dict:
    index_file = INDEX_DIR / "index.json"
    embeddings_file = INDEX_DIR / "embeddings.npy"
    
    if not index_file.exists():
        print(f"Error: Index not found at {index_file}")
        print("Please run 'python src/index.py' first to build the index.")
        sys.exit(1)
    
    with open(index_file, "r", encoding="utf-8") as f:
        index = json.load(f)
    
    if embeddings_file.exists():
        index["embeddings"] = np.load(embeddings_file)
    
    return index

def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(input=[text], model=EMBEDDING_MODEL)
    return response.data[0].embedding

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search_chunks(query_embedding: list[float], index: dict) -> list[dict]:
    if not index["chunks"] or not len(index["embeddings"]):
        return []
    
    query_vec = np.array(query_embedding)
    embeddings = np.array(index["embeddings"])
    
    similarities = [cosine_similarity(query_vec, emb) for emb in embeddings]
    
    results = []
    for i, sim in enumerate(similarities):
        results.append({
            "chunk": index["chunks"][i],
            "similarity": sim
        })
    
    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results[:TOP_K]

def generate_answer(query: str, context_chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join([
        f"Document: {c['chunk']['document']}\n{c['chunk']['text']}"
        for c in context_chunks
    ])
    
    system_prompt = """你是一个专业的法律文档助手。请基于提供的上下文信息回答用户的问题。

回答要求：
1. 只使用上下文中提供的信息，不要编造内容
2. 如果上下文中没有足够的信息回答问题，请明确说明
3. 引用来源文档名称
4. 回答要准确、简洁、专业
5. 使用中文回答"""

    user_prompt = f"""问题：{query}

上下文：
{context}

请根据上述上下文回答问题。"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
        max_tokens=2000
    )
    
    return response.choices[0].message.content

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/query.py <your question>")
        print("Example: python src/query.py \"什么是合同法的基本原则？\"")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    
    print(f"Loading index...")
    index = load_index()
    
    if not index["chunks"]:
        print("Error: No chunks found in index.")
        sys.exit(1)
    
    print(f"Generating embedding for query...")
    query_embedding = get_embedding(query)
    
    print(f"Searching relevant chunks...")
    results = search_chunks(query_embedding, index)
    
    if not results:
        print("No relevant chunks found.")
        sys.exit(0)
    
    print(f"\nFound {len(results)} relevant chunks:\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['chunk']['document']} (similarity: {r['similarity']:.3f})")
        print(f"   Preview: {r['chunk']['text'][:100]}...\n")
    
    print(f"Generating answer...\n")
    answer = generate_answer(query, results)
    print("=" * 80)
    print(answer)
    print("=" * 80)

if __name__ == "__main__":
    main()
