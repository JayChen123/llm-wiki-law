#!/usr/bin/env python3
import os
import sys
import json
import hashlib
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
import tiktoken
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
PDFS_DIR = BASE_DIR / "pdfs"
INDEX_DIR = BASE_DIR / "index"
INDEX_DIR.mkdir(exist_ok=True)

client = OpenAI(
    api_key=os.getenv("API_KEY", "ollama"),
    base_url=os.getenv("API_BASE_URL", "http://localhost:11434/v1")
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

tokenizer = tiktoken.get_encoding("cl100k_base")

def get_file_hash(file_path: Path) -> str:
    hash_obj = hashlib.md5()
    with open(file_path, "rb") as f:
        hash_obj.update(f.read())
    return hash_obj.hexdigest()

def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n\n"
    return text

def split_text_into_chunks(text: str) -> list[str]:
    tokens = tokenizer.encode(text)
    chunks = []
    i = 0
    while i < len(tokens):
        chunk_tokens = tokens[i:i + CHUNK_SIZE]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def get_embeddings(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [data.embedding for data in response.data]

def load_index() -> dict:
    index_file = INDEX_DIR / "index.json"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "documents": {},
        "chunks": [],
        "embeddings": []
    }

def save_index(index: dict):
    index_file = INDEX_DIR / "index.json"
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    
    embeddings_file = INDEX_DIR / "embeddings.npy"
    if index["embeddings"]:
        np.save(embeddings_file, np.array(index["embeddings"]))

def main():
    if not PDFS_DIR.exists():
        print(f"Error: {PDFS_DIR} does not exist")
        sys.exit(1)

    index = load_index()
    processed_files = set(index["documents"].keys())

    pdf_files = list(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PDFS_DIR}")
        sys.exit(0)

    for pdf_path in pdf_files:
        file_name = pdf_path.name
        file_hash = get_file_hash(pdf_path)
        
        if file_name in processed_files:
            if index["documents"][file_name]["hash"] == file_hash:
                print(f"Skipping {file_name} (already processed and unchanged)")
                continue
            else:
                print(f"Updating {file_name} (content changed)")
                index["chunks"] = [c for c in index["chunks"] if c["document"] != file_name]
                index["embeddings"] = [e for i, e in enumerate(index["embeddings"]) 
                                     if index["chunks"][i]["document"] != file_name] if index["embeddings"] else []
        
        print(f"Processing {file_name}...")
        text = extract_text_from_pdf(pdf_path)
        chunks = split_text_into_chunks(text)
        
        print(f"  Split into {len(chunks)} chunks")
        
        if chunks:
            embeddings = get_embeddings(chunks)
            
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                index["chunks"].append({
                    "document": file_name,
                    "chunk_id": i,
                    "text": chunk
                })
                index["embeddings"].append(embedding)
        
        index["documents"][file_name] = {
            "hash": file_hash,
            "path": str(pdf_path),
            "num_chunks": len(chunks)
        }
        
        print(f"  Done")

    save_index(index)
    print(f"\nIndex saved to {INDEX_DIR}")
    print(f"Total documents: {len(index['documents'])}")
    print(f"Total chunks: {len(index['chunks'])}")

if __name__ == "__main__":
    main()
