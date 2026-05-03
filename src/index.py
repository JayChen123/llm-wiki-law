#!/usr/bin/env python3
import os
import sys
import json
import hashlib
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
import tiktoken
from openai import OpenAI
from logger import general_logger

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
        general_logger.error(f"PDF directory does not exist: {PDFS_DIR}")
        sys.exit(1)

    general_logger.info("Starting index build process")
    index_start = time.time()
    
    index = load_index()
    processed_files = set(index["documents"].keys())

    pdf_files = list(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {PDFS_DIR}")
        general_logger.warning(f"No PDF files found in {PDFS_DIR}")
        sys.exit(0)

    general_logger.info(f"Found {len(pdf_files)} PDF files to process")
    total_chunks_added = 0
    
    for pdf_path in pdf_files:
        file_name = pdf_path.name
        file_hash = get_file_hash(pdf_path)
        
        if file_name in processed_files:
            if index["documents"][file_name]["hash"] == file_hash:
                print(f"Skipping {file_name} (already processed and unchanged)")
                general_logger.info(f"Skipping {file_name} (unchanged)")
                continue
            else:
                print(f"Updating {file_name} (content changed)")
                general_logger.info(f"Updating {file_name} (content changed)")
                old_chunks = len([c for c in index["chunks"] if c["document"] == file_name])
                index["chunks"] = [c for c in index["chunks"] if c["document"] != file_name]
                index["embeddings"] = [e for i, e in enumerate(index["embeddings"]) 
                                     if index["chunks"][i]["document"] != file_name] if index["embeddings"] else []
                general_logger.info(f"Removed {old_chunks} old chunks for {file_name}")
        
        print(f"Processing {file_name}...")
        general_logger.info(f"Processing file: {file_name}")
        
        # 提取文本
        extract_start = time.time()
        text = extract_text_from_pdf(pdf_path)
        extract_time = time.time() - extract_start
        general_logger.info(f"Text extracted from {file_name} in {extract_time:.2f}s ({len(text)} characters)")
        
        # 分块
        split_start = time.time()
        chunks = split_text_into_chunks(text)
        split_time = time.time() - split_start
        print(f"  Split into {len(chunks)} chunks")
        general_logger.info(f"File {file_name} split into {len(chunks)} chunks in {split_time:.2f}s")
        
        if chunks:
            # 生成嵌入
            embedding_start = time.time()
            embeddings = get_embeddings(chunks)
            embedding_time = time.time() - embedding_start
            general_logger.info(f"Generated {len(embeddings)} embeddings for {file_name} in {embedding_time:.2f}s")
            
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                index["chunks"].append({
                    "document": file_name,
                    "chunk_id": i,
                    "text": chunk
                })
                index["embeddings"].append(embedding)
            
            total_chunks_added += len(chunks)
        
        index["documents"][file_name] = {
            "hash": file_hash,
            "path": str(pdf_path),
            "num_chunks": len(chunks)
        }
        
        print(f"  Done")
        general_logger.info(f"Completed processing {file_name}")

    save_index(index)
    total_time = time.time() - index_start
    
    print(f"\nIndex saved to {INDEX_DIR}")
    print(f"Total documents: {len(index['documents'])}")
    print(f"Total chunks: {len(index['chunks'])}")
    
    general_logger.info(f"Index build completed in {total_time:.2f}s")
    general_logger.info(f"Total documents: {len(index['documents'])}, Total chunks: {len(index['chunks'])}, New chunks added: {total_chunks_added}")

if __name__ == "__main__":
    main()
