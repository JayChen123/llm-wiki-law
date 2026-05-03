#!/usr/bin/env python3
import os
import sys
import json
import hashlib
import time
import numpy as np
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from flask_cors import CORS
from openai import OpenAI
from pypdf import PdfReader
import tiktoken
from src.logger import chat_logger, general_logger

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
PDFS_DIR = BASE_DIR / "pdfs"
INDEX_DIR = BASE_DIR / "index"
WIKI_DIR = BASE_DIR / "wiki"
STATIC_DIR = BASE_DIR / "static"

PDFS_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)
WIKI_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
CORS(app)

client = OpenAI(
    api_key=os.getenv("API_KEY", "ollama"),
    base_url=os.getenv("API_BASE_URL", "http://localhost:11434/v1")
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:7b")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K = int(os.getenv("TOP_K", 5))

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
    embeddings_file = INDEX_DIR / "embeddings.npy"
    
    if not index_file.exists():
        return {
            "documents": {},
            "chunks": [],
            "embeddings": []
        }
    
    with open(index_file, "r", encoding="utf-8") as f:
        index = json.load(f)
    
    if embeddings_file.exists():
        index["embeddings"] = np.load(embeddings_file).tolist()
    
    return index

def save_index(index: dict):
    index_file = INDEX_DIR / "index.json"
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    
    embeddings_file = INDEX_DIR / "embeddings.npy"
    if index["embeddings"]:
        np.save(embeddings_file, np.array(index["embeddings"]))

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

@app.route("/")
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(str(STATIC_DIR), path)

@app.route("/api/documents", methods=["GET"])
def list_documents():
    index = load_index()
    documents = []
    for doc_name, doc_info in index["documents"].items():
        documents.append({
            "name": doc_name,
            "path": doc_info.get("path", ""),
            "num_chunks": doc_info.get("num_chunks", 0),
            "hash": doc_info.get("hash", "")
        })
    
    pdf_files = [f.name for f in PDFS_DIR.glob("*.pdf")]
    
    return jsonify({
        "indexed": documents,
        "available": pdf_files
    })

@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are allowed"}), 400
    
    file_path = PDFS_DIR / file.filename
    file.save(str(file_path))
    
    return jsonify({
        "success": True,
        "filename": file.filename,
        "message": "File uploaded successfully"
    })

@app.route("/api/index", methods=["POST"])
def build_index():
    try:
        data = request.get_json() or {}
        selected_docs = data.get("documents", [])
        
        index = load_index()
        processed_files = set(index["documents"].keys())
        
        pdf_files = list(PDFS_DIR.glob("*.pdf"))
        if not pdf_files:
            return jsonify({"error": "No PDF files found"}), 400
        
        if selected_docs:
            pdf_files = [f for f in pdf_files if f.name in selected_docs]
        
        for pdf_path in pdf_files:
            file_name = pdf_path.name
            file_hash = get_file_hash(pdf_path)
            
            if file_name in processed_files:
                if index["documents"][file_name]["hash"] == file_hash:
                    continue
                else:
                    index["chunks"] = [c for c in index["chunks"] if c["document"] != file_name]
                    index["embeddings"] = [e for i, e in enumerate(index["embeddings"]) 
                                         if index["chunks"][i]["document"] != file_name] if index["embeddings"] else []
            
            text = extract_text_from_pdf(pdf_path)
            chunks = split_text_into_chunks(text)
            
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
        
        save_index(index)
        
        return jsonify({
            "success": True,
            "total_documents": len(index["documents"]),
            "total_chunks": len(index["chunks"])
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/chat", methods=["POST"])
def chat():
    session_id = None
    query_id = None
    start_time = time.time()
    
    try:
        data = request.get_json()
        query = data.get("query", "")
        selected_docs = data.get("documents", [])
        conversation_history = data.get("history", [])
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        # 记录会话开始
        session_id = chat_logger.log_start_session({
            "endpoint": "/api/chat",
            "selected_documents": selected_docs,
            "conversation_length": len(conversation_history)
        })
        
        # 记录用户查询
        query_id = chat_logger.log_user_query(
            session_id=session_id,
            query=query,
            selected_documents=selected_docs
        )
        
        general_logger.info(f"Processing query [{query_id}]: {query}")
        
        index = load_index()
        
        if selected_docs and index["chunks"]:
            filtered_chunks = []
            filtered_embeddings = []
            for i, chunk in enumerate(index["chunks"]):
                if chunk["document"] in selected_docs:
                    filtered_chunks.append(chunk)
                    if index["embeddings"] and i < len(index["embeddings"]):
                        filtered_embeddings.append(index["embeddings"][i])
            index["chunks"] = filtered_chunks
            index["embeddings"] = filtered_embeddings
        
        # 生成查询嵌入
        embedding_start = time.time()
        query_embedding = get_embeddings([query]) if query else []
        embedding_time = time.time() - embedding_start
        general_logger.info(f"Embedding generated for query [{query_id}] in {embedding_time:.2f}s")
        
        # 搜索相关片段
        search_start = time.time()
        results = search_chunks(query_embedding[0] if query_embedding else [], index) if index["chunks"] else []
        search_time = time.time() - search_start
        general_logger.info(f"Search completed for query [{query_id}] in {search_time:.2f}s, found {len(results)} results")
        
        # 记录检索结果
        chat_logger.log_retrieval(
            session_id=session_id,
            query_id=query_id,
            results=results,
            query_embedding=query_embedding[0] if query_embedding else None
        )
        
        context = ""
        if results:
            context = "\n\n---\n\n".join([
                f"文档: {c['chunk']['document']}\n{c['chunk']['text']}"
                for c in results
            ])
        
        # 记录上下文
        chat_logger.log_context(
            session_id=session_id,
            query_id=query_id,
            context=context,
            context_length=len(context)
        )
        
        system_prompt = """你是一个专业的劳动法律顾问。请基于提供的上下文信息回答用户的问题。

回答要求：
1. 只使用上下文中提供的信息，不要编造内容
2. 如果上下文中没有足够的信息回答问题，请明确说明
3. 引用来源文档名称
4. 回答要准确、简洁、专业
5. 使用中文回答"""
        
        messages = [{"role": "system", "content": system_prompt}]
        
        if conversation_history:
            messages.extend(conversation_history)
        
        user_prompt = f"""问题：{query}

上下文：
{context if context else '暂无上下文信息'}

请根据上述上下文回答问题。"""
        
        messages.append({"role": "user", "content": user_prompt})
        
        def generate():
            generation_start = time.time()
            full_response = ""
            
            try:
                stream = client.chat.completions.create(
                    model=CHAT_MODEL,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=2000,
                    stream=True
                )
                
                for chunk in stream:
                    if chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        full_response += content
                        yield content
                
                generation_time = time.time() - generation_start
                
                # 记录助手响应
                chat_logger.log_assistant_response(
                    session_id=session_id,
                    query_id=query_id,
                    response=full_response,
                    model=CHAT_MODEL,
                    generation_time=generation_time
                )
                
                total_time = time.time() - start_time
                general_logger.info(f"Query [{query_id}] completed in {total_time:.2f}s (generation: {generation_time:.2f}s)")
                
            except Exception as e:
                chat_logger.log_error(
                    session_id=session_id,
                    query_id=query_id,
                    error=f"Generation error: {str(e)}",
                    step="generation"
                )
                general_logger.error(f"Error during generation for query [{query_id}]: {str(e)}")
                raise
        
        return Response(stream_with_context(generate()), mimetype="text/plain")
        
    except Exception as e:
        if session_id and query_id:
            chat_logger.log_error(
                session_id=session_id,
                query_id=query_id,
                error=f"Chat error: {str(e)}",
                step="chat_endpoint"
            )
        general_logger.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/wiki", methods=["GET"])
def get_wiki_index():
    index_path = WIKI_DIR / "index.md"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            content = f.read()
        return jsonify({"content": content})
    return jsonify({"content": ""})

@app.route("/api/wiki/log", methods=["GET"])
def get_wiki_log():
    log_path = WIKI_DIR / "log.md"
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            content = f.read()
        return jsonify({"content": content})
    return jsonify({"content": ""})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5021, debug=True)
