#!/usr/bin/env python3
import os
import json
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

BASE_DIR = Path(__file__).parent.parent
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# 设置标准日志格式
def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # 创建格式化器
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器（如果指定了日志文件）
    if log_file:
        file_handler = logging.FileHandler(LOGS_DIR / log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# 创建主日志记录器
general_logger = setup_logger('law_wiki', 'general.log')

class ChatLogger:
    def __init__(self):
        self.current_session_id = str(uuid.uuid4())[:8]
        self.current_log_file = None
        self.logger = setup_logger('chat_logger', 'chat.log')
    
    def _get_log_file_path(self, date: Optional[str] = None) -> Path:
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        return LOGS_DIR / f"chat_{date}.jsonl"
    
    def _ensure_log_file(self):
        if self.current_log_file is None:
            self.current_log_file = self._get_log_file_path()
    
    def log_start_session(self, metadata: Optional[Dict[str, Any]] = None) -> str:
        self._ensure_log_file()
        session_id = str(uuid.uuid4())
        
        log_entry = {
            "type": "session_start",
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.info(f"Session started: {session_id}")
        return session_id
    
    def log_user_query(
        self,
        session_id: str,
        query: str,
        selected_documents: Optional[List[str]] = None
    ) -> str:
        self._ensure_log_file()
        query_id = str(uuid.uuid4())
        
        log_entry = {
            "type": "user_query",
            "session_id": session_id,
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "selected_documents": selected_documents or []
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.info(f"User query [{query_id}]: {query}")
        return query_id
    
    def log_retrieval(
        self,
        session_id: str,
        query_id: str,
        results: List[Dict[str, Any]],
        query_embedding: Optional[List[float]] = None
    ):
        self._ensure_log_file()
        
        formatted_results = []
        for r in results:
            formatted_results.append({
                "document": r["chunk"]["document"],
                "chunk_id": r["chunk"]["chunk_id"],
                "similarity": float(r["similarity"]),
                "text_preview": r["chunk"]["text"][:200] + "..." if len(r["chunk"]["text"]) > 200 else r["chunk"]["text"]
            })
        
        log_entry = {
            "type": "retrieval",
            "session_id": session_id,
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "num_results": len(results),
            "results": formatted_results,
            "query_embedding_sample": query_embedding[:10] if query_embedding else None  # 只记录前10个维度作为样本
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.info(f"Retrieval completed for query [{query_id}]: {len(results)} results found")
    
    def log_context(
        self,
        session_id: str,
        query_id: str,
        context: str,
        context_length: int = 0
    ):
        self._ensure_log_file()
        
        log_entry = {
            "type": "context",
            "session_id": session_id,
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "context": context,
            "context_length": context_length
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.info(f"Context prepared for query [{query_id}]: {context_length} characters")
    
    def log_assistant_response(
        self,
        session_id: str,
        query_id: str,
        response: str,
        model: Optional[str] = None,
        generation_time: Optional[float] = None
    ):
        self._ensure_log_file()
        
        log_entry = {
            "type": "assistant_response",
            "session_id": session_id,
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "response": response,
            "model": model,
            "generation_time": generation_time
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.info(f"Assistant response generated for query [{query_id}] using model {model}")
    
    def log_error(
        self,
        session_id: str,
        query_id: Optional[str],
        error: str,
        error_details: Optional[str] = None,
        step: Optional[str] = None
    ):
        self._ensure_log_file()
        
        log_entry = {
            "type": "error",
            "session_id": session_id,
            "query_id": query_id,
            "timestamp": datetime.now().isoformat(),
            "error": error,
            "error_details": error_details,
            "step": step
        }
        
        with open(self.current_log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        self.logger.error(f"Error in session [{session_id}], query [{query_id}], step [{step}]: {error}")
    
    def get_logs(self, date: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        log_file = self._get_log_file_path(date)
        
        if not log_file.exists():
            return []
        
        logs = []
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    logs.append(json.loads(line.strip()))
                except:
                    continue
        
        return logs[-limit:]
    
    def get_sessions(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        logs = self.get_logs(date)
        sessions = {}
        
        for log in logs:
            session_id = log.get("session_id")
            if session_id not in sessions:
                sessions[session_id] = {
                    "session_id": session_id,
                    "start_time": None,
                    "queries": 0,
                    "last_activity": None
                }
            
            if log["type"] == "session_start":
                sessions[session_id]["start_time"] = log["timestamp"]
            
            if log["type"] == "user_query":
                sessions[session_id]["queries"] += 1
            
            sessions[session_id]["last_activity"] = log["timestamp"]
        
        return list(sessions.values())
    
    def get_session_logs(self, session_id: str, date: Optional[str] = None) -> List[Dict[str, Any]]:
        logs = self.get_logs(date)
        return [log for log in logs if log.get("session_id") == session_id]

chat_logger = ChatLogger()
