#!/usr/bin/env python3
import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from src.logger import chat_logger, general_logger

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
        print(f"错误：未找到索引文件 {index_file}")
        print("请先运行 'python src/index.py' 构建索引。")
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

def generate_answer(query: str, context_chunks: list[dict], conversation_history: list = None, session_id: str = None, query_id: str = None) -> str:
    generation_start = time.time()
    
    context = "\n\n---\n\n".join([
        f"文档: {c['chunk']['document']}\n{c['chunk']['text']}"
        for c in context_chunks
    ])
    
    # 记录上下文
    if session_id and query_id:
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
{context}

请根据上述上下文回答问题。"""
    
    messages.append({"role": "user", "content": user_prompt})
    
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=2000
    )
    
    answer = response.choices[0].message.content
    generation_time = time.time() - generation_start
    
    # 记录助手响应
    if session_id and query_id:
        chat_logger.log_assistant_response(
            session_id=session_id,
            query_id=query_id,
            response=answer,
            model=CHAT_MODEL,
            generation_time=generation_time
        )
    
    general_logger.info(f"Answer generated in {generation_time:.2f}s")
    return answer

def print_banner():
    print("=" * 80)
    print("""
    ██╗     ██╗███╗   ███╗    ██╗    ██╗██╗██╗  ██╗██╗
    ██║     ██║████╗ ████║    ██║    ██║██║██║ ██╔╝██║
    ██║     ██║██╔████╔██║    ██║ █╗ ██║██║█████╔╝ ██║
    ██║     ██║██║╚██╔╝██║    ██║███╗██║██║██╔═██╗ ██║
    ███████╗██║██║ ╚═╝ ██║    ╚███╔███╔╝██║██║  ██╗██║
    ╚══════╝╚═╝╚═╝     ╚═╝     ╚══╝╚══╝ ╚═╝╚═╝  ╚═╝╚═╝
    """)
    print("=" * 80)
    print("💬 劳动法知识库 - 交互式问答系统")
    print("=" * 80)

def print_help():
    print("\n📋 命令帮助：")
    print("  /help  或 /h  - 显示帮助")
    print("  /clear 或 /c  - 清空对话历史")
    print("  /docs  或 /d  - 显示已索引文档")
    print("  /quit  或 /q  - 退出程序\n")

def main():
    print_banner()
    
    print("\n📂 正在加载索引...")
    try:
        index = load_index()
    except Exception as e:
        print(f"❌ 加载索引失败: {e}")
        general_logger.error(f"Failed to load index: {e}")
        return
    
    print(f"✅ 索引加载成功！")
    print(f"   - 文档数量: {len(index['documents'])}")
    print(f"   - 文本块数量: {len(index['chunks'])}")
    
    if index['documents']:
        print(f"   - 文档列表: {', '.join(index['documents'].keys())}")
    
    print_help()
    
    # 开始会话
    session_id = chat_logger.log_start_session({
        "mode": "interactive_cli",
        "index_documents": len(index['documents']),
        "index_chunks": len(index['chunks'])
    })
    general_logger.info(f"Interactive session started: {session_id}")
    
    conversation_history = []
    
    while True:
        try:
            user_input = input("\n🧑‍💼 请输入您的问题: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['/quit', '/q', 'exit', 'quit']:
                print("👋 再见！")
                general_logger.info(f"Session {session_id} ended by user")
                break
            
            if user_input.lower() in ['/help', '/h']:
                print_help()
                continue
            
            if user_input.lower() in ['/clear', '/c']:
                conversation_history = []
                print("✅ 对话历史已清空")
                continue
            
            if user_input.lower() in ['/docs', '/d']:
                print("\n📚 已索引的文档:")
                for doc_name, doc_info in index['documents'].items():
                    print(f"  - {doc_name} ({doc_info['num_chunks']} 个文本块)")
                continue
            
            # 记录用户查询
            query_id = chat_logger.log_user_query(
                session_id=session_id,
                query=user_input
            )
            
            print("\n🔍 正在搜索相关内容...")
            general_logger.info(f"Processing query [{query_id}]: {user_input}")
            
            # 生成嵌入
            embedding_start = time.time()
            query_embedding = get_embedding(user_input)
            embedding_time = time.time() - embedding_start
            general_logger.info(f"Embedding generated for query [{query_id}] in {embedding_time:.2f}s")
            
            # 搜索相关片段
            search_start = time.time()
            results = search_chunks(query_embedding, index)
            search_time = time.time() - search_start
            general_logger.info(f"Search completed for query [{query_id}] in {search_time:.2f}s, found {len(results)} results")
            
            if not results:
                print("❌ 未找到相关内容")
                chat_logger.log_retrieval(
                    session_id=session_id,
                    query_id=query_id,
                    results=[]
                )
                continue
            
            # 记录检索结果
            chat_logger.log_retrieval(
                session_id=session_id,
                query_id=query_id,
                results=results,
                query_embedding=query_embedding
            )
            
            print(f"📖 找到 {len(results)} 个相关片段:")
            for i, r in enumerate(results, 1):
                print(f"  {i}. {r['chunk']['document']} (相似度: {r['similarity']:.3f})")
            
            print("\n🤖 正在生成回答...")
            answer = generate_answer(user_input, results, conversation_history, session_id, query_id)
            
            print("\n" + "=" * 80)
            print("🤖 回答:")
            print("-" * 80)
            print(answer)
            print("=" * 80)
            
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": answer})
            
            if len(conversation_history) > 10:
                conversation_history = conversation_history[-10:]
            
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            general_logger.info(f"Session {session_id} ended by keyboard interrupt")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}")
            if 'query_id' in locals():
                chat_logger.log_error(
                    session_id=session_id,
                    query_id=query_id,
                    error=str(e),
                    step="main_loop"
                )
            general_logger.error(f"Error in session {session_id}: {str(e)}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
