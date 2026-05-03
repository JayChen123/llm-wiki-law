#!/bin/bash
cd "$(dirname "$0")"

echo "=========================================="
echo "   LLM Wiki Law - 劳动法知识库"
echo "=========================================="
echo ""

# 检查 Ollama 是否运行
if pgrep -x "ollama" > /dev/null; then
    echo "✅ Ollama 正在运行"
else
    echo "⚠️  警告: Ollama 未运行"
    echo "   请先启动 Ollama: ollama serve"
fi

# 检查模型
echo ""
echo "📦 检查模型..."
if ollama list | grep -q "nomic-embed-text"; then
    echo "✅ nomic-embed-text (嵌入模型)"
else
    echo "❌ nomic-embed-text 未安装"
    echo "   运行: ollama pull nomic-embed-text"
fi

if ollama list | grep -q "qwen2.5:7b"; then
    echo "✅ qwen2.5:7b (聊天模型)"
else
    echo "⚠️  qwen2.5:7b 未找到"
    echo "   你可以修改 .env 文件使用其他模型"
fi

echo ""
echo "🚀 启动 Web 服务器..."
echo "   访问地址: http://localhost:5000"
echo ""
echo "按 Ctrl+C 停止服务器"
echo "=========================================="
echo ""

uv run python src/app.py
