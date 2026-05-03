# LLM Wiki Law
![img.png](images/img.png)
参考 Andrej Karpathy 的 LLM Wiki 模式构建的劳动法知识库问答系统。支持本地 Ollama 模型和 OpenAI 兼容 API，提供美观的 Web 界面。

## ✨ 功能特性

- 🎨 **美观的 Web 界面** - 现代化的聊天界面
- 📤 **文件上传** - 支持拖拽上传 PDF 文档
- 🔄 **增量索引** - 可选择文档重新解析构建索引
- ✅ **知识库选择** - 灵活选择用于问答的文档
- ⚡ **流式输出** - 大模型回答实时流式显示
- 📖 **Wiki 集成** - 查看结构化的 Wiki 知识库
- 📝 **完整日志追踪** - 记录从用户输入到回答的完整链路

## 📁 项目结构

```
llm_wiki_law/
├── pdfs/                    # 放置你的 PDF 文件
├── index/                   # 向量索引文件
├── wiki/                    # 结构化知识库
│   ├── index.md            # 内容索引
│   ├── log.md              # 操作日志
│   ├── sources/            # 源文件摘要
│   ├── concepts/           # 法律概念页面
│   ├── cases/              # 案例分析
│   └── topics/             # 主题汇总
├── static/                  # Web 静态文件
│   └── index.html          # 主页面
├── prompts/                 # 提示词文件
│   ├── ingest.md           # 摄入提示词
│   ├── query.md            # 查询提示词
│   └── lint.md             # 检查提示词
├── logs/                    # 日志文件目录
│   ├── chat_YYYY-MM-DD.jsonl  # 每日聊天日志
│   ├── chat.log            # 聊天系统日志
│   └── general.log         # 通用系统日志
├── src/
│   ├── app.py              # Flask Web 应用
│   ├── index.py            # 构建向量索引
│   ├── query.py            # 单次问答脚本
│   ├── chat.py             # 交互式问答脚本
│   ├── ingest.py           # 知识摄入脚本
│   ├── logger.py           # 日志系统
│   └── view_logs.py        # 日志查看工具
├── CLAUDE.md               # Wiki Schema 配置
├── .env                    # 环境变量配置
├── .env.example            # 环境变量示例
├── .gitignore              # Git 忽略文件
├── pyproject.toml          # 项目配置
├── run.sh                  # 启动脚本
├── LOGGING.md              # 日志系统使用说明
└── README.md               # 本文件
```

## 🚀 快速开始

### 1. 安装 Ollama

参考 [Ollama 官方文档](https://ollama.com/) 安装并启动 Ollama。

拉取所需的模型：
```bash
ollama pull nomic-embed-text  # 嵌入模型
ollama pull qwen2.5:7b       # 聊天模型（或其他你喜欢的模型）
```

### 2. 安装依赖

```bash
uv sync
```

### 3. 配置环境变量

`.env` 文件已自动创建，默认配置为 Ollama：

```
API_BASE_URL=http://localhost:11434/v1
API_KEY=ollama
EMBEDDING_MODEL=nomic-embed-text
CHAT_MODEL=qwen2.5:7b
```

### 4. 启动 Web 应用

#### 方式一：使用启动脚本（推荐）

```bash
./run.sh
```

#### 方式二：直接启动

```bash
uv run python src/app.py
```

然后在浏览器中打开：http://localhost:5000

## 📖 使用指南

### Web 界面使用

1. **上传文档**
   - 点击或拖拽 PDF 文件到上传区域
   - 文件会自动保存到 `pdfs/` 目录

2. **构建索引**
   - 勾选需要索引的文档
   - 点击"构建/更新索引"按钮
   - 等待索引构建完成

3. **开始问答**
   - 在输入框中输入问题
   - 按 Enter 或点击发送按钮
   - 观看回答实时流式输出

4. **选择知识库**
   - 在侧边栏勾选/取消勾选文档
   - 问答时仅使用选中的文档

5. **查看 Wiki**
   - 展开侧边栏的 "Wiki 知识库"
   - 查看结构化的知识库内容

### 命令行使用

如果更喜欢命令行，也可以使用原有脚本：

```bash
# 构建索引
uv run python src/index.py

# 单次问答
uv run python src/query.py "试用期最长多长时间？"

# 交互式问答
uv run python src/chat.py
```

## 🔧 配置说明

### 切换模型

修改 `.env` 文件：
```
CHAT_MODEL=llama3.1  # 使用其他模型
```

然后拉取模型：
```bash
ollama pull llama3.1
```

### 使用 OpenAI API

修改 `.env` 文件：
```
API_BASE_URL=https://api.openai.com/v1
API_KEY=sk-your-actual-api-key
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
```

## 📋 API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页 |
| `/api/documents` | GET | 列出文档 |
| `/api/upload` | POST | 上传文件 |
| `/api/index` | POST | 构建索引 |
| `/api/chat` | POST | 流式问答 |
| `/api/wiki` | GET | 获取 Wiki 索引 |

## 📊 日志系统

本项目集成了完整的日志追踪系统，记录从用户输入到回答的完整链路。

### 查看日志

```bash
# 列出今天的会话
python src/view_logs.py list

# 查看指定会话详情
python src/view_logs.py show <session_id>

# 查看统计信息
python src/view_logs.py stats
```

详细使用说明请参见 [LOGGING.md](LOGGING.md)

## 🎯 技术栈

- **Web 框架**: Flask
- **包管理**: uv
- **PDF 处理**: PyPDF
- **向量嵌入**: Ollama / OpenAI Embeddings
- **向量搜索**: NumPy + 余弦相似度
- **LLM 问答**: Ollama / OpenAI GPT (流式输出)
- **Token 管理**: tiktoken

## 📚 参考

- [Andrej Karpathy 的 LLM Wiki 理念](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
- [Ollama 官方文档](https://ollama.com/)
- [Flask 官方文档](https://flask.palletsprojects.com/)

## 📄 许可证

MIT
