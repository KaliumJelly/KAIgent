# KAIgent

KAIgent 是一个面向学习与研究场景的多工具 Agent 系统。项目采用 `Tool Decision → Planner → Researcher → Synthesizer` 的分层工作流，能够结合本地知识库检索、联网搜索、论文元信息检索和长期 Memory，为复杂学习问题生成结构化答案。

> 当前仓库为 GitHub 工程化版本：核心 Agent、HTTP API、Streamlit 前端、MCP 工具服务、评估脚本和 Docker 部署文件已拆分为独立模块。

## 核心能力

- **多阶段 Agent 工作流**：先判断工具需求，再规划子任务，并行调用工具，最后综合生成答案。
- **MCP 工具链**：提供 `rag_search`、`web_search`、`paper_search` 三类工具。
- **本地 RAG 集成**：`rag_search` 依赖 KAIStudy 的本地知识库检索能力。
- **长期 Memory**：支持跨会话记忆读取和异步更新。
- **FastAPI 服务**：通过 `api.server` 暴露 HTTP 查询接口。
- **Streamlit 前端**：通过 `app.py` 提供本地交互界面。
- **Docker 部署**：单 service 部署，RAG 代码、Qdrant 数据和 API key 均通过 volume 或环境变量提供。
- **Phoenix Trace**：可选接入 OpenTelemetry / Phoenix，用于观察 planner、tool call 和 synthesizer 的执行过程。

## 项目结构

```text
KAIgent/
├── agent/
│   ├── core.py           # Agent 核心逻辑
│   ├── memory.py         # 长期 Memory
│   └── mcp_servers.py    # MCP 工具服务端
├── api/
│   └── server.py         # FastAPI HTTP 服务
├── evaluation/
│   ├── run_eval.py
│   ├── generate_cache.py
│   └── generate_dataset.py
├── app.py                # Streamlit 前端
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements_lock.txt
├── .env.example
└── README.md
```

## 工具依赖

RAG 检索工具 `rag_search` 依赖 KAIStudy 提供的本地知识库服务。建议将两个项目放在同一父目录下：

```text
workspace/
├── KAIgent/
└── KAIStudy/
```

KAIStudy 仓库地址可在发布后补充：

```markdown
https://github.com/YOUR_USERNAME/KAIStudy
```

## 环境配置

复制环境变量模板：

```bash
cp .env.example .env
```

需要准备的本地 key 文件：

```text
KAIgent/DeepSeek_API.txt
KAIgent/Bocha_API.txt
KAIgent/SemanticScholar_API.txt   # 可选
KAIStudy/GLM_API.txt
```

这些文件已被 `.gitignore` 忽略，不应提交到 GitHub。

## 本地快速启动

安装依赖：

```bash
python -m pip install -r requirements.txt
```

启动 Streamlit：

```bash
streamlit run app.py
```

启动 FastAPI：

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

健康检查：

```bash
curl http://localhost:8000/health
```

## Docker 部署

先根据 `.env.example` 创建 `.env`，再执行：

```bash
docker compose up -d --build
```

停止服务：

```bash
docker compose down
```

## 评估脚本

评估相关脚本位于 `evaluation/`：

- `generate_dataset.py`：生成 Agent 评估候选题集
- `generate_cache.py`：批量运行 Agent 并缓存回答
- `run_eval.py`：使用 judge model 评估 Agent 回答质量

评估中间产物默认写入 `eval_outputs/`，该目录不会提交到 GitHub。

## 安全说明

仓库不会提交以下内容：

- `.env`
- `*_API.txt` / `*_api.txt`
- `logs/`
- `cache/`
- `eval_outputs/`
- Qdrant / RAG 数据目录

首次推送前建议执行：

```bash
git status --short --ignored
```

确认密钥、缓存、日志和大体积数据没有进入暂存区。
