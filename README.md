# KAIgent

<p align="right">
  <a href="./README.md">中文</a> | <a href="./README_EN.md">English</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Agent-Planner%20%2B%20Researcher%20%2B%20Synthesizer-7E22CE?style=flat-square" alt="Agent">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Trace-Phoenix%20%2B%20OpenTelemetry-F97316?style=flat-square" alt="Trace">
</p>

KAIgent 是一个面向学习与研究场景的多工具 Agent 系统，采用 **Tool Decision → Planner → Researcher → Synthesizer** 的分层工作流，将本地 RAG、Web Search、Paper Search、长期 Memory、FastAPI 服务、Docker 部署和 Phoenix Trace 可观测性整合到同一个工程中。

系统可以独立作为 Streamlit 本地助手使用，也可以通过 FastAPI 暴露为 HTTP 服务；其中 `rag_search` 工具依赖 KAIStudy 的本地知识库检索能力，适合回答课程资料、论文笔记和个人学习文档中的问题。

---

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {
  "primaryColor": "#EEF2FF",
  "primaryBorderColor": "#8B5CF6",
  "lineColor": "#6B7280",
  "clusterBkg": "#F0F4FF",
  "clusterBorder": "#C7D2FE"
}}}%%
flowchart LR
    %% Layer 1: Interfaces & Services
    subgraph IS[Interfaces & Services]
        UQ[User Query] --> EP{Entry Point}
        EP --> ST[Streamlit UI]
        EP --> FA[FastAPI Service]
        ENV[.env / API Key Files] --> DC[Docker Compose]
        DC --> FA
    end

    %% Layer 2: Planning
    EP --> TD[Tool Decision]
    TD --> PL[Planner<br/>task decomposition]
    PL --> RS[Researcher<br/>multi-tool execution]

    %% Layer 3: Research Tools
    subgraph RT[Research Tools]
        RG[rag_search<br/>KAIStudy local RAG]
        WS[web_search<br/>Bocha Web Search]
        PS[paper_search<br/>Semantic Scholar]
    end

    RS --> RG
    RS --> WS
    RS --> PS

    RG --> KB[(Local Knowledge Base<br/>Qdrant + chunks)]
    WS --> PW[(Public Web)]
    PS --> AP[(Academic Papers)]

    KB --> EV[Evidence Pool]
    PW --> EV
    AP --> EV

    %% Layer 4: Synthesis & Output
    EV --> SY[Synthesizer<br/>grounded final answer]
    SY --> FAO[Final Answer]
    SY --> LTM[(Long-term Memory)]

    %% Trace Observability
    subgraph TO[Trace Observability]
        PH[Phoenix / OpenTelemetry]
    end

    EP -. spans .-> PH
    PL -. spans .-> PH
    RS -. tool spans .-> PH
    SY -. spans .-> PH
```

---

## 核心功能

- **分层 Agent 工作流**：Tool Decision 判断是否需要工具，Planner 规划子任务，Researcher 调用工具，Synthesizer 汇总生成最终回答。
- **多工具 Researcher**：集成 `rag_search`、`web_search`、`paper_search`，分别对应本地知识库、联网搜索和学术论文检索。
- **长期 Memory**：在本地维护轻量长期记忆，用于记录学习偏好、项目上下文和历史会话摘要。
- **FastAPI HTTP 服务**：支持通过 API 调用 Agent，便于后续接入前端、自动化脚本或第三方服务。
- **Docker 部署**：提供 `Dockerfile` 和 `docker-compose.yml`，支持容器化运行，同时通过 volume 挂载本地 key 文件、KAIStudy 代码和 RAG 数据。
- **Phoenix Trace 可观测性**：通过 OpenTelemetry 将 planner、tool call、synthesizer 等关键步骤上报到 Phoenix，便于分析耗时、工具调用和失败原因。
- **KAIStudy 集成**：复用 KAIStudy 的 Dense + BM25 + Exact Match 多路召回链路，将本地学习资料接入 Agent 系统。

---

## 评估结果

<table>
  <thead>
    <tr>
      <th>评估维度</th>
      <th align="right">指标</th>
      <th align="right">结果</th>
      <th>说明</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Agent 评估</td>
      <td align="right">AgentScore</td>
      <td align="right"><strong>0.94</strong></td>
      <td>综合衡量工具选择、规划质量、答案相关性和忠实性的 Agent 评分。</td>
    </tr>
    <tr>
      <td rowspan="2">本地 RAG 工具</td>
      <td align="right">RRF Recall@4</td>
      <td align="right"><strong>0.825</strong></td>
      <td>KAIStudy 多路召回经 RRF Fusion 后的 Top-4 证据命中率。</td>
    </tr>
    <tr>
      <td align="right">Faithfulness</td>
      <td align="right"><strong>0.916</strong></td>
      <td>RAGAS 评估中回答相对于检索上下文的忠实性。</td>
    </tr>
    <tr>
      <td>服务层</td>
      <td align="right">FastAPI Health Check</td>
      <td align="right"><strong>Passed</strong></td>
      <td><code>/health</code> 接口可用于服务存活检查。</td>
    </tr>
    <tr>
      <td>部署</td>
      <td align="right">Docker Validation</td>
      <td align="right"><strong>Passed</strong></td>
      <td>Docker Compose 可构建并启动 KAIgent 服务。</td>
    </tr>
    <tr>
      <td>可观测性</td>
      <td align="right">Phoenix Trace</td>
      <td align="right"><strong>Supported</strong></td>
      <td>可追踪 Planner、Researcher、tool call 和 Synthesizer 的执行过程。</td>
    </tr>
  </tbody>
</table>

---

## 项目结构

```text
KAIgent/
├── agent/                        # Agent 核心逻辑
│   ├── __init__.py
│   ├── core.py                   # Tool Decision / Planner / Researcher / Synthesizer
│   ├── memory.py                 # 长期 Memory 管理
│   └── mcp_servers.py            # MCP 工具服务端
│
├── api/                          # HTTP 服务层
│   ├── __init__.py
│   └── server.py                 # FastAPI 服务入口
│
├── evaluation/                   # Agent 评估脚本
│   ├── __init__.py
│   ├── generate_dataset.py       # 生成 Agent 评估候选题集
│   ├── generate_cache.py         # 批量运行 Agent 并缓存结果
│   └── run_eval.py               # AgentScore / judge 评估
│
├── app.py                        # Streamlit 前端入口
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements_lock.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 依赖文件说明

| 文件 | 用途 |
|---|---|
| `requirements_lock.txt` | 锁定依赖版本，推荐用于本地复现、Docker 构建和正式部署。 |
| `requirements.txt` | 简化依赖列表，适合开发阶段查看核心依赖或重新生成 lock 文件。 |

一般情况下，优先使用：

```bash
python -m pip install -r requirements_lock.txt
```

如果需要手动升级依赖，可以先修改 `requirements.txt`，再重新生成或更新 `requirements_lock.txt`。


---

## 工具列表

| 工具 | 使用时机 | 输入 | 输出 |
|---|---|---|---|
| `rag_search` | 当问题依赖个人课程资料、论文笔记、本地 Markdown 知识库时使用。 | 自然语言查询 | 基于 KAIStudy 检索结果的有据可查的回答。 |
| `web_search` | 当问题需要最新公开信息、新闻、网页资料或当前状态时使用。 | 搜索查询 | 来自 Bocha Web Search 的网页摘要和来源信息。 |
| `paper_search` | 当问题需要学术论文、研究方向、作者、年份或摘要信息时使用。 | 学术搜索查询 | 来自 Semantic Scholar 的论文元信息。 |

工具选择逻辑由 Tool Decision 和 Planner 共同控制。Researcher 会根据子任务动态调用工具，并将结果交给 Synthesizer 统一整合。

---

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/KaliumJelly/KAIgent.git
cd KAIgent
```

### 2. 创建 Python 环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements_lock.txt
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_lock.txt
```

### 3. 准备 API Key 文件

默认情况下，KAIgent 通过本地 txt 文件读取业务 API key。请在项目根目录或对应挂载目录中准备：

```text
DeepSeek_API.txt
Bocha_API.txt
SemanticScholar_API.txt    # 可选
```

如果使用 `rag_search`，还需要准备 KAIStudy 项目的 GLM key：

```text
KAIStudy/GLM_API.txt
```


### 4. 配置 `.env`

复制模板：

```bash
cp .env.example .env
```

配置示例：

```env
KAIGENT_API_KEY=123
KAISTUDY_ROOT_HOST=../KAIStudy
RAG_CODE_HOST=../KAIStudy
TRACE_ENABLED=false
PHOENIX_ENDPOINT=http://localhost:6006/v1/traces
```

---

## 使用 Streamlit 运行

```bash
streamlit run app.py
```

Streamlit 前端适合本地交互式调试，可以直接查看对话结果、RAG 状态、Memory 状态和最近一轮 Thought / Action / Observation。

---

## 使用 FastAPI 运行

| Endpoint | Method | 说明 |
|---|---|---|
| `/health` | GET | 服务健康检查 |
| `/query` | POST | 同步执行一次 Agent 查询 |
| `/query/async` | POST | 异步提交 Agent 查询任务 |
| `/query/result/{task_id}` | GET | 查询异步任务结果 |

启动服务：

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

健康检查：

```bash
curl http://localhost:8000/health
```

同步查询：

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 123" \
  -d '{"question":"Explain the attention mechanism in Transformer.","session_id":"default"}'
```

异步查询：

```bash
curl -X POST "http://localhost:8000/query/async" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 123" \
  -d '{"question":"Compare RAG and fine-tuning.","session_id":"default"}'
```

FastAPI 服务层适合后续接入 Web 前端、自动化脚本或第三方系统。

---

## Docker 部署

KAIgent 提供 Docker Compose 部署方式。默认假设 KAIgent 和 KAIStudy 是并列目录：

```text
workspace/
├── KAIgent/
└── KAIStudy/
```

如果只使用 `web_search`、`paper_search` 或 direct answer，KAIStudy 数据不是强依赖；如果启用 `rag_search`，需要确保 KAIStudy 已完成本地知识库构建，并存在可用的 Qdrant 索引和 chunk 数据。

Docker 构建默认使用 `requirements_lock.txt` 安装依赖，以保证容器环境和本地验收环境尽可能一致。

启动：

```bash
docker compose up -d --build
```

查看状态：

```bash
docker compose ps
```

查看日志：

```bash
docker compose logs --tail=100 kaigent
```

健康检查：

```bash
curl http://localhost:8000/health
```

停止服务：

```bash
docker compose down
```


---

## Phoenix Trace 可观测性

KAIgent 支持可选的 Phoenix / OpenTelemetry Trace。开启后，系统会把 Agent 执行过程中的关键阶段上报到 Phoenix，包括：

- `agent_run`
- `tool_decision`
- `planner`
- `researcher`
- `tool_call`
- `synthesizer`

本地运行时可以在 `.env` 中配置：

```env
TRACE_ENABLED=true
PHOENIX_ENDPOINT=http://localhost:6006/v1/traces
```

Docker 运行时，如果 Phoenix 服务运行在宿主机上，通常使用：

```env
TRACE_ENABLED=true
PHOENIX_ENDPOINT=http://host.docker.internal:6006/v1/traces
```


---

## 与 KAIStudy 的关系

KAIStudy 是本地 RAG 知识库系统，KAIgent 是更上层的多工具 Agent 系统。两者关系如下：

```mermaid
flowchart LR
    User[User] --> Agent[KAIgent<br/>Planner / Researcher / Synthesizer]
    Agent --> RAG[rag_search<br/>KAIStudy]
    Agent --> Web[web_search<br/>Bocha]
    Agent --> Paper[paper_search<br/>Semantic Scholar]
    RAG --> KB[Local Knowledge Base<br/>Qdrant + chunks]
```

- 单独使用 **KAIStudy**：适合构建本地知识库问答系统。
- 使用 **KAIgent + KAIStudy**：适合在同一个 Agent 中结合本地知识、Web 信息和论文检索。

相关项目：

```text
KAIStudy: https://github.com/KaliumJelly/KAIStudy
```
