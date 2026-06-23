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

KAIgent is a multi-tool Agent system for learning and research workflows. It follows a layered **Tool Decision → Planner → Researcher → Synthesizer** architecture and integrates local RAG, Web Search, Paper Search, persistent Memory, FastAPI service, Docker deployment, and Phoenix Trace observability in one project.

The system can be used as a local Streamlit assistant, or exposed as an HTTP service through FastAPI. Its `rag_search` tool depends on KAIStudy for local knowledge base retrieval, making it suitable for questions grounded in course materials, paper notes, and personal learning documents.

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

## Features

- **Layered Agent workflow**: Tool Decision decides whether tools are needed, Planner decomposes the task, Researcher calls tools, and Synthesizer produces the final answer.
- **Multi-tool Researcher**: integrates `rag_search`, `web_search`, and `paper_search` for local knowledge retrieval, web search, and academic paper discovery.
- **Persistent Memory**: maintains lightweight local long-term memory for learning preferences, project context, and session summaries.
- **FastAPI HTTP service**: exposes the Agent as an API for future web frontends, automation scripts, or third-party integrations.
- **Docker deployment**: provides `Dockerfile` and `docker-compose.yml`, with local key files, KAIStudy code, and RAG data mounted through volumes.
- **Phoenix Trace observability**: reports key execution stages to Phoenix through OpenTelemetry, making it easier to inspect latency, tool calls, and failures.
- **KAIStudy integration**: reuses KAIStudy's Dense + BM25 + Exact Match retrieval pipeline as the local RAG tool.

---

## Evaluation Results

<table>
  <thead>
    <tr>
      <th>Area</th>
      <th align="right">Metric</th>
      <th align="right">Result</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Agent Evaluation</td>
      <td align="right">AgentScore</td>
      <td align="right"><strong>0.94</strong></td>
      <td>Overall Agent score covering tool selection, planning quality, answer relevance, and faithfulness.</td>
    </tr>
    <tr>
      <td rowspan="2">Local RAG Tool</td>
      <td align="right">RRF Recall@4</td>
      <td align="right"><strong>0.825</strong></td>
      <td>Top-4 evidence recall after KAIStudy's multi-route retrieval and RRF Fusion.</td>
    </tr>
    <tr>
      <td align="right">Faithfulness</td>
      <td align="right"><strong>0.916</strong></td>
      <td>RAGAS faithfulness score measuring whether generated answers are grounded in retrieved context.</td>
    </tr>
    <tr>
      <td>Service Layer</td>
      <td align="right">FastAPI Health Check</td>
      <td align="right"><strong>Passed</strong></td>
      <td><code>/health</code> endpoint can be used for service availability checks.</td>
    </tr>
    <tr>
      <td>Deployment</td>
      <td align="right">Docker Validation</td>
      <td align="right"><strong>Passed</strong></td>
      <td>Docker Compose can build and start the KAIgent service.</td>
    </tr>
    <tr>
      <td>Observability</td>
      <td align="right">Phoenix Trace</td>
      <td align="right"><strong>Supported</strong></td>
      <td>Planner, Researcher, tool calls, and Synthesizer can be traced.</td>
    </tr>
  </tbody>
</table>

---

## Project Structure

```text
KAIgent/
├── agent/                        # Core Agent logic
│   ├── __init__.py
│   ├── core.py                   # Tool Decision / Planner / Researcher / Synthesizer
│   ├── memory.py                 # Persistent Memory management
│   └── mcp_servers.py            # MCP tool server entrypoints
│
├── api/                          # HTTP service layer
│   ├── __init__.py
│   └── server.py                 # FastAPI server entrypoint
│
├── evaluation/                   # Agent evaluation scripts
│   ├── __init__.py
│   ├── generate_dataset.py       # Generate Agent evaluation candidates
│   ├── generate_cache.py         # Run Agent in batch and cache outputs
│   └── run_eval.py               # AgentScore / judge evaluation
│
├── app.py                        # Streamlit frontend entrypoint
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements_lock.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Dependency Files

| File | Purpose |
|---|---|
| `requirements_lock.txt` | Locked dependency versions, recommended for local reproduction, Docker builds, and deployment. |
| `requirements.txt` | A simplified dependency list for reviewing core dependencies or regenerating the lock file. |

In most cases, install dependencies with:

```bash
python -m pip install -r requirements_lock.txt
```

If dependencies need to be upgraded manually, update `requirements.txt` first, then regenerate or update `requirements_lock.txt`.


---

## Tool Registry

| Tool | When to Use | Input | Output |
|---|---|---|---|
| `rag_search` | Use when the question depends on private course materials, paper notes, or a local Markdown knowledge base. | Natural language query | Grounded evidence retrieved through KAIStudy. |
| `web_search` | Use when the question needs recent public information, news, web pages, or current facts. | Search query | Web summaries and source information from Bocha Web Search. |
| `paper_search` | Use when the question requires academic papers, research directions, authors, years, or abstracts. | Academic search query | Paper metadata from Semantic Scholar. |

Tool selection is controlled by Tool Decision and Planner. Researcher dynamically calls tools for subtasks, and Synthesizer integrates the collected evidence into a final answer.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/KaliumJelly/KAIgent.git
cd KAIgent
```

### 2. Create a Python environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements_lock.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_lock.txt
```

### 3. Prepare API key files

By default, KAIgent reads business API keys from local txt files. Prepare the following files in the project root or mounted key directory:

```text
DeepSeek_API.txt
Bocha_API.txt
SemanticScholar_API.txt    # optional
```

If `rag_search` is enabled, KAIStudy also needs a GLM key file:

```text
KAIStudy/GLM_API.txt
```


### 4. Configure `.env`

Copy the template:

```bash
cp .env.example .env
```

Configuration example:

```env
KAIGENT_API_KEY=123
KAISTUDY_ROOT_HOST=../KAIStudy
RAG_CODE_HOST=../KAIStudy
TRACE_ENABLED=false
PHOENIX_ENDPOINT=http://localhost:6006/v1/traces
```

---

## Run with Streamlit

```bash
streamlit run app.py
```

The Streamlit frontend is useful for local interactive debugging. It displays chat output, RAG status, Memory status, and the latest Thought / Action / Observation trace.

---

## Run with FastAPI

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health check |
| `/query` | POST | Run one Agent query synchronously |
| `/query/async` | POST | Submit an Agent query asynchronously |
| `/query/result/{task_id}` | GET | Get the result of an asynchronous task |

Start the service:

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Synchronous query:

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 123" \
  -d '{"question":"Explain the attention mechanism in Transformer.","session_id":"default"}'
```

Asynchronous query:

```bash
curl -X POST "http://localhost:8000/query/async" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: 123" \
  -d '{"question":"Compare RAG and fine-tuning.","session_id":"default"}'
```

The FastAPI layer is designed for future web frontends, automation scripts, and third-party integrations.

---

## Docker Deployment

KAIgent provides Docker Compose deployment. By default, KAIgent and KAIStudy are expected to be sibling projects:

```text
workspace/
├── KAIgent/
└── KAIStudy/
```

If only `web_search`, `paper_search`, or direct answer is used, KAIStudy data is not a hard dependency. If `rag_search` is enabled, make sure KAIStudy has already built a usable local knowledge base with Qdrant indexes and chunk data.

Docker builds install dependencies from `requirements_lock.txt` by default, keeping the container environment consistent with the validated local environment.

Start the service:

```bash
docker compose up -d --build
```

Check service status:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs --tail=100 kaigent
```

Health check:

```bash
curl http://localhost:8000/health
```

Stop the service:

```bash
docker compose down
```


---

## Phoenix Trace

KAIgent supports optional Phoenix / OpenTelemetry tracing. When enabled, the system reports key execution stages to Phoenix, including:

- `agent_run`
- `tool_decision`
- `planner`
- `researcher`
- `tool_call`
- `synthesizer`

For local execution, configure `.env` as follows:

```env
TRACE_ENABLED=true
PHOENIX_ENDPOINT=http://localhost:6006/v1/traces
```

For Docker execution, if Phoenix runs on the host machine, use:

```env
TRACE_ENABLED=true
PHOENIX_ENDPOINT=http://host.docker.internal:6006/v1/traces
```


---

## Relationship with KAIStudy

KAIStudy is the local RAG knowledge base system, while KAIgent is the higher-level multi-tool Agent system.

```mermaid
flowchart LR
    User[User] --> Agent[KAIgent<br/>Planner / Researcher / Synthesizer]
    Agent --> RAG[rag_search<br/>KAIStudy]
    Agent --> Web[web_search<br/>Bocha]
    Agent --> Paper[paper_search<br/>Semantic Scholar]
    RAG --> KB[Local Knowledge Base<br/>Qdrant + chunks]
```

- Use **KAIStudy** as a standalone local knowledge base QA system.
- Use **KAIgent + KAIStudy** when you want an Agent that combines local notes, web information, and academic paper search.

Related project:

```text
KAIStudy: https://github.com/KaliumJelly/KAIStudy
```
