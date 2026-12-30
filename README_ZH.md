# KAIgent

<p align="center">
  <a href="./README.md"><img src="https://img.shields.io/badge/English-README-lightgrey?style=for-the-badge" alt="English README"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/中文-README-blue?style=for-the-badge" alt="中文 README"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/版本-v0.1.0-111827?style=flat-square" alt="v0.1.0">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/工具-MCP%20%2B%20Skills-7E22CE?style=flat-square" alt="MCP + Skills">
  <img src="https://img.shields.io/badge/许可证-MIT-16A34A?style=flat-square" alt="MIT">
</p>

KAIgent 是一个面向个人学习与研究场景的 Agent 系统，能够检索网页、论文、代码仓库和本地知识库，并将研究结果整理为文档。

项目实现了一套自定义的 Agent Harness，涵盖会话管理、工具调度、权限控制和断点续跑，并通过分级上下文压缩与跨会话长期记忆，支持长对话和持续性的研究任务。

---

## 系统架构

<p align="center">
  <img src="./docs/architecture_zh.svg" alt="KAIgent 系统架构">
</p>

---

## 核心功能

- **分级上下文压缩**：按上下文占用情况依次折叠工具结果、生成对话摘要。原文归档在本地数据库，模型可按需读取。
- **跨会话长期记忆**：自动整理用户偏好、项目进展和重要事件，在后续会话中载入，并支持检索历史对话。
- **运行控制与事件调度**：任务执行期间支持插话、排队和停止，中断后可从已保存的进度继续。
- **权限控制**：写入文件前需要用户确认，也可切换为自动授权模式。
- **内置工具**：提供 15 个工具，覆盖网页、论文、GitHub、知识库、文件、历史对话和长期记忆。
- **能力扩展**：支持接入 MCP 服务器和 Agent Skills。
- **多模型适配**：目前兼容 OpenAI 与 Anthropic 两类接口，可在命令行中添加和切换模型。
- **多种入口**：提供命令行和 HTTP API 两种使用方式。

---

## 评估结果

评估覆盖功能完整性、长会话、长期记忆和通用任务四个方面，答题模型均为 DeepSeek V4.1 Flash。

| 评估                                 | 考察内容                         | 结果                                                                                    | 详细报告                                      |
| ------------------------------------ | -------------------------------- | --------------------------------------------------------------------------------------- | --------------------------------------------- |
| 自建题集（50 题，80 次运行）         | 各项功能与常见研究任务的完成情况 | 任务通过率 **96.3%**（77/80）                                                     | [查看](./evaluation/v1/report_v1.md)              |
| 上下文压缩（BrowseComp-Plus，80 题） | 长会话中连续回答问题的能力       | 答对 **69 题**，不压缩时为 53 题                                                  | [查看](./benchmarks/browsecomp_plus/report_compaction.md) |
| 长期记忆（LongMemEval，200 题）      | 基于历史对话回答问题的能力       | 平均峰值上下文从 115.2K 降到 **7.0K** token；准确率 91.0%，载入全部历史时为 93.5% | [查看](./benchmarks/longmemeval/report_memory.md)     |
| GAIA（抽样 50 题）                   | 多步搜索、网页浏览与推理能力     | 准确率 **74%**（37/50），1、2、3 级分别为 87.5%、70.4%、57.1%                     | [查看](./evaluation/gaia/report_gaia.md)            |

BrowseComp-Plus、LongMemEval 和 GAIA 均为抽样结果，不能与官方排行榜直接比较。自建题集用于功能验证，成绩为修复已发现的问题后重新测试的结果。

---

## 快速开始

### 1. 安装

项目使用 [uv](https://docs.astral.sh/uv/) 管理依赖，请先完成安装。

```bash
git clone https://github.com/KaliumJelly/KAIgent.git
cd KAIgent
uv sync
```

### 2. 配置密钥

将 `.env.example` 复制为 `.env` 并填写以下密钥，也可以使用同名的系统环境变量。

```env
DS_API=你的 DeepSeek API Key
BOCHA_API_KEY=你的博查 API Key
```

`DS_API` 用于默认模型，`BOCHA_API_KEY` 用于网页搜索。如需使用其他模型，可在启动后通过 `/model add` 添加。

### 3. 启动

```bash
uv run python -m agent
```

启动后直接输入问题即可开始对话，输入 `/` 可查看全部命令。界面默认使用英文，可通过 `/setting language zh` 切换为中文。

命令、MCP、Skill、图片和知识库的详细用法见[使用说明](./docs/extensions.md)。

### 使用 Docker 部署

Docker Compose 会同时启动 HTTP API 和知识库服务。部署前需将 KAIStudy 克隆到 KAIgent 的同级目录：

```bash
git clone https://github.com/KaliumJelly/KAIStudy.git ../KAIStudy
docker compose up --build -d
```

启动后可访问 `http://localhost:8000/docs` 查看接口文档。

---

## 配套知识库：KAIStudy

[KAIStudy](https://github.com/KaliumJelly/KAIStudy) 是与 KAIgent 配套的本地知识库检索服务，采用向量与关键词混合检索，并通过 MCP 提供检索和原文读取工具，适用于书籍、论文和笔记等个人资料。

将 KAIStudy 克隆到 KAIgent 的同级目录并配置 `Qwen_API` 后，KAIgent 会自动接入，可通过 `/kb add 文件路径` 添加资料。KAIStudy 为可选组件，未安装时不影响其他功能。

---

## 致谢

KAIgent 在 Harness 架构设计上参考了以下开源项目，在此表示感谢：

- [Pi](https://github.com/badlogic/pi-mono)：模型接口、运行核心与上层应用分离的三层架构，以及插话与排队的消息队列设计。
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)：历史工具结果的折叠策略，以及基于文件的长期记忆组织方式。

## 许可证

本项目基于 [MIT](./LICENSE) 许可证开源。KAIStudy 为独立项目，其依赖的 PyMuPDF 采用 AGPL 许可证。
