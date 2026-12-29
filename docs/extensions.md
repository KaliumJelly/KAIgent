# 接入 MCP 和 Skill

改完 `mcp.json` 或 `skills/` 要重启 KAIgent。某一项写错或连不上时会跳过它，原因在日志里，MCP 的也可以输入 `/` 查看。

## MCP

在根目录的 `mcp.json` 里加，格式和其他 MCP 客户端通用：

```json
{
  "mcpServers": {
    "kaistudy": {},
    "notes": {
      "command": "uvx",
      "args": ["some-notes-mcp"],
      "env": { "NOTES_TOKEN": "${NOTES_TOKEN}" },
      "description": "我的笔记",
      "readOnlyTools": ["search_notes"]
    },
    "docs": {
      "url": "https://example.com/mcp",
      "headers": { "Authorization": "Bearer ${DOCS_TOKEN}" }
    }
  },
  "disabledTools": ["github_search"]
}
```

| 项 | 说明 |
|---|---|
| `command`、`args`、`env`、`cwd` | 在本机启动的服务器。只有 `env` 里写明的环境变量会传给它，另外加上 `PATH` 这类系统变量 |
| `url`、`headers` | 已经在运行的 HTTP 服务器。不支持旧的 SSE |
| `enabled` | 写成 `false` 就不启用 |
| `timeout` | 一次调用最多等几秒，默认 90 |
| `description` | 一句话说明它是做什么的，会告诉模型 |
| `readOnlyTools` | 你确认只会读、不会改东西的工具，写服务器里原来的名称。这些不用确认，可以同时执行 |

- 密钥写成 `${环境变量名}`，不要直接写进文件。也可以写 `${名称:-默认值}`。
- `kaistudy` 是知识库，按 `KAISTUDY_DIR` 或 `KAISTUDY_URL` 启动，不用写别的；删掉这一项就不用知识库。
- 其他服务器的工具在模型那里叫 `mcp__服务器__工具`。
- 没有写进 `readOnlyTools` 的工具，每次使用前都会问你。选“以后都允许”只对这个会话里的这一个工具有效。写文件的 Auto 模式不包括它们。
- 这类工具执行到一半中断时，不会自动重跑，模型会告诉你结果不确定。
- `disabledTools` 写要关掉的工具，用模型看到的名称，例如 `web_search`、`kaistudy_read`、`mcp__notes__delete`。记忆和历史对话的工具不能关。
- 在 Docker 里运行时，`command` 启动的服务器要在容器里装得上；`url` 里的 `localhost` 指容器自己，要访问本机写 `host.docker.internal`。

只接入你信任的服务器：它们的工具说明会交给模型，`command` 会在你的电脑上运行。

## Skill

每个 skill 是 `skills/` 下的一个文件夹，里面要有 `SKILL.md`，按 [Agent Skills 规范](https://agentskills.io/specification)写：

```markdown
---
name: paper-notes
description: 把一篇论文整理成笔记。用户要求读论文、写论文笔记时用。
---

先用 paper_read 读全文，再按 references/template.md 的格式写。
```

- 平时只把名称和简介告诉模型，需要时它再读全文和附带的文件。
- `name` 用小写英文字母、数字和 `-`。
- 不会运行 skill 自带的脚本。

## 命令

网页、API 和命令行都能用。重名时内置命令优先，其次是 skill，最后是 MCP 服务器。

| 命令 | 作用 |
|---|---|
| `/` 或 `/help` | 列出全部命令 |
| `/skill名 问题` | 直接用这个 skill 回答 |
| `/MCP名 问题` | 这个问题优先用它的工具 |
| `/compact` | 压缩这个会话的上下文 |
| `/model 名称` | 换模型，名称在 `models.toml` 里 |
| `/think 等级` | 换思考等级：default、off、low、medium、high、max |
| `/kb` | 管理知识库，见下面 |
| `/new`、`/resume` | 开始新会话；继续没有答完的问题 |

## 知识库

| 命令 | 作用 |
|---|---|
| `/kb` | 列出自己上传的资料和处理进度 |
| `/kb add 文件路径` | 添加一份资料，路径可以带引号和空格 |
| `/kb remove 名称` | 删除自己上传的资料，会先让你确认 |

- 支持 PDF、Markdown（`.md`、`.mdx`）和 Notebook（`.ipynb`），一份最大 200 MB。
- PDF 一页大约要 3 秒，处理时可以接着聊，完成后马上能搜到。
- 解析在本机，向量化会把文字发给 Qwen 接口，需要 `Qwen_API`。
- 不支持扫描件和有密码的 PDF。内容和已有资料完全一样的不会重复添加。
- 只能删除自己上传的，原来的资料不能在这里删。
- 通过 API 使用时，`POST /knowledge` 上传，`GET /knowledge` 列出，`GET /knowledge/jobs/编号` 看进度，`DELETE /knowledge/名称` 删除。KAIgent 在 Docker 里运行时看不到你电脑上的路径，也用这些接口。

## 命令行

`uv run python -m agent` 开始连续对话。回答时直接输入是插话，以 `+` 开头是排队；Ctrl+C 停止回答，空闲时退出。
