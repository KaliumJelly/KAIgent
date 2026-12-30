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
| `/mode auto`、`/mode manual` | 换写文件的授权模式，见下面。不写就看现在是哪个 |
| `/memory`、`/memory 名称` | 列出长期记忆；看一份的内容。只读，修改和删除在网页里 |
| `/kb` | 管理知识库，见下面 |
| `/image 图片路径 问题` | 带图片提问，见下面。只在命令行里用 |
| `/new` | 开始新会话 |
| `/resume` | 继续没有答完的问题。在命令行里还能打开以前的会话，见“命令行” |
| `/exit` | 退出，只在命令行里用 |

`/mode` 只对当前会话有效，新会话总是 Manual：

- Manual：写文件前都先问你。换回 Manual 时，以前选的“以后都允许”也作废。
- Auto：直接写，不再问。正在等确认时换成 Auto，就等于同意。外部 MCP 工具不包括在内，仍然每次都问。
- `/query` 没有人确认，所以不能换模式，也始终不能写文件；通过 API 使用时用 `/runs`。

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

## 图片

`/image "D:/图 片/销售.png" 哪个月最高？`，可以连着写几张图的路径，一个问题最多 10 张。不写问题就说明图片的内容。

- 支持 JPG、PNG 和 WebP，一张最大 20 MB。按文件内容判断格式，长边超过 2000 像素的会缩小，拍摄地点等附加信息会去掉。
- 模型要能看图：`models.toml` 里写着 `vision = true`。不能看图时会直接说明，不会忽略图片。
- 图片存在 `data/images/`，会发给所选模型的接口。彻底删除会话时一起删掉，别的会话还在用的留着。
- 图片一直留在上下文里，每张最多按 1,024 token 算；较早的对话写成摘要后不再发送，模型需要时可以用 `history_read` 取回。
- 回答过程中用 `/image` 会排队，不能当作插话。
- 通过 API 使用时，先用 `POST /images` 上传，得到 `id`，再把它放进 `/query`、`/runs` 或 `/runs/编号/queue` 的 `images`。`GET /images/编号` 取回图片。上传一天后还没有用到的，下次启动时清掉。
- 不放进知识库，也不读网页和 PDF 里的图。

## 命令行

`uv run python -m agent` 开始连续对话。

| 操作 | 作用 |
|---|---|
| 回答时直接输入 | 插话，等这一步做完就交给模型 |
| 以 `+` 开头 | 排队，答完再问 |
| Ctrl+C | 停止回答；空闲时先清掉打了一半的字，再按一次退出 |
| Ctrl+J 或 Alt+Enter | 换行。Windows Terminal 默认用 Alt+Enter 切换全屏，这时用 Ctrl+J |
| 上键 | 找回这次打开后输入过的内容，不会写到磁盘 |
| `y`、`a`、`n` | 确认写入：这一次、以后都允许、不允许 |

- 粘贴多行会当作一个问题，按回车才发送。
- `/resume`：当前会话有没答完的就继续；没有时列出最近 10 个会话，再用 `/resume 序号` 打开。序号按最近一次显示的列表算。
- 回答按 Markdown 排版显示。正在写的一块先显示原文，写完再换成排好版的。用管道或重定向时输出原始文本。
- 最下面是状态栏：模型、思考等级、授权模式，以及最近一次请求用了多少上下文。还没有数据，或者刚压缩完时，不显示上下文。
- 出错的详细记录在 `data/cli.log`。
