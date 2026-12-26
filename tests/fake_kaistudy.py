"""测试用的知识库 MCP 服务，工具和 KAIStudy 一致。直接运行时使用 stdio。"""
import os

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("kaistudy", instructions="资料是机器学习书籍", log_level="ERROR")


@server.tool()
async def search(query: str, top_k: int = 5) -> dict:
    """检索资料"""
    return {"results": [{"id": "book.md#1", "text": f"关于{query}的原文"}], "pid": os.getpid()}


@server.tool()
async def read(id: str) -> dict:
    """读取原文"""
    raise ToolError(f"没有这个片段：{id}")


if __name__ == "__main__":
    server.run(transport="stdio")
