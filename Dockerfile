FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# 先装依赖，利用 Docker 层缓存
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache

COPY models.toml mcp.json ./
COPY skills/ ./skills/
COPY agent/ ./agent/
COPY api/ ./api/

EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
