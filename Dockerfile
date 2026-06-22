# 国内用户可替换为：docker.m.daocloud.io/library/python:3.11-slim
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

# 先复制依赖文件，利用 Docker 层缓存
COPY requirements_lock.txt .
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements_lock.txt

# 再复制 KAIgent 代码；key 文件、RAG 数据和 KAIStudy 代码通过环境变量/volume 提供
COPY agent/ ./agent/
COPY api/ ./api/
COPY evaluation/ ./evaluation/
COPY app.py .
COPY .env.example .
COPY README.md .

RUN mkdir -p /app/logs /app/.runtime_secrets

EXPOSE 8000

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
