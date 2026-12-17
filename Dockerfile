# Agent Lab API (also used for the Streamlit UI, see docker-compose.yml).
# Ollama runs outside the container, on the host with the GPU; point OLLAMA_HOST at it.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Node runs the filesystem MCP servers listed in mcp_servers.json.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt package.json package-lock.json ./
RUN pip install -r requirements.txt && npm ci --omit=dev

COPY . .

# Run as an unprivileged user; data/ and workspace/ are the only writable paths.
RUN useradd --create-home --uid 1000 agent \
    && mkdir -p data workspace \
    && chown -R agent:agent data workspace
USER agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
