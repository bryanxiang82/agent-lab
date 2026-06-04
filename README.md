# Agent Lab

A minimal LLM agent framework built on Ollama, featuring tool calling and chat history.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running
- Qwen model pulled: `ollama pull qwen3:8b`

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project Structure

```
agent-lab/
├── agent/
│   ├── __init__.py
│   ├── agent.py          # Core agent loop (reason → act → observe)
│   ├── chat_history.py   # Chat history management
│   ├── client.py         # Ollama client wrapper
│   └── tools.py          # Tool registry and built-in tools
├── main.py               # Interactive CLI entry point
├── requirements.txt
└── README.md
```
