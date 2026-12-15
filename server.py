"""FastAPI server — REST API for the Agent Lab agent."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.agent import ApprovalError
from agent.builtin_tools import get_rag_store
from agent.mcp_client import MCPBridge
from agent.session import SessionManager
from agent.tools import get_default_registry

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     [trace] %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp_bridge = MCPBridge().start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    mcp_bridge.close()


app = FastAPI(title="Agent Lab API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

session_mgr = SessionManager(extra_tools=mcp_bridge.tools)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier")
    message: str = Field(..., description="User message")

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    tool_calls: list[dict] = []
    pending_approval: dict | None = Field(
        None, description="Tool call waiting for approval: {id, name, args}"
    )

class ApprovalRequest(BaseModel):
    approval_id: str = Field(..., description="The id from pending_approval")
    approved: bool = Field(..., description="True to run the tool, False to decline")

class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    last_active: str | None

class IngestResponse(BaseModel):
    files: int
    chunks: int
    added: int
    updated: int
    removed: int
    unchanged: int

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Send a message and get an agent response."""
    result = session_mgr.chat(req.session_id, req.message)
    return ChatResponse(session_id=req.session_id, **result)


def _sse(events):
    return StreamingResponse(
        (f"data: {json.dumps(ev, ensure_ascii=False)}\n\n" for ev in events),
        media_type="text/event-stream",
    )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Send a message and stream the response as Server-Sent Events.

    If a tool needs approval, the stream ends with an approval_required event.
    """
    return _sse(session_mgr.chat_stream(req.session_id, req.message))


@app.get("/sessions/{session_id}/pending")
def get_pending(session_id: str):
    """The tool call waiting for approval in this session, if any."""
    return {"session_id": session_id, "pending_approval": session_mgr.get_pending(session_id)}


@app.post("/sessions/{session_id}/approval", response_model=ChatResponse)
def resolve_approval(session_id: str, req: ApprovalRequest):
    """Approve or reject the pending tool call and continue the turn."""
    try:
        result = session_mgr.resolve(session_id, req.approval_id, req.approved)
    except ApprovalError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return ChatResponse(session_id=session_id, **result)


@app.post("/sessions/{session_id}/approval/stream")
def resolve_approval_stream(session_id: str, req: ApprovalRequest):
    """Like /approval, but streams the rest of the turn as Server-Sent Events."""
    try:
        events = session_mgr.resolve_stream(session_id, req.approval_id, req.approved)
    except ApprovalError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return _sse(events)


@app.get("/sessions", response_model=list[SessionInfo])
def list_sessions():
    """List all conversation sessions."""
    sessions = session_mgr.list_sessions()
    return [
        SessionInfo(
            session_id=s["session_id"],
            message_count=s["message_count"],
            last_active=s["last_active"],
        )
        for s in sessions
    ]


@app.get("/sessions/{session_id}/history")
def get_history(session_id: str):
    """Get full conversation history for a session."""
    history = session_mgr.get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"session_id": session_id, "messages": history}


@app.get("/sessions/{session_id}/facts")
def get_facts(session_id: str):
    """Get the long-term facts the agent has saved for a session."""
    return {"session_id": session_id, "facts": session_mgr.get_facts(session_id)}


@app.delete("/sessions/{session_id}/messages")
def clear_history(session_id: str):
    """Clear a session's conversation but keep its saved facts."""
    deleted = session_mgr.clear_history(session_id)
    return {"session_id": session_id, "deleted_messages": deleted}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    """Delete a session and its history."""
    deleted = session_mgr.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"deleted": True, "session_id": session_id}


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents(rebuild: bool = False):
    """Index new and changed files in docs/ (all files with ?rebuild=true)."""
    store = get_rag_store()
    try:
        stats = store.ingest(rebuild=rebuild)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return IngestResponse(**stats)


@app.get("/tools")
def list_tools():
    """List all tools: built-in ones plus those loaded from MCP servers."""
    schemas = get_default_registry().list_schemas()
    schemas += [t.to_ollama_schema() for t in mcp_bridge.tools]
    tools = []
    for schema in schemas:
        fn = schema["function"]
        tools.append({
            "name": fn["name"],
            "description": fn["description"],
            "parameters": fn["parameters"],
        })
    return {"tools": tools}
