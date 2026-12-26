"""FastAPI server — REST API for the Agent Lab agent.

Run:  python -m uvicorn server:app --port 8000

Settings come from AGENT_LAB_* environment variables (see agent/config.py).
Every route except /health needs an API key; with no keys configured, only
requests from this machine are accepted. Each key's user sees only their own
sessions.
"""

# No `from __future__ import annotations` here: FastAPI must evaluate the
# Annotated dependency types defined inside create_app() at import time.

import json
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Annotated

import ollama
from fastapi import Depends, FastAPI, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.agent import ApprovalError
from agent.builtin_tools import get_rag_store
from agent.config import Settings, get_settings
from agent.mcp_client import MCPBridge
from agent.models import ModelRegistry, is_reachable
from agent.security import Authenticator, RateLimiter, scoped, unscoped
from agent.session import SessionManager
from agent.tools import get_default_registry

logger = logging.getLogger("agent.api")

SESSION_ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"
SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(..., pattern=SESSION_ID_PATTERN, description="Session identifier")
    message: str = Field(..., min_length=1, description="User message")
    model: str | None = Field(None, max_length=100, description="A name from GET /models; default if omitted")

class ChatResponse(BaseModel):
    session_id: str
    model: str | None = None
    reply: str
    tool_calls: list[dict] = []
    pending_approval: dict | None = Field(
        None, description="Tool call waiting for approval: {id, name, args, reason}"
    )

class ApprovalRequest(BaseModel):
    approval_id: str = Field(..., max_length=64, description="The id from pending_approval")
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
# App factory
# ---------------------------------------------------------------------------

def create_app(
    settings: Settings | None = None,
    session_mgr: SessionManager | None = None,
    mcp_bridge: MCPBridge | None = None,
) -> FastAPI:
    """Build the API. Tests pass their own settings and session manager."""
    settings = settings or get_settings()
    state = SimpleNamespace(session_mgr=session_mgr, bridge=mcp_bridge)
    authenticate = Authenticator(settings.principals)
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state.session_mgr is None:
            state.bridge = state.bridge or MCPBridge(settings.mcp_config).start()
            state.session_mgr = SessionManager(
                model=settings.model, db_path=settings.db_path, extra_tools=state.bridge.tools,
                registry=ModelRegistry.load(settings.models_config),
            )
        if not settings.principals:
            logger.warning("No AGENT_LAB_API_KEYS set: only local requests are accepted.")
        yield
        if state.bridge is not None:
            state.bridge.close()

    app = FastAPI(title="Agent Lab API", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "X-API-Key", "Content-Type"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        logger.info(
            "%s %s -> %d (%.0f ms) user=%s",
            request.method, request.url.path, response.status_code,
            (time.perf_counter() - started) * 1000, getattr(request.state, "principal", "-"),
        )
        return response

    def principal(request: Request) -> str:
        name = authenticate(request)
        request.state.principal = name
        return name

    def limited(user: str = Depends(principal)) -> str:
        limiter.check(user)
        return user

    User = Annotated[str, Depends(principal)]
    LimitedUser = Annotated[str, Depends(limited)]

    def sessions() -> SessionManager:
        return state.session_mgr

    def check_length(message: str) -> None:
        if len(message) > settings.max_message_chars:
            raise HTTPException(413, f"Message longer than {settings.max_message_chars} characters.")

    def allowed_models() -> list[str]:
        names = sessions().registry.names()
        return names if sessions().model in names else [sessions().model, *names]

    def check_model(model: str | None) -> None:
        # Only registered models: otherwise any model installed in Ollama could be run.
        if model is not None and model not in allowed_models():
            raise HTTPException(400, f"Unknown model {model!r}; see GET /models.")

    def switch_error(exc: ValueError) -> HTTPException:
        return HTTPException(409, str(exc))

    def sse(events):
        return StreamingResponse(
            (f"data: {json.dumps(ev, ensure_ascii=False)}\n\n" for ev in events),
            media_type="text/event-stream",
        )

    # ---- health (no auth) --------------------------------------------------

    @app.get("/health")
    def health():
        """Liveness for Docker/monitoring; reports whether Ollama is reachable."""
        try:
            ollama.Client(timeout=3).list()
            reachable = True
        except Exception:  # noqa: BLE001
            reachable = False
        return {"status": "ok", "ollama": reachable, "model": settings.model}

    # ---- chat --------------------------------------------------------------

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, user: LimitedUser):
        """Send a message and get an agent response."""
        check_length(req.message)
        check_model(req.model)
        sid = scoped(user, req.session_id)
        try:
            result = sessions().chat(sid, req.message, model=req.model)
        except ValueError as exc:
            raise switch_error(exc)
        return ChatResponse(session_id=req.session_id, model=sessions().model_of(sid), **result)

    @app.post("/chat/stream")
    def chat_stream(req: ChatRequest, user: LimitedUser):
        """Send a message and stream the response as Server-Sent Events.

        If a tool needs approval, the stream ends with an approval_required event.
        """
        check_length(req.message)
        check_model(req.model)
        sid = scoped(user, req.session_id)
        try:
            # Pick the model now, so a refused switch is an error status, not a broken stream.
            sessions().use_model(sid, req.model)
        except ValueError as exc:
            raise switch_error(exc)
        return sse(sessions().chat_stream(sid, req.message, model=req.model))

    # ---- models ------------------------------------------------------------

    @app.get("/models")
    def list_models(user: User):
        """The models you can pass as "model", and whether their servers answer."""
        registry = sessions().registry
        return {
            "default": sessions().model,
            "models": [{**registry.get(name).public(), "reachable": is_reachable(registry.get(name))}
                       for name in allowed_models()],
        }

    # ---- approvals ---------------------------------------------------------

    @app.get("/sessions/{session_id}/pending")
    def get_pending(session_id: SessionId, user: User):
        """The tool call waiting for approval in this session, if any."""
        return {
            "session_id": session_id,
            "pending_approval": sessions().get_pending(scoped(user, session_id)),
        }

    @app.post("/sessions/{session_id}/approval", response_model=ChatResponse)
    def resolve_approval(session_id: SessionId, req: ApprovalRequest, user: LimitedUser):
        """Approve or reject the pending tool call and continue the turn."""
        try:
            result = sessions().resolve(scoped(user, session_id), req.approval_id, req.approved)
        except ApprovalError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return ChatResponse(session_id=session_id, **result)

    @app.post("/sessions/{session_id}/approval/stream")
    def resolve_approval_stream(session_id: SessionId, req: ApprovalRequest, user: LimitedUser):
        """Like /approval, but streams the rest of the turn as Server-Sent Events."""
        try:
            events = sessions().resolve_stream(scoped(user, session_id), req.approval_id, req.approved)
        except ApprovalError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return sse(events)

    # ---- sessions ----------------------------------------------------------

    @app.get("/sessions", response_model=list[SessionInfo])
    def list_sessions(user: User):
        """List your conversation sessions."""
        result = []
        for s in sessions().list_sessions():
            own = unscoped(user, s["session_id"])
            if own is not None:
                result.append(SessionInfo(
                    session_id=own, message_count=s["message_count"], last_active=s["last_active"]
                ))
        return result

    @app.get("/sessions/{session_id}/history")
    def get_history(session_id: SessionId, user: User):
        """Get full conversation history for a session."""
        history = sessions().get_history(scoped(user, session_id))
        if not history:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return {"session_id": session_id, "messages": history}

    @app.get("/sessions/{session_id}/facts")
    def get_facts(session_id: SessionId, user: User):
        """Get the long-term facts the agent has saved for a session."""
        return {"session_id": session_id, "facts": sessions().get_facts(scoped(user, session_id))}

    @app.delete("/sessions/{session_id}/messages")
    def clear_history(session_id: SessionId, user: User):
        """Clear a session's conversation but keep its saved facts."""
        deleted = sessions().clear_history(scoped(user, session_id))
        return {"session_id": session_id, "deleted_messages": deleted}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: SessionId, user: User):
        """Delete a session, its history and its facts."""
        if not sessions().delete_session(scoped(user, session_id)):
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
        return {"deleted": True, "session_id": session_id}

    # ---- knowledge base and tools -----------------------------------------

    @app.post("/ingest", response_model=IngestResponse)
    def ingest_documents(user: LimitedUser, rebuild: bool = False):
        """Index new and changed files in docs/ (all files with ?rebuild=true)."""
        try:
            stats = get_rag_store().ingest(rebuild=rebuild)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return IngestResponse(**stats)

    @app.get("/tools")
    def list_tools(user: User):
        """List all tools: built-in ones plus those loaded from MCP servers."""
        schemas = get_default_registry().list_schemas()
        if state.bridge is not None:
            schemas += [t.to_ollama_schema() for t in state.bridge.tools]
        return {"tools": [
            {"name": s["function"]["name"], "description": s["function"]["description"],
             "parameters": s["function"]["parameters"]}
            for s in schemas
        ]}

    return app


def _configure_logging() -> None:
    level = get_settings().log_level.upper()
    logging.basicConfig(level=level, format="%(levelname)s:     [%(name)s] %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


_configure_logging()
app = create_app()
