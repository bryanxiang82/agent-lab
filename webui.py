"""Streamlit chat frontend for the Agent Lab FastAPI backend."""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import requests
import streamlit as st

API_BASE = os.environ.get("AGENT_LAB_API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 120

# One HTTP session for all calls; it carries the API key when one is set.
api = requests.Session()
if os.environ.get("AGENT_LAB_API_KEY"):
    api.headers["X-API-Key"] = os.environ["AGENT_LAB_API_KEY"]

st.set_page_config(page_title="Agent Lab", page_icon="robot", layout="centered")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_chat(session_id: str, message: str, model: str | None) -> dict:
    resp = api.post(
        f"{API_BASE}/chat",
        json={"session_id": session_id, "message": message, "model": model},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def api_models() -> dict:
    resp = api.get(f"{API_BASE}/models", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def api_resolve(session_id: str, approval_id: str, approved: bool) -> dict:
    resp = api.post(
        f"{API_BASE}/sessions/{session_id}/approval",
        json={"approval_id": approval_id, "approved": approved},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def api_get_pending(session_id: str) -> dict | None:
    resp = api.get(f"{API_BASE}/sessions/{session_id}/pending", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json().get("pending_approval")


def api_get_history(session_id: str) -> list[dict]:
    resp = api.get(f"{API_BASE}/sessions/{session_id}/history", timeout=REQUEST_TIMEOUT)
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    return resp.json().get("messages", [])


def api_list_sessions() -> list[dict]:
    resp = api.get(f"{API_BASE}/sessions", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def api_ingest() -> dict:
    resp = api.post(f"{API_BASE}/ingest", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def api_delete_session(session_id: str) -> None:
    api.delete(f"{API_BASE}/sessions/{session_id}", timeout=REQUEST_TIMEOUT)


def api_clear_history(session_id: str) -> None:
    api.delete(f"{API_BASE}/sessions/{session_id}/messages", timeout=REQUEST_TIMEOUT)


def api_get_facts(session_id: str) -> list[str]:
    resp = api.get(f"{API_BASE}/sessions/{session_id}/facts", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json().get("facts", [])


def stream_events(path: str, payload: dict, sink: dict[str, Any]):
    """Generator yielding answer text deltas from an SSE endpoint.

    Tool calls are appended to sink["tools"], and an approval request is
    stored in sink["approval"], so the UI can show them after streaming.
    """
    resp = api.post(f"{API_BASE}{path}", json=payload, stream=True, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        payload = json.loads(line[len("data:"):].strip())
        etype = payload.get("type")
        if etype == "token":
            yield payload.get("text", "")
        elif etype == "tool":
            sink["tools"].append({"name": payload.get("name"), "args": payload.get("args", {})})
        elif etype == "approval_required":
            sink["approval"] = {k: payload.get(k) for k in ("id", "name", "args", "reason")}
            return
        elif etype == "done":
            return


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = "web-user"
if "pending" not in st.session_state:
    st.session_state.pending = None


def _load_history_into_view(session_id: str) -> None:
    """Fetch server-side history and convert it to the UI message format."""
    history = api_get_history(session_id)
    view: list[dict] = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            view.append({"role": "user", "content": content})
        elif role == "assistant" and content:
            view.append({"role": "assistant", "content": content})
    st.session_state.messages = view
    st.session_state.pending = api_get_pending(session_id)


def _show_tool_calls(tool_calls: list[dict]) -> None:
    if tool_calls:
        with st.expander("Tool calls"):
            for tc in tool_calls:
                fn = tc.get("function", tc)
                st.code(f"{fn.get('name')}({fn.get('arguments', {})})")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Session")
    st.session_state.session_id = st.text_input(
        "Session ID", value=st.session_state.session_id
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Load history", use_container_width=True):
            try:
                _load_history_into_view(st.session_state.session_id)
                st.success("History loaded")
            except requests.RequestException as exc:
                st.error(f"Failed: {exc}")
    with col2:
        if st.button("Clear chat", use_container_width=True, help="Keeps remembered facts"):
            try:
                api_clear_history(st.session_state.session_id)
                st.session_state.messages = []
                st.session_state.pending = None
                st.success("Chat cleared")
            except requests.RequestException as exc:
                st.error(f"Failed: {exc}")

    if st.button("Forget everything", use_container_width=True, help="Deletes chat and facts"):
        try:
            api_delete_session(st.session_state.session_id)
            st.session_state.messages = []
            st.session_state.pending = None
            st.success("Session deleted")
        except requests.RequestException as exc:
            st.error(f"Failed: {exc}")

    if st.button("Ingest docs", use_container_width=True):
        try:
            result = api_ingest()
            st.success(
                f"{result['files']} file(s), {result['chunks']} chunk(s): "
                f"{result['added']} added, {result['updated']} updated, {result['removed']} removed"
            )
        except requests.RequestException as exc:
            st.error(f"Ingest failed: {exc}")

    st.divider()
    try:
        models = api_models()
        names = [m["name"] for m in models["models"]]
        labels = {m["name"]: m["name"] + ("" if m["reachable"] else "  (offline)") for m in models["models"]}
        model = st.selectbox("Model", names, index=names.index(models["default"]),
                             format_func=labels.get,
                             help="Switching keeps the conversation; the next reply comes from the new model.")
    except requests.RequestException:
        model = None
    stream_mode = st.toggle("Stream responses", value=True)

    st.divider()
    st.subheader("Remembered facts")
    try:
        facts = api_get_facts(st.session_state.session_id)
        for fact in facts:
            st.caption(f"- {fact}")
        if not facts:
            st.caption("Nothing remembered yet.")
    except requests.RequestException:
        st.caption("Backend not reachable.")

    st.divider()
    st.subheader("All sessions")
    try:
        sessions = api_list_sessions()
        if sessions:
            for s in sessions:
                st.caption(
                    f"{s['session_id']} — {s['message_count']} msgs "
                    f"(last: {s.get('last_active', 'n/a')})"
                )
        else:
            st.caption("No sessions yet.")
    except requests.RequestException:
        st.caption("Backend not reachable.")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

def respond(stream_path: str, payload: dict, plain_call: Callable[[], dict]) -> None:
    """Render one assistant response (streamed or not), then redraw the page."""
    with st.chat_message("assistant"):
        try:
            if stream_mode:
                sink: dict[str, Any] = {"tools": [], "approval": None}
                reply = st.write_stream(stream_events(stream_path, payload, sink))
                tool_calls = [
                    {"function": {"name": t["name"], "arguments": t["args"]}}
                    for t in sink["tools"]
                ]
                pending = sink["approval"]
            else:
                result = plain_call()
                reply = result.get("reply", "")
                tool_calls = result.get("tool_calls", [])
                pending = result.get("pending_approval")
                st.markdown(reply)
            _show_tool_calls(tool_calls)
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            return

    reply = reply if isinstance(reply, str) else ""
    if reply or tool_calls:
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "tool_calls": tool_calls}
        )
    st.session_state.pending = pending
    st.rerun()  # redraw the sidebar and the approval panel


st.title("Agent Lab")
st.caption(f"Model: {model or 'default'}  |  Session: {st.session_state.session_id}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        _show_tool_calls(msg.get("tool_calls") or [])

session_id = st.session_state.session_id
pending = st.session_state.pending
if pending:
    with st.chat_message("assistant"):
        st.warning(f"I want to run **{pending['name']}**. Do you allow it?")
        if pending.get("reason"):
            st.caption(pending["reason"])
        st.json(pending["args"])
        col1, col2 = st.columns(2)
        approve = col1.button("Approve", type="primary", use_container_width=True)
        reject = col2.button("Reject", use_container_width=True)
    if approve or reject:
        st.session_state.pending = None
        respond(
            f"/sessions/{session_id}/approval/stream",
            {"approval_id": pending["id"], "approved": approve},
            lambda: api_resolve(session_id, pending["id"], approve),
        )

prompt = st.chat_input("Ask something...")
if prompt:
    # Sending a new message declines any pending tool call on the server.
    st.session_state.pending = None
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    respond(
        "/chat/stream",
        {"session_id": session_id, "message": prompt, "model": model},
        lambda: api_chat(session_id, prompt, model),
    )
