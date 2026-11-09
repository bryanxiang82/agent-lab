"""Streamlit chat frontend for the Agent Lab FastAPI backend."""

from __future__ import annotations

import json

import requests
import streamlit as st

API_BASE = "http://localhost:8000"
REQUEST_TIMEOUT = 120

st.set_page_config(page_title="Agent Lab", page_icon="robot", layout="centered")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def api_chat(session_id: str, message: str) -> dict:
    resp = requests.post(
        f"{API_BASE}/chat",
        json={"session_id": session_id, "message": message},
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def api_get_history(session_id: str) -> list[dict]:
    resp = requests.get(f"{API_BASE}/sessions/{session_id}/history", timeout=REQUEST_TIMEOUT)
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    return resp.json().get("messages", [])


def api_list_sessions() -> list[dict]:
    resp = requests.get(f"{API_BASE}/sessions", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def api_ingest() -> dict:
    resp = requests.post(f"{API_BASE}/ingest", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def api_delete_session(session_id: str) -> None:
    requests.delete(f"{API_BASE}/sessions/{session_id}", timeout=REQUEST_TIMEOUT)


def api_clear_history(session_id: str) -> None:
    requests.delete(f"{API_BASE}/sessions/{session_id}/messages", timeout=REQUEST_TIMEOUT)


def api_get_facts(session_id: str) -> list[str]:
    resp = requests.get(f"{API_BASE}/sessions/{session_id}/facts", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.json().get("facts", [])


def api_chat_stream(session_id: str, message: str, tool_sink: list[dict]):
    """Generator yielding answer text deltas from the SSE endpoint.

    Tool-call events are appended to *tool_sink* (a caller-owned list) so the
    UI can display them after streaming finishes.
    """
    resp = requests.post(
        f"{API_BASE}/chat/stream",
        json={"session_id": session_id, "message": message},
        stream=True,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        payload = json.loads(line[len("data:"):].strip())
        etype = payload.get("type")
        if etype == "token":
            yield payload.get("text", "")
        elif etype == "tool":
            tool_sink.append({"name": payload.get("name"), "args": payload.get("args", {})})
        elif etype == "done":
            return


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = "web-user"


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
                st.success("Chat cleared")
            except requests.RequestException as exc:
                st.error(f"Failed: {exc}")

    if st.button("Forget everything", use_container_width=True, help="Deletes chat and facts"):
        try:
            api_delete_session(st.session_state.session_id)
            st.session_state.messages = []
            st.success("Session deleted")
        except requests.RequestException as exc:
            st.error(f"Failed: {exc}")

    if st.button("Ingest docs", use_container_width=True):
        try:
            result = api_ingest()
            st.success(f"Ingested {result['documents']} doc(s), {result['chunks']} chunk(s)")
        except requests.RequestException as exc:
            st.error(f"Ingest failed: {exc}")

    st.divider()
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

st.title("Agent Lab")
st.caption(f"Model: qwen3:8b via Ollama  |  Session: {st.session_state.session_id}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tool_calls"):
            with st.expander("Tool calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", tc)
                    st.code(f"{fn.get('name')}({fn.get('arguments', {})})")

prompt = st.chat_input("Ask something...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            if stream_mode:
                tool_sink: list[dict] = []
                reply = st.write_stream(
                    api_chat_stream(st.session_state.session_id, prompt, tool_sink)
                )
                tool_calls = [
                    {"function": {"name": t["name"], "arguments": t["args"]}}
                    for t in tool_sink
                ]
            else:
                result = api_chat(st.session_state.session_id, prompt)
                reply = result.get("reply", "")
                tool_calls = result.get("tool_calls", [])
                st.markdown(reply)

            if tool_calls:
                with st.expander("Tool calls"):
                    for tc in tool_calls:
                        fn = tc.get("function", tc)
                        st.code(f"{fn.get('name')}({fn.get('arguments', {})})")
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "tool_calls": tool_calls}
            )
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
        else:
            st.rerun()  # redraw the sidebar so newly remembered facts show up
