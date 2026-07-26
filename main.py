import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

from memory.process_memory import MemoryVectorRetriever, SpecializedMemoryExtractor
from workflow.graph import app as workflow_app
from workflow.models import ComplianceReport, EvaluatorFeedback, PolicyExtraction
from workflow.utils import build_analytics_schema_summary
# we need to replace EGX with benchmark 


def load_json_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_or_create_analytics_schema() -> dict[str, Any]:
    if ANALYTICS_SCHEMA_PATH.exists():
        return load_json_file(ANALYTICS_SCHEMA_PATH)

    portfolio_analytics = load_json_file(ANALYTICS_PATH)
    analytics_schema = build_analytics_schema_summary(portfolio_analytics)
    with ANALYTICS_SCHEMA_PATH.open("w", encoding="utf-8") as file:
        json.dump(analytics_schema, file, indent=2, default=str, ensure_ascii=False)
    return analytics_schema


def load_analytics_sections() -> dict[str, Any]:
    sectioned_schema = load_json_file(ANALYTICS_SECTIONS_PATH)
    sections = sectioned_schema.get("sections", [])
    if len(sections) != 10:
        raise ValueError("Analytics schema must contain exactly 10 sections.")

    source_keys = [entry["key"] for entry in ANALYTICS_SCHEMA.get("entries", [])]
    section_keys = [
        entry["key"]
        for section in sections
        for entry in section.get("entries", [])
    ]
    if len(section_keys) != len(set(section_keys)):
        raise ValueError("An analytics metric appears in more than one section.")
    if len(section_keys) != len(source_keys) or set(section_keys) != set(source_keys):
        missing = sorted(set(source_keys) - set(section_keys))
        unexpected = sorted(set(section_keys) - set(source_keys))
        raise ValueError(
            f"Analytics section coverage is invalid; missing={missing}, "
            f"unexpected={unexpected}."
        )
    return sectioned_schema



BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_MEMORY_DIR = BASE_DIR / "chroma_db_langchain"
UI_DIR = BASE_DIR / "ui"
ANALYTICS_PATH = DATA_DIR / "output_analytics.json"
# PORTFOLIO_HOLDINGS_PATH = DATA_DIR / "portfolio_holdings.json"
ANALYTICS_SCHEMA_PATH = DATA_DIR / "analytics_schema_summary.json"
ANALYTICS_SECTIONS_PATH = DATA_DIR / "analytics_schema_sections.json"

ANALYTICS_SCHEMA = load_or_create_analytics_schema()
ANALYTICS_SECTIONS = load_analytics_sections()
sessions: dict[str, dict[str, Any]] = {}
session_locks: dict[str, asyncio.Lock] = {}
sessions_lock = asyncio.Lock()


app = FastAPI(
    title="Agentic Portfolio Analytics API",
    description="REST API for the LangGraph portfolio analytics agent.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # later we need to specify the actual origins that are allowed to access this API
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    response: str
    images: list[dict[str, str]] = Field(default_factory=list)


class CloseSessionResponse(BaseModel):
    status: str
    session_id: str
    memory: dict[str, Any]






async def create_initial_state(message: str, session_id: str) -> dict[str, Any]:
    portfolio_analytics = await asyncio.to_thread(load_json_file, ANALYTICS_PATH)
     
    return {
        "user_id": session_id,
        "session_id": session_id,
        # "portfolio_holdings": portfolio_holdings,
        "portfolio_analytics": portfolio_analytics,
        "analytics_schema": ANALYTICS_SCHEMA,
        "analytics_sections": ANALYTICS_SECTIONS,
        "selected_analytics_schema": {"sections": []},
        "messages": [HumanMessage(content=message)],
        "compliance_report": {},
        "IPS": {},
        "IPS_source_text": "",
        "evaluator_feedback": {},
        "max_iter": 0,
        "next_step": "policy_extractor",
    }


async def get_session_lock(session_id: str) -> asyncio.Lock:
    async with sessions_lock:
        lock = session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            session_locks[session_id] = lock
        return lock


async def get_state(session_id: str | None, message: str) -> tuple[str, dict[str, Any]]:
    if session_id:
        async with sessions_lock:
            existing_state = sessions.get(session_id)

        if existing_state:
            existing_state["messages"] = existing_state.get("messages", []) + [HumanMessage(content=message)]
            # existing_state["user_id"] = existing_state.get("user_id") or session_id
            # existing_state["session_id"] = session_id
            return session_id, existing_state

    new_session_id = session_id or str(uuid.uuid4())
    new_state = await create_initial_state(message, new_session_id)

    async with sessions_lock:
        sessions[new_session_id] = new_state

    return new_session_id, new_state


async def save_state(session_id: str, state: dict[str, Any]) -> None:
    async with sessions_lock:
        sessions[session_id] = state


async def run_agent(state: dict[str, Any]) -> dict[str, Any]:
    try:
        result = await workflow_app.ainvoke(state)
        return result if isinstance(result, dict) else state
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def session_transcript(state: dict[str, Any]) -> str:
    lines = []
    for message in state.get("messages", []):
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage):
            if not str(message.content).strip():
                continue
            role = "Agent"
        else:
            continue

        lines.append(f"{role}: {message.content}")

    return "\n".join(lines).strip()


async def persist_session_memory(session_id: str, state: dict[str, Any]) -> dict[str, Any]:
    transcript = session_transcript(state)
    if not transcript:
        return {"status": "skipped", "reason": "No user/agent transcript was available."}

    extractor = SpecializedMemoryExtractor(uid=session_id)
    memory = await extractor.process_all_memories(session_id, transcript)
    return {"status": "saved", "data": memory}


def latest_response(state: dict[str, Any]) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return str(message.content)

    report = state.get("compliance_report")
    if isinstance(report, ComplianceReport) and report.summary:
        return report.summary

    return "Workflow completed."


def latest_images(state: dict[str, Any]) -> list[dict[str, str]]:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            images = message.additional_kwargs.get("images", [])
            return images if isinstance(images, list) else []
    return []


def message_to_dict(message: BaseMessage) -> dict[str, Any]:
    return {
        "type": message.type,
        "content": message.content,
        "additional_kwargs": message.additional_kwargs,
        "response_metadata": message.response_metadata,
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseMessage):
        return message_to_dict(value)
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return jsonable_encoder(value)


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "service": "Agentic Portfolio Analytics API",
        "style": "REST",
        "routes": {
            "health": "GET /health",
            "chat": "POST /chat",
            "ui": "GET /ui",
            "sessions": "GET /sessions",
            "session": "GET /sessions/{session_id}",
            "memory": "GET /memory/{session_id}",
            "delete_session": "DELETE /sessions/{session_id}",
        },
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    session_id = request.session_id or str(uuid.uuid4())
    session_lock = await get_session_lock(session_id)
    async with session_lock:
        session_id, state = await get_state(session_id, request.message)
        state = await run_agent(state)
        await save_state(session_id, state)

    return ChatResponse(
        session_id=session_id,
        response=latest_response(state),
        images=latest_images(state),
    )


@app.get("/sessions")
async def list_sessions() -> dict[str, Any]:
    async with sessions_lock:
        session_items = []
        for session_id, state in sessions.items():
            messages = state.get("messages", [])
            last_user_message = next(
                (
                    message.content
                    for message in reversed(messages)
                    if isinstance(message, HumanMessage)
                ),
                "",
            )
            last_response = latest_response(state)
            session_items.append(
                {
                    "session_id": session_id,
                    "message_count": len(messages),
                    "last_user_message": str(last_user_message),
                    "last_response": last_response,
                }
            )

    return {"sessions": session_items}


@app.get("/sessions/{session_id}")
async def read_session(session_id: str) -> dict[str, Any]:
    session_lock = await get_session_lock(session_id)

    async with session_lock:
        async with sessions_lock:
            state = sessions.get(session_id)
            if not state:
                session_locks.pop(session_id, None)

        if not state:
            raise HTTPException(status_code=404, detail="Session not found")

        return {"session_id": session_id, "state": to_jsonable(state)}


@app.delete("/sessions/{session_id}", response_model=CloseSessionResponse)
async def delete_session(session_id: str) -> CloseSessionResponse:
    session_lock = await get_session_lock(session_id)

    async with session_lock:
        async with sessions_lock:
            state = sessions.get(session_id)

        if not state:
            async with sessions_lock:
                session_locks.pop(session_id, None)
            raise HTTPException(status_code=404, detail="Session not found")

        try:
            memory = await persist_session_memory(session_id, state)
        except Exception as exc:
            memory = {
                "status": "failed",
                "error": str(exc),
                "message": "Session was closed, but memory persistence failed.",
            }

        async with sessions_lock:
            sessions.pop(session_id, None)
            session_locks.pop(session_id, None)


    return CloseSessionResponse(status="closed", session_id=session_id, memory=memory)



app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
