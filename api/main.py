"""FastAPI application exposing document retrieval and the agent."""

import json
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.redis import RedisSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.models import (
    Citation,
    ErrorResponse,
    RetrievedChunk,
    RetrieveRequest,
    RetrieveResponse,
    SessionChatRequest,
    SessionChatResponse,
)
from core.agent import Agent, build_model
from core.embedder import Embedder
from services.vector_store import VectorStore
from tools.github import GitHubTool
from tools.search_docs import SearchDocsTool

logger = logging.getLogger(__name__)

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")
SESSION_TTL = {"default_ttl": 60, "refresh_on_read": True}

embedder: Embedder | None = None
store: VectorStore | None = None
agent: Agent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the model and connect to Chroma once, when the server starts."""
    logging.basicConfig(level=logging.INFO)
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "google_genai",
        "sentence_transformers",
        "transformers",
        "huggingface_hub",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    global embedder, store, agent

    logger.info("Loading embedding model")
    embedder = Embedder()
    store = VectorStore()

    checkpointer = RedisSaver(REDIS_URL, ttl=SESSION_TTL)
    checkpointer.setup()

    async_checkpointer = AsyncRedisSaver(REDIS_URL, ttl=SESSION_TTL)
    await async_checkpointer.asetup()

    logger.info(
        "Sessions in Redis at %s, expiring after %d min of inactivity",
        REDIS_URL,
        SESSION_TTL["default_ttl"],
    )

    agent = Agent(
        model=build_model(),
        search_tool=SearchDocsTool(embedder=embedder, store=store),
        github_tool=GitHubTool(),
        checkpointer=checkpointer,
        async_checkpointer=async_checkpointer,
    )

    logger.info("Ready — collection holds %d chunks", store.count())

    yield

    embedder = None
    store = None
    agent = None


app = FastAPI(title="Internal Docs QA", lifespan=lifespan)
# The React dev server runs on a different port, which browsers treat as a
# different origin and block by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return our own error shape instead of FastAPI's default."""
    first = exc.errors()[0]
    parts = [str(part) for part in first["loc"] if part != "body"]
    field = ".".join(parts) if parts else "body"

    logger.warning("Validation failed on %s: %s", field, first["msg"])

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error="validation_error",
            message=first["msg"],
            field=field,
        ).model_dump(),
    )


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Return our error shape for FastAPI's own errors (404, 405, ...)."""
    logger.warning("HTTP %d on %s %s", exc.status_code, request.method, request.url.path)

    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="http_error",
            message=str(exc.detail),
        ).model_dump(exclude_none=True),
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch anything unexpected without leaking internals."""
    logger.exception("Unhandled error on %s", request.url.path)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="internal_error",
            message="Something went wrong processing this request.",
        ).model_dump(exclude_none=True),
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.post(
    "/api/v1/retrieve",
    response_model=RetrieveResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Not found"},
        405: {"model": ErrorResponse, "description": "Method not allowed"},
        422: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Unexpected error"},
    },
)
def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    """Find the chunks most similar to a query."""
    if embedder is None or store is None:
        raise RuntimeError("Service not initialised")

    vector = embedder.embed([request.query])[0]
    matches = store.query(vector, top_k=request.top_k)

    results = [
        RetrievedChunk(
            text=match["text"],
            filename=match["metadata"]["filename"],
            path=match["metadata"]["path"],
            chunk_index=match["metadata"]["chunk_index"],
            distance=match["distance"],
        )
        for match in matches
    ]

    return RetrieveResponse(query=request.query, results=results)


@app.post(
    "/api/v3/chat",
    response_model=SessionChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Not found"},
        405: {"model": ErrorResponse, "description": "Method not allowed"},
        422: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Unexpected error"},
    },
)
def chat_v3(request: SessionChatRequest) -> SessionChatResponse:
    """Answer a question in the context of a conversation."""
    if agent is None:
        raise RuntimeError("Service not initialised")

    session_id = request.session_id or str(uuid4())
    logger.info(
        "Session %s (%s)",
        session_id,
        "new" if request.session_id is None else "continuing",
    )

    result = agent.run(request.question, session_id=session_id)

    if result.hit_step_limit:
        logger.warning("Step limit reached in session %s", session_id)

    citations = [
        Citation(
            filename=meta["filename"],
            path=meta["path"],
            chunk_index=meta["chunk_index"],
        )
        for meta in result.citations
    ]

    return SessionChatResponse(
        session_id=session_id,
        question=request.question,
        answer=result.answer,
        citations=citations,
        tool_trace=result.tool_trace,
        steps=result.steps,
        hit_step_limit=result.hit_step_limit,
    )


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/v3/chat/stream")
async def chat_stream(request: SessionChatRequest) -> StreamingResponse:
    """Answer a question, streaming tokens and tool activity as they happen."""
    if agent is None:
        raise RuntimeError("Service not initialised")

    session_id = request.session_id or str(uuid4())
    logger.info(
        "Streaming session %s (%s)",
        session_id,
        "new" if request.session_id is None else "continuing",
    )

    async def events() -> AsyncGenerator[str]:
        yield sse("start", {"session_id": session_id})
        async for kind, payload in agent.stream(request.question, session_id=session_id):
            yield sse(kind, payload)

    return StreamingResponse(events(), media_type="text/event-stream")
