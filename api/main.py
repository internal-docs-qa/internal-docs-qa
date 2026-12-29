"""FastAPI application exposing retrieval, generation and the agent."""

import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.models import (
    AgentChatRequest,
    AgentChatResponse,
    ChatRequest,
    ChatResponse,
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
from core.prompt_templates import REFUSAL_MESSAGE, format_context
from services.llm_service import FAILURE_MESSAGE, LLMService
from services.vector_store import VectorStore
from tools.github import GitHubTool
from tools.search_docs import SearchDocsTool

logger = logging.getLogger(__name__)

CHECKPOINT_DB = "checkpoints.db"

embedder: Embedder | None = None
store: VectorStore | None = None
llm: LLMService | None = None
agent: Agent | None = None
checkpoint_conn: sqlite3.Connection | None = None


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

    global embedder, store, llm, agent, checkpoint_conn

    logger.info("Loading embedding model")
    embedder = Embedder()
    store = VectorStore()
    llm = LLMService()

    # check_same_thread=False so FastAPI's thread pool can share one
    # connection; SqliteSaver locks internally.
    checkpoint_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    checkpointer = SqliteSaver(checkpoint_conn)
    checkpointer.setup()

    agent = Agent(
        model=build_model(),
        search_tool=SearchDocsTool(embedder=embedder, store=store),
        github_tool=GitHubTool(),
        checkpointer=checkpointer,
    )

    logger.info("Ready — collection holds %d chunks", store.count())

    yield

    if checkpoint_conn is not None:
        checkpoint_conn.close()

    embedder = None
    store = None
    llm = None
    agent = None
    checkpoint_conn = None


app = FastAPI(title="Internal Docs QA", lifespan=lifespan)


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
    "/api/v1/chat",
    response_model=ChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Not found"},
        405: {"model": ErrorResponse, "description": "Method not allowed"},
        422: {"model": ErrorResponse, "description": "Invalid request"},
        503: {"model": ErrorResponse, "description": "LLM provider unavailable"},
        500: {"model": ErrorResponse, "description": "Unexpected error"},
    },
)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question from the document collection, with sources."""
    if embedder is None or store is None or llm is None:
        raise RuntimeError("Service not initialised")

    vector = embedder.embed([request.question])[0]
    matches = store.query(vector, top_k=request.top_k)
    context = format_context(matches)
    answer = llm.generate_response(context, request.question)

    if answer == FAILURE_MESSAGE:
        logger.error("LLM unavailable for %r", request.question)
        raise HTTPException(status_code=503, detail=FAILURE_MESSAGE)

    if answer.strip() == REFUSAL_MESSAGE:
        logger.info("Refused: no grounded answer for %r", request.question)
        return ChatResponse(question=request.question, answer=answer, citations=[])

    citations = [
        Citation(
            filename=match["metadata"]["filename"],
            path=match["metadata"]["path"],
            chunk_index=match["metadata"]["chunk_index"],
        )
        for match in matches
    ]

    return ChatResponse(question=request.question, answer=answer, citations=citations)


@app.post(
    "/api/v2/chat",
    response_model=AgentChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Not found"},
        405: {"model": ErrorResponse, "description": "Method not allowed"},
        422: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Unexpected error"},
    },
)
def agent_chat(request: AgentChatRequest) -> AgentChatResponse:
    """Answer a question with the agent, reporting which tools it used."""
    if agent is None:
        raise RuntimeError("Service not initialised")

    result = agent.run(request.question)

    if result.hit_step_limit:
        logger.warning("Step limit reached for %r", request.question)

    citations = [
        Citation(
            filename=meta["filename"],
            path=meta["path"],
            chunk_index=meta["chunk_index"],
        )
        for meta in result.citations
    ]

    return AgentChatResponse(
        question=request.question,
        answer=result.answer,
        citations=citations,
        tool_trace=result.tool_trace,
        steps=result.steps,
        hit_step_limit=result.hit_step_limit,
    )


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
