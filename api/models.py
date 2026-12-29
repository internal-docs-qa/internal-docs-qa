"""Request and response shapes for the API."""

from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    """What a caller sends."""

    query: str = Field(min_length=1, description="The natural language question")
    top_k: int = Field(default=3, ge=1, le=20, description="How many chunks to return")


class RetrievedChunk(BaseModel):
    """One matching chunk and where it came from."""

    text: str
    filename: str
    path: str
    chunk_index: int
    distance: float


class RetrieveResponse(BaseModel):
    """What the caller gets back."""

    query: str
    results: list[RetrievedChunk]


class ErrorResponse(BaseModel):
    """A consistent error shape across every endpoint."""

    error: str
    message: str
    field: str | None = None


class ChatRequest(BaseModel):
    """A question for the full RAG pipeline."""

    question: str = Field(min_length=1, description="The natural language question")
    top_k: int = Field(default=3, ge=1, le=10, description="How many chunks to retrieve")


class Citation(BaseModel):
    """Where a piece of the answer came from."""

    filename: str
    path: str
    chunk_index: int


class ChatResponse(BaseModel):
    """An answer with its sources."""

    question: str
    answer: str
    citations: list[Citation]


class AgentChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="The natural language question",
        examples=["What is our deployment strategy, and who made the last commit?"],
    )


class AgentChatResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    tool_trace: list[str]
    steps: int
    hit_step_limit: bool


class SessionChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="The natural language question",
        examples=["What is our deployment strategy?"],
    )
    session_id: str | None = Field(
        default=None,
        description="Continue an existing conversation. Omit to start a new one.",
    )


class SessionChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    citations: list[Citation]
    tool_trace: list[str]
    steps: int
    hit_step_limit: bool
