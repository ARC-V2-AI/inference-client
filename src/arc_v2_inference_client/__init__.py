"""Client SDK for the ARC V2 inference-runtime service."""

from .agent import Agent, AsyncAgent
from .client import AsyncInferenceClient, InferenceClient
from .config import ClientConfig
from .errors import (
    AgentLoopError,
    InferenceAPIError,
    InferenceClientError,
    ToolExecutionError,
    InferenceConnectionError,
    InferenceProtocolError,
    InferenceTimeoutError,
    InferenceTransportError,
    MemoryAPIError,
)
from .memory import AsyncMemoryClient, MemoryClient
from .tools import Tool, tool
from .types import (
    AgentEvent,
    AgentResult,
    AgentTrace,
    ChatContext,
    ChatMessage,
    ChatResponse,
    EmbeddingResponse,
    ModelInfo,
    StreamEvent,
    TokenizeResponse,
    TokenizedInput,
    ToolCall,
)

Client = InferenceClient
AsyncClient = AsyncInferenceClient
__version__ = "3.2.0"

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentLoopError",
    "AgentResult",
    "AgentTrace",
    "AsyncMemoryClient",
    "AsyncAgent",
    "AsyncClient",
    "AsyncInferenceClient",
    "ChatContext",
    "ChatMessage",
    "ChatResponse",
    "Client",
    "ClientConfig",
    "EmbeddingResponse",
    "InferenceAPIError",
    "InferenceConnectionError",
    "InferenceClient",
    "InferenceClientError",
    "InferenceProtocolError",
    "InferenceTimeoutError",
    "InferenceTransportError",
    "MemoryAPIError",
    "MemoryClient",
    "ModelInfo",
    "StreamEvent",
    "TokenizeResponse",
    "TokenizedInput",
    "Tool",
    "ToolCall",
    "ToolExecutionError",
    "tool",
]
