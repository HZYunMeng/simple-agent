"""Public API for the simple_agent package."""

from .approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    Approver,
    TerminalApprover,
)
from .agent_loop import AgentLoop, AgentMaxStepsError
from .conversation import Conversation, Message, ToolCall
from .model_client import (
    ModelClient,
    ModelClientError,
    ModelResponse,
    OpenAICompatibleClient,
)
from .shell_tools import ShellSecurityError, ShellTools
from .tool_registry import ToolArgumentError, ToolRegistry
from .workspace_tools import WorkspaceSecurityError, WorkspaceTools

__all__ = [
    "AgentLoop",
    "AgentMaxStepsError",
    "ApprovalDecision",
    "ApprovalPolicy",
    "ApprovalRequest",
    "Approver",
    "Conversation",
    "Message",
    "ModelClient",
    "ModelClientError",
    "ModelResponse",
    "OpenAICompatibleClient",
    "ShellSecurityError",
    "ShellTools",
    "ToolArgumentError",
    "ToolCall",
    "ToolRegistry",
    "TerminalApprover",
    "WorkspaceSecurityError",
    "WorkspaceTools",
]
