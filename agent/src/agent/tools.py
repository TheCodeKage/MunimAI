"""Tool injection container for the MunimAI agent library.

The host FastAPI application owns database access, WhatsApp messaging, and user
lookup implementations, and injects concrete callables (or LangChain ``BaseTool``
instances) via :class:`AgentTools` when constructing the graph.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)

ToolLike = Callable[..., Any] | BaseTool


def invoke_tool(tool: ToolLike, **kwargs: Any) -> Any:
    """Invoke either a plain Python callable or a LangChain :class:`BaseTool`."""
    tool_name = getattr(tool, "name", getattr(tool, "__name__", type(tool).__name__))
    logger.debug("Invoking tool %s with args=%s", tool_name, kwargs)
    if isinstance(tool, BaseTool):
        return tool.invoke(kwargs)
    return tool(**kwargs)


@dataclass(frozen=True, slots=True)
class AgentTools:
    """Dependency container holding the 6 injected domain tools.

    Each field accepts a plain Python callable or a LangChain ``BaseTool``
    supporting the following keyword arguments:
        fetch_balance: ``(*, user_id: str | None = None, fetch_all: bool = False)``
        fetch_records: ``(*, user_id: str | None = None, start_datetime=None, end_datetime=None)``
        add_loan: ``(*, user_id: str, amount: float, reason: str | None = None, occurred_at=None)``
        remove_loan: ``(*, user_id: str, amount: float, reason: str | None = None, occurred_at=None)``
        fuzzy_match: ``(*, username: str) -> Sequence[UserMatch | dict[str, Any]]``
        remind_user: ``(*, user_id: str | None = None, remind_all: bool = False, min_overdue_days=None)``
    """

    fetch_balance: ToolLike
    fetch_records: ToolLike
    add_loan: ToolLike
    remove_loan: ToolLike
    fuzzy_match: ToolLike
    remind_user: ToolLike

    def validate(self) -> None:
        """Fail fast at graph build time if any required tool is missing or non-invocable."""
        invalid = [
            f.name
            for f in fields(self)
            if not (
                isinstance(getattr(self, f.name, None), BaseTool)
                or callable(getattr(self, f.name, None))
            )
        ]
        if invalid:
            raise TypeError(
                f"AgentTools missing valid callable/BaseTool implementations for: {', '.join(invalid)}"
            )
