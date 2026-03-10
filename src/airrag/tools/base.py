"""Tool framework: protocol, definitions, and registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Coroutine

from airrag.conversation.engine import ToolDef


def make_tool(
    name: str,
    description: str,
    parameters: dict,
    handler: Callable[..., Coroutine[Any, Any, str]],
) -> ToolDef:
    """Convenience factory for creating tools."""
    return ToolDef(
        name=name,
        description=description,
        parameters=parameters,
        handler=handler,
    )
