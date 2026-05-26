"""Session-scoped tool allow/deny policy."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


def _to_frozenset(value: Iterable[str] | None) -> frozenset[str] | None:
    if value is None:
        return None
    return frozenset(str(item) for item in value)


def _normalize_operation_map(
    value: Mapping[str, Iterable[str]] | None,
) -> dict[str, frozenset[str]]:
    if not value:
        return {}
    return {
        str(tool_name): frozenset(str(operation) for operation in operations)
        for tool_name, operations in value.items()
    }


@dataclass
class ToolPolicy:
    """Hard allow/deny rules for tool exposure and execution."""

    allowed_tools: Iterable[str] | None = None
    denied_tools: Iterable[str] = field(default_factory=frozenset)
    allowed_operations: Mapping[str, Iterable[str]] = field(default_factory=dict)
    denied_operations: Mapping[str, Iterable[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.allowed_tools = _to_frozenset(self.allowed_tools)
        self.denied_tools = _to_frozenset(self.denied_tools) or frozenset()
        self.allowed_operations = _normalize_operation_map(self.allowed_operations)
        self.denied_operations = _normalize_operation_map(self.denied_operations)

    def denial_reason(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> str | None:
        if tool_name in self.denied_tools:
            return f"tool '{tool_name}' is denied"
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            return f"tool '{tool_name}' is not in the allowed tool list"

        operation = None
        if isinstance(arguments, dict):
            operation = arguments.get("operation")
        if operation is None:
            return None

        operation = str(operation)
        if operation in self.denied_operations.get(tool_name, frozenset()):
            return f"operation '{operation}' is denied for tool '{tool_name}'"

        allowed = self.allowed_operations.get(tool_name)
        if allowed is not None and operation not in allowed:
            allowed_list = ", ".join(sorted(allowed))
            return (
                f"operation '{operation}' is not allowed for tool '{tool_name}' "
                f"(allowed: {allowed_list})"
            )
        return None

    def allows_tool_name(self, tool_name: str) -> bool:
        return self.denial_reason(tool_name) is None

    def filter_tool_spec(self, spec: dict[str, Any]) -> dict[str, Any] | None:
        function = spec.get("function") or {}
        tool_name = function.get("name")
        if not tool_name or not self.allows_tool_name(tool_name):
            return None

        filtered = deepcopy(spec)
        filtered_function = filtered.get("function") or {}
        parameters = filtered_function.get("parameters") or {}
        operation_property = (
            parameters.get("properties", {}).get("operation")
            if isinstance(parameters, dict)
            else None
        )

        allowed_operations = self.allowed_operations.get(tool_name)
        denied_operations = self.denied_operations.get(tool_name, frozenset())
        visible_operations: list[str] | None = None

        if isinstance(operation_property, dict):
            enum = operation_property.get("enum")
            if isinstance(enum, list):
                visible_operations = [
                    str(operation)
                    for operation in enum
                    if (
                        allowed_operations is None
                        or str(operation) in allowed_operations
                    )
                    and str(operation) not in denied_operations
                ]
                if not visible_operations:
                    return None
                operation_property["enum"] = visible_operations

        if visible_operations is None and allowed_operations is not None:
            visible_operations = sorted(allowed_operations)

        if visible_operations is not None:
            description = filtered_function.get("description") or ""
            policy_note = (
                "\n\nTool policy: only these operations are available here: "
                + ", ".join(visible_operations)
                + "."
            )
            if policy_note not in description:
                filtered_function["description"] = description + policy_note

        return filtered


def filter_tool_specs(
    specs: Iterable[dict[str, Any]], policy: ToolPolicy | None
) -> list[dict[str, Any]]:
    if policy is None:
        return list(specs)
    filtered: list[dict[str, Any]] = []
    for spec in specs:
        filtered_spec = policy.filter_tool_spec(spec)
        if filtered_spec is not None:
            filtered.append(filtered_spec)
    return filtered


def tool_policy_from_config(config: Any | None) -> ToolPolicy | None:
    if config is None or isinstance(config, ToolPolicy):
        return config
    return ToolPolicy(
        allowed_tools=getattr(config, "allowed_tools", None),
        denied_tools=getattr(config, "denied_tools", ()),
        allowed_operations=getattr(config, "allowed_operations", {}),
        denied_operations=getattr(config, "denied_operations", {}),
    )


READ_ONLY_RESEARCH_TOOL_NAMES = frozenset(
    {
        "read",
        "explore_hf_docs",
        "fetch_hf_docs",
        "find_hf_api",
        "hf_papers",
        "github_find_examples",
        "github_list_repos",
        "github_read_file",
        "web_search",
        "hf_inspect_dataset",
        "hf_repo_files",
    }
)


READ_ONLY_RESEARCH_TOOL_POLICY = ToolPolicy(
    allowed_tools=READ_ONLY_RESEARCH_TOOL_NAMES,
    allowed_operations={"hf_repo_files": {"list", "read"}},
)
