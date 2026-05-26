from types import SimpleNamespace

from agent.core.tool_policy import ToolPolicy
from agent.core.tools import ToolRouter
from agent.tools.research_tool import RESEARCH_TOOL_NAMES, _get_research_tool_specs


def _research_spec_names(router: ToolRouter) -> set[str]:
    session = SimpleNamespace(tool_router=router)
    return {
        spec["function"]["name"] for spec in _get_research_tool_specs(session)
    }


def _research_spec(router: ToolRouter, name: str) -> dict:
    session = SimpleNamespace(tool_router=router)
    return next(
        spec
        for spec in _get_research_tool_specs(session)
        if spec["function"]["name"] == name
    )


def test_research_tool_policy_excludes_execution_and_write_tools():
    router = ToolRouter({}, local_mode=True)

    names = _research_spec_names(router)

    assert "bash" not in RESEARCH_TOOL_NAMES
    assert "bash" not in names
    assert "write" not in names
    assert "edit" not in names
    assert "hf_jobs" not in names
    assert "hf_repo_git" not in names
    assert "github_read_file" in names
    assert "web_search" in names
    assert "hf_repo_files" in names


def test_research_repo_files_are_limited_to_read_only_operations():
    router = ToolRouter({}, local_mode=True)

    repo_files_spec = _research_spec(router, "hf_repo_files")
    operation_schema = repo_files_spec["function"]["parameters"]["properties"][
        "operation"
    ]

    assert operation_schema["enum"] == ["list", "read"]


def test_research_policy_respects_parent_session_policy():
    router = ToolRouter(
        {},
        local_mode=True,
        tool_policy=ToolPolicy(denied_tools={"web_search"}),
    )

    names = _research_spec_names(router)

    assert "web_search" not in names
    assert "github_read_file" in names
