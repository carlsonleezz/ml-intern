import pytest

from agent.config import load_config
from agent.core.tool_policy import ToolPolicy, tool_policy_from_config
from agent.core.tools import ToolRouter


def _spec_by_name(router: ToolRouter, name: str) -> dict:
    return next(
        spec
        for spec in router.get_tool_specs_for_llm()
        if spec["function"]["name"] == name
    )


@pytest.mark.asyncio
async def test_tool_router_hides_and_denies_blocked_tool():
    router = ToolRouter(
        {},
        local_mode=True,
        tool_policy=ToolPolicy(denied_tools={"bash"}),
    )

    names = {spec["function"]["name"] for spec in router.get_tool_specs_for_llm()}

    assert "bash" not in names
    output, ok = await router.call_tool("bash", {"command": "echo blocked"})
    assert ok is False
    assert "blocked by tool policy" in output


@pytest.mark.asyncio
async def test_tool_router_filters_and_denies_operations():
    router = ToolRouter(
        {},
        local_mode=True,
        tool_policy=ToolPolicy(
            allowed_operations={"hf_repo_files": {"list", "read"}}
        ),
    )

    repo_files_spec = _spec_by_name(router, "hf_repo_files")
    operation_schema = repo_files_spec["function"]["parameters"]["properties"][
        "operation"
    ]

    assert operation_schema["enum"] == ["list", "read"]
    output, ok = await router.call_tool(
        "hf_repo_files",
        {"operation": "upload", "repo_id": "user/model", "path": "README.md"},
    )
    assert ok is False
    assert "operation 'upload' is not allowed" in output


def test_config_loads_tool_policy(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        """
        {
          "model_name": "moonshotai/Kimi-K2.6",
          "tool_policy": {
            "denied_tools": ["bash"],
            "allowed_operations": {"hf_repo_files": ["list", "read"]}
          }
        }
        """,
        encoding="utf-8",
    )

    config = load_config(str(config_path))
    policy = tool_policy_from_config(config.tool_policy)

    assert policy is not None
    assert policy.denial_reason("bash", {"command": "echo no"})
    assert policy.denial_reason("hf_repo_files", {"operation": "upload"})
    assert policy.denial_reason("hf_repo_files", {"operation": "read"}) is None
