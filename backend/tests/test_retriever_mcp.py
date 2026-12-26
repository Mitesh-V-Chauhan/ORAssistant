from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import AIMessage

from src.agents.retriever_mcp import MCP


def test_unknown_tool_does_not_stop_the_other_calls():
    """The model can name a tool that the MCP server does not offer."""
    known_tool = Mock(ainvoke=AsyncMock(return_value="synthesis finished"))
    known_tool.name = "make_step"
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "make_everything", "args": {}, "id": "1"},
            {"name": "make_step", "args": {"step": "synth"}, "id": "2"},
        ],
    )

    with patch("src.agents.retriever_mcp.get_tools", return_value=[known_tool]):
        result = MCP().mcp_tool_node({"messages": [message]})  # type: ignore

    error, output = [message.text for message in result["messages"]]
    assert "make_everything" in error
    assert "not available" in error
    assert output == "synthesis finished"
    known_tool.ainvoke.assert_awaited_once_with({"step": "synth"})
