"""Tests that the result of an MCP tool reaches the user on every path."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import chatbot
from src.agents.retriever_graph import RetrieverGraph
from src.api.models.response_model import UserInput
from src.api.routers import conversations


def tool_call(name: str, args: dict[str, str]) -> dict:
    return {"name": name, "args": args, "id": name, "type": "tool_call"}


@pytest.fixture
def make_graph():
    """Build the real graph with a scripted model and one MCP tool."""

    async def run_tool(args: dict[str, str]) -> list[dict[str, str]]:
        # langchain-mcp-adapters returns a list of content blocks.
        return [{"type": "text", "text": f"{args['step']} finished"}]

    make_step = Mock(ainvoke=AsyncMock(side_effect=run_tool))
    make_step.name = "make_step"

    def build(reply: AIMessage) -> RetrieverGraph:
        route = AIMessage(
            content="", tool_calls=[tool_call("mcp_info", {"query": "run"})]
        )

        class ScriptedModel:
            def bind_tools(self, tools, **kwargs):
                is_classifier = tools != [make_step]
                return RunnableLambda(lambda _: route if is_classifier else reply)

            def __call__(self, prompt):
                raise AssertionError("the RAG chain must not run")

        graph = RetrieverGraph(
            llm_model=ScriptedModel(),  # type: ignore[arg-type]
            embeddings_config={"type": "HF", "name": "test"},
            reranking_model_name="test",
            inbuilt_tool_calling=True,
            debug=True,
            enable_mcp=True,
        )
        graph.initialize()
        return graph

    with patch("src.agents.retriever_mcp.get_tools", return_value=[make_step]):
        yield build


def run_graph(graph: RetrieverGraph) -> list[dict]:
    assert graph.graph is not None
    inputs = {"messages": [("user", "run synthesis")], "chat_history": ""}
    return list(graph.graph.stream(inputs, stream_mode="updates"))  # type: ignore


@pytest.mark.parametrize(
    "parse", [conversations.parse_agent_output, chatbot.parse_output]
)
def test_returns_the_result_of_each_tool_call(make_graph, parse):
    reply = AIMessage(
        content="",
        tool_calls=[
            tool_call("make_step", {"step": "synth"}),
            tool_call("make_step", {"step": "place"}),
        ],
    )

    response, sources, tools = parse(run_graph(make_graph(reply)))

    assert response == "synth finished\n\nplace finished"
    assert sources == []
    assert tools == ["make_step", "make_step"]


@pytest.mark.parametrize(
    "parse", [conversations.parse_agent_output, chatbot.parse_output]
)
def test_returns_the_model_reply_when_it_calls_no_tool(make_graph, parse):
    reply = AIMessage(content="Which design should I use?")

    response, _, tools = parse(run_graph(make_graph(reply)))

    assert response == "Which design should I use?"
    assert tools == []


def test_stream_sends_the_tool_result(make_graph, monkeypatch):
    reply = AIMessage(
        content="", tool_calls=[tool_call("make_step", {"step": "synth"})]
    )
    graph = make_graph(reply)
    monkeypatch.setattr(conversations, "use_db", False)
    monkeypatch.setattr(conversations, "get_graph", lambda: graph)

    async def collect() -> list[str]:
        user_input = UserInput(query="run synthesis")
        return [
            part async for part in conversations.get_response_stream(user_input, None)
        ]

    parts = asyncio.run(collect())

    assert parts == ["synth finished\n\n", "Sources: \n\n"]
