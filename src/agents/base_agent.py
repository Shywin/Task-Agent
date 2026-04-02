import json
import re
from typing import Annotated

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from src.tools.notion_guard import validate_notion_write_args
from src.observability.logger import logger

MAX_ITERATIONS = 10  # max LLM calls per sub-agent invocation


def _recover_groq_xml_tool_call(exc) -> AIMessage | None:
    """
    Groq's llama models sometimes produce XML-style tool calls:
        <function=tool_name>{...json args...}</function>
    Groq then returns a 400 tool_use_failed error with the raw generation in
    the body.  We parse it and build a valid AIMessage so the graph can
    continue instead of crashing.
    """
    try:
        body = getattr(exc, "body", None) or {}
        err = body.get("error", {}) if isinstance(body, dict) else {}
        if err.get("code") != "tool_use_failed":
            return None

        raw = err.get("failed_generation", "")
        # <function=tool_name>{...}  or  <function=tool_name>{...}</function>
        match = re.search(r"<function=([^>]+)>\s*(\{.*\})\s*(?:</function>)?", raw, re.DOTALL)
        if not match:
            return None

        tool_name = match.group(1).strip()
        args = json.loads(match.group(2).strip())

        logger.warning(
            "call_model.groq_xml_recovery",
            tool=tool_name,
            args_keys=list(args.keys()),
        )
        return AIMessage(
            content="",
            tool_calls=[{"id": f"recovered_{tool_name}", "name": tool_name, "args": args, "type": "tool_call"}],
        )
    except Exception:
        return None


class SubAgentState(TypedDict):
    messages: Annotated[list, add_messages]


def _normalize_args(args: dict) -> dict:
    """Coerce common LLM mistakes before tool invocation."""
    import json
    normalized = {}
    for k, v in args.items():
        # Drop empty strings — APIs treat "" as invalid for UUID/enum fields
        if v == "" or v == [] or v is None:
            continue
        # {"query": {"value": "..."}} → {"query": "..."}
        if isinstance(v, dict) and len(v) == 1:
            v = next(iter(v.values()))
        # JSON-stringified lists → real lists
        if isinstance(v, str) and v.startswith("[") and v.endswith("]"):
            try:
                v = json.loads(v)
            except Exception:
                pass
        normalized[k] = v
    return normalized


def build_sub_agent_graph(llm_with_tools, tools: list, system_prompt: str):
    tools_by_name = {t.name: t for t in tools}

    def _make_call_model():
        async def call_model(state: SubAgentState) -> dict:
            messages = [SystemMessage(content=system_prompt)] + state["messages"]
            try:
                response = await llm_with_tools.ainvoke(messages)
            except Exception as exc:
                recovered = _recover_groq_xml_tool_call(exc)
                if recovered is not None:
                    return {"messages": [recovered]}
                raise
            logger.info(
                "call_model.response",
                content=str(response.content)[:300],
                tool_calls=response.tool_calls if hasattr(response, "tool_calls") else [],
                tools_available=[t.name for t in tools],
            )
            return {"messages": [response]}
        return call_model

    def _make_call_tools():
        async def call_tools(state: SubAgentState) -> dict:
            tool_calls = state["messages"][-1].tool_calls
            results = []
            for tc in tool_calls:
                tool = tools_by_name.get(tc["name"])
                if tool is None:
                    content = f"Error: tool '{tc['name']}' not found."
                else:
                    args = _normalize_args(tc["args"])
                    logger.info("tool.call", tool=tc["name"], args=args)
                    content = str(await tool.ainvoke(args))
                    logger.info("tool.result", tool=tc["name"], result=content[:500])
                results.append(ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"]))
            return {"messages": results}
        return call_tools

    def should_continue(state: SubAgentState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return END
        llm_calls = sum(1 for m in state["messages"] if isinstance(m, AIMessage))
        if llm_calls >= MAX_ITERATIONS:
            logger.warning("should_continue.max_iterations", count=llm_calls)
            return END
        return "call_tools"

    graph = StateGraph(SubAgentState)
    graph.add_node("call_model", _make_call_model())
    graph.add_node("call_tools", _make_call_tools())
    graph.set_entry_point("call_model")
    graph.add_conditional_edges("call_model", should_continue, {"call_tools": "call_tools", END: END})
    graph.add_edge("call_tools", "call_model")
    return graph.compile()
