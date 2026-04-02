"""
maestro_agent.py — Maestro orchestrator

Graph responsibilities (and only these):
  1. Typed Maestro → agent delegation via MaestroState / SubAgentState
  2. LangSmith tracing via run config tags + metadata
  3. Scribe (Notion) & Herald (Slack) as first-class sub agents
  4. Human-in-the-loop interrupt() before any write / send action
"""

from typing import Annotated, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph as CompiledGraph
from langgraph.types import Command
from typing_extensions import TypedDict

from pydantic import ValidationError

from src.config import settings
from src.models.maestro_models import ApprovalRequest, ExecutionPlan
from src.models.agent_io_models import AgentInput, AgentOutput, AGENT_OUTPUT_MODELS
from src.prompts.maestro_prompt import get_maestro_system_prompt
from src.agents.base_agent import SubAgentState
from src.agents.scribe_agent import build_scribe_agent
from src.agents.herald_agent import build_herald_agent
from src.agents.surfer_agent import build_surfer_agent
from src.agents.mouli_agent import build_mouli_agent
from src.hitl.checkpoint import _make_hitl_check_node, make_route_after_hitl
from src.observability.logger import logger


# ---------------------------------------------------------------------------
# 1. Typed state — hardens Maestro → Surfer delegation
# ---------------------------------------------------------------------------

def _last_wins(existing, new):
    return new


class MaestroState(TypedDict):
    # Immutable input
    user_task: str
    session_id: str

    # Set once by maestro_plan
    execution_plan: ExecutionPlan | None

    # Execution tracking (replaced wholesale on each update)
    current_task_index: Annotated[int, _last_wins]
    completed_results: Annotated[dict, _last_wins]   # task_id → str
    validated_outputs: Annotated[dict, _last_wins]   # task_id → AgentOutput

    # 4. HITL state
    pending_approval: ApprovalRequest | None
    hitl_decisions: Annotated[dict, _last_wins]       # task_id → bool

    # Final result
    final_output: str | None

    # Maestro's own LLM thread
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# MCP server config
# ---------------------------------------------------------------------------

def _mcp_config() -> dict:
    return {
        "notion": {
            "command": "npx",
            "args": ["-y", "@notionhq/notion-mcp-server"],
            "env": {"NOTION_TOKEN": settings.notion_api_key},
            "transport": "stdio",
        },
        "slack": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-slack"],
            "env": {
                "SLACK_BOT_TOKEN": settings.slack_bot_token,
                "SLACK_TEAM_ID": settings.slack_team_id,
            },
            "transport": "stdio",
        },
    }


# ---------------------------------------------------------------------------
# Plan node — decomposes task into subtasks assigned to agents
# ---------------------------------------------------------------------------

def _make_maestro_plan(llm):
    planner = llm.with_structured_output(ExecutionPlan)

    async def maestro_plan(state: MaestroState) -> dict:
        session_id = state["session_id"]
        logger.info("maestro_plan.start", session_id=session_id)

        prompt = (
            "Analyse the user task and identify the all subtasks needed to complete it.\n"
"Decompose the objectives into subtasks and assign each to the right agent.\n\n"
"Available agents:\n"
"  - herald : ALL Slack operations (read messages, post messages, reply to Slack)\n"
"  - scribe  : ALL Notion operations (read pages, write pages, databases)\n"
"  - surfer  : ONLY web search — only use if user explicitly asks to search online\n"
"  - mouli  : ALL content generation (drafting replies, composing messages, summarising, analysing)\n\n"
"Rules:\n"
"  1. Never assign content creation to herald or scribe — that is mouli's job\n"
"  2. Never assign Slack operations to surfer — that is herald's job\n"
"  3. Always use mouli between a read task and a send/write task\n"
"  4. Only include agents that are genuinely needed\n"
"  5. requires_approval=true only for tasks that write to Notion or post to Slack\n"
"  6. Express data dependencies via depends_on (task_ids that must finish first)\n\n"

f"User task: {state['user_task']}"
        )
        plan: ExecutionPlan = await planner.ainvoke([
            SystemMessage(content=get_maestro_system_prompt()),
            HumanMessage(content=prompt),
        ])

        logger.info(
            "maestro_plan.done",
            session_id=session_id,
            subtasks=[s.task_id for s in plan.subtasks],
            requires_approval=plan.requires_approval,
        )
        return {
            "execution_plan": plan,
            "current_task_index": 0,
            "completed_results": {},
            "validated_outputs": {},
            "hitl_decisions": {},
            "messages": [HumanMessage(content=f"Task: {state['user_task']}")],
        }

    return maestro_plan


# ---------------------------------------------------------------------------
# Dispatch node — typed delegation from Maestro to agents
# ---------------------------------------------------------------------------

def _make_maestro_dispatch(agents: dict[str, CompiledGraph]):
    async def maestro_dispatch(state: MaestroState) -> dict:
        plan = state["execution_plan"]
        idx = state["current_task_index"]
        subtask = plan.subtasks[idx]
        task_id = subtask.task_id
        session_id = state["session_id"]

        logger.info("dispatch.start", session_id=session_id, task_id=task_id, surfer=subtask.agent)

        # --- INPUT VALIDATION ---
        try:
            agent_input_model = AgentInput(
                instruction=subtask.description,
                context={dep: state["completed_results"].get(dep, "") for dep in subtask.depends_on},
            )
        except ValidationError as e:
            logger.warning("dispatch.input_invalid", task_id=task_id, error=str(e))
            agent_input_model = AgentInput(instruction=subtask.description or "[no instruction]")

        dep_context = "".join(
            f"\n\nContext from {dep_id}:\n{ctx}"
            for dep_id, ctx in agent_input_model.context.items()
            if ctx
        )
        instruction = agent_input_model.instruction + dep_context

        # --- AGENT CALL ---
        agent_input: SubAgentState = {"messages": [HumanMessage(content=instruction)]}
        logger.info("dispatch.agent_input", session_id=session_id, task_id=task_id, agent=subtask.agent, instruction=instruction[:500])
        agent = agents[subtask.agent]
        result = await agent.ainvoke(agent_input)
        raw_output: str = result["messages"][-1].content
        logger.info("dispatch.agent_output", session_id=session_id, task_id=task_id, output=raw_output[:500])

        # --- OUTPUT VALIDATION ---
        output_cls = AGENT_OUTPUT_MODELS.get(subtask.agent, AgentOutput)
        try:
            validated = output_cls(
                status="success" if raw_output.strip() else "error",
                primary_result=raw_output if raw_output.strip() else "[no output]",
            )
        except ValidationError as e:
            logger.warning("dispatch.output_invalid", task_id=task_id, error=str(e))
            validated = AgentOutput(status="error", primary_result="[validation failed]")

        new_validated = {**state.get("validated_outputs", {}), task_id: validated}
        new_results = {**state["completed_results"], task_id: validated.primary_result}

        logger.info("dispatch.done", session_id=session_id, task_id=task_id, output_len=len(validated.primary_result))
        return {"completed_results": new_results, "validated_outputs": new_validated}

    return maestro_dispatch


# ---------------------------------------------------------------------------
# Increment index
# ---------------------------------------------------------------------------

def increment_index(state: MaestroState) -> dict:
    return {"current_task_index": state["current_task_index"] + 1}


# ---------------------------------------------------------------------------
# Synthesize node
# ---------------------------------------------------------------------------

def _make_maestro_synthesize(llm):
    async def maestro_synthesize(state: MaestroState) -> dict:
        plan = state["execution_plan"]
        session_id = state["session_id"]
        logger.info("synthesize.start", session_id=session_id)

        results_text = "\n\n".join(
            f"## {tid}\n{out}" for tid, out in state["completed_results"].items()
        )
        response = await llm.ainvoke([
            SystemMessage(content=get_maestro_system_prompt()),
            HumanMessage(content=(
                f"Synthesize the following Surfer results into a final answer.\n\n"
                f"Synthesis instructions: {plan.synthesis_instructions}\n\n"
                f"Results:\n{results_text}"
            )),
        ])

        logger.info("synthesize.done", session_id=session_id)
        return {"final_output": response.content}

    return maestro_synthesize


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_maestro_graph(llm, agents: dict[str, CompiledGraph], hitl_enabled: bool = True):
    graph = StateGraph(MaestroState)

    # Nodes
    graph.add_node("maestro_plan", _make_maestro_plan(llm))
    graph.add_node("hitl_check", _make_hitl_check_node(hitl_enabled))   # 4. HITL
    graph.add_node("maestro_dispatch", _make_maestro_dispatch(agents))  # 1. typed delegation
    graph.add_node("increment_index", increment_index)
    graph.add_node("maestro_synthesize", _make_maestro_synthesize(llm))

    # Edges
    graph.set_entry_point("maestro_plan")
    graph.add_edge("maestro_plan", "hitl_check")

    # 4. HITL gate: approved → dispatch, rejected → skip task, all done → synthesize
    graph.add_conditional_edges(
        "hitl_check",
        make_route_after_hitl(),
        {"dispatch": "maestro_dispatch", "skip_task": "increment_index", "synthesize": "maestro_synthesize"},
    )

    graph.add_edge("maestro_dispatch", "increment_index")
    graph.add_edge("increment_index", "hitl_check")
    graph.add_edge("maestro_synthesize", END)

    # MemorySaver checkpointer required for interrupt() to work
    return graph.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def run_maestro(
    user_task: str,
    session_id: str,
    approval_callback: Callable[[ApprovalRequest], bool] | None = None,
) -> str:
    from src.llm_factory import get_llm
    llm = get_llm()

    mcp_client = MultiServerMCPClient(_mcp_config())
    # 3. Split MCP tools by server: Notion → Scribe, Slack → Herald
    notion_tools = await mcp_client.get_tools(server_name="notion")
    slack_tools = await mcp_client.get_tools(server_name="slack")

    logger.info("MCP tools", session_id=session_id,
                notion=[t.name for t in notion_tools],
                slack=[t.name for t in slack_tools])

    agents: dict[str, CompiledGraph] = {
        "scribe":  build_scribe_agent(llm, notion_tools),   # 3. Scribe
        "herald":  build_herald_agent(llm, slack_tools),    # 3. Herald
        "surfer":  build_surfer_agent(llm),                 # web search
        "mouli":   build_mouli_agent(llm),                  # writing
    }

    graph = build_maestro_graph(llm, agents, hitl_enabled=settings.hitl_enabled)

    # 2. LangSmith tracing — tags + metadata surface in the LangSmith dashboard
    run_config = {
        "configurable": {"thread_id": session_id},
        "run_name": f"maestro-{session_id[:8]}",
        "tags": ["maestro", "agent-delegation"],
        "metadata": {"session_id": session_id, "user_task": user_task[:200]},
    }

    initial_state: MaestroState = {
        "user_task": user_task,
        "session_id": session_id,
        "execution_plan": None,
        "current_task_index": 0,
        "completed_results": {},
        "validated_outputs": {},
        "pending_approval": None,
        "hitl_decisions": {},
        "final_output": None,
        "messages": [],
    }

    logger.info("maestro.start", session_id=session_id, user_task=user_task[:100])

    result = await graph.ainvoke(initial_state, config=run_config)

    # 4. HITL interrupt loop — resume with human decision until graph finishes
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        request = ApprovalRequest(**payload["approval_request"])
        approved = approval_callback(request) if approval_callback else False
        result = await graph.ainvoke(Command(resume={"approved": approved}), config=run_config)

    logger.info("maestro.done", session_id=session_id)
    return result["final_output"]
