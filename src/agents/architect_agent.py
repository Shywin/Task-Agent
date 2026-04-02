from langchain_core.messages import HumanMessage, SystemMessage

from src.models.maestro_models import ArchitectPlan, ExecutionPlan
from src.prompts.architect_prompt import get_architect_prompt
from src.registry.tool_registry import tool_registry
from src.observability.logger import logger


def _make_architect_node(llm):
    planner = llm.with_structured_output(ArchitectPlan)

    async def architect_node(state: dict) -> dict:
        session_id = state["session_id"]
        user_task = state["user_task"]

        logger.info("architect.start", session_id=session_id, user_task=user_task[:100])

        memory_context = ""
        archivist_ctx = state.get("archivist_context")
        if archivist_ctx and archivist_ctx.summary and "No relevant" not in archivist_ctx.summary:
            memory_context = f"\n\nRelevant past context:\n{archivist_ctx.summary}"

        prompt = (
            f"Decompose the following user task into subtasks.\n"
            f"Mark any subtask that writes to Notion or sends to Slack in requires_approval.\n"
            f"Express data dependencies via depends_on (list of task_ids that must complete first).\n"
            f"{memory_context}\n\n"
            f"User task: {user_task}"
        )

        plan: ArchitectPlan = await planner.ainvoke([
            SystemMessage(content=get_architect_prompt(tool_registry.describe_for_prompt())),
            HumanMessage(content=prompt),
        ])

        execution_plan = ExecutionPlan(
            reasoning=plan.reasoning,
            subtasks=plan.subtasks,
            synthesis_instructions=plan.synthesis_instructions,
            dependency_graph=plan.dependency_graph,
            requires_approval=plan.requires_approval,
        )

        logger.info(
            "architect.done",
            session_id=session_id,
            subtask_count=len(execution_plan.subtasks),
            requires_approval=execution_plan.requires_approval,
            risk=plan.estimated_risk,
        )

        return {
            "execution_plan": execution_plan,
            "current_task_index": 0,
            "completed_results": {},
            "retry_counts": {},
            "last_validation": None,
            "hitl_decisions": {},
            "messages": [HumanMessage(content=f"Task: {user_task}")],
        }

    return architect_node
